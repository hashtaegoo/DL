
from src.config import ModelConfig
from src.model import TeamLanguageModel
from src.finetune_data import IGNORE_INDEX, make_finetune_dataloader


from pathlib import Path
from dataclasses import asdict
from torch.nn import functional as F

import torch

def load_pretrained_model(
    checkpoint_path,
    device,
):
    checkpoint_path = Path(checkpoint_path).expanduser()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # 사전학습 때와 동일한 구조로 모델 생성
    config = ModelConfig(**checkpoint["model_config"])
    model = TeamLanguageModel(config)

    # 누락되거나 예상하지 못한 가중치가 있으면 오류 발생
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.train()

    print(f"Loaded pretrained model: {checkpoint_path}")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Pretraining step: {checkpoint.get('step', 'unknown')}")
    print(f"Device: {device}")

    return model


def answer_logits(model, batch, device):
    targets = batch["targets"].to(device)
    mask = targets != IGNORE_INDEX
    if not (mask.sum(dim=1) == 1).all().item():
        raise ValueError("Expected exactly one answer target per question.")
    return model(batch["input_ids"].to(device))[mask], targets[mask]


def evaluate_choices(model, loader, choice_ids, device, bf16=False):
    was_training = model.training
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    confusion = torch.zeros(4, 4, dtype=torch.long)
    try:
        with torch.no_grad():
            for batch in loader:
                labels = batch["targets"][batch["targets"] != IGNORE_INDEX].to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    logits, labels = answer_logits(model, batch, device)
                    loss = F.cross_entropy(logits, labels, reduction="sum")
                if not torch.isfinite(loss).item():
                    raise ValueError("Non-finite validation loss.")
                loss_sum += loss.item()
                correct += (choice_ids[logits[:, choice_ids].argmax(-1)] == labels).sum().item()
                count += labels.numel()

                pred_indices = logits[:, choice_ids].argmax(dim=-1)

                matches = labels[:, None] == choice_ids[None, :]
                if not matches.sum(dim=1).eq(1).all().item():
                    raise ValueError("정답이 A/B/C/D 후보에 없습니다.")

                true_indices = matches.long().argmax(dim=1)

                confusion += torch.bincount(
                    (true_indices * 4 + pred_indices).cpu(),
                    minlength=16,
                ).reshape(4, 4)

    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("No validation answers.")
    true_counts = confusion.sum(dim=1)
    pred_counts = confusion.sum(dim=0)
    recall = confusion.diag().float() / true_counts.clamp_min(1)

    print("정답 개수 [A, B, C, D]:", true_counts.tolist())
    print("예측 개수 [A, B, C, D]:", pred_counts.tolist())
    print("라벨별 정답률:", [round(x, 4) for x in recall.tolist()])
    print("혼동행렬: 행=정답, 열=예측")
    print(confusion)
    return {"loss": loss_sum / count, "accuracy": correct / count, "num_examples": count}


def train_finetuning(model, train_examples, val_examples, tokenizer, choice_ids,
                     device, optimizer, scheduler, args, logger, metadata, ema_model=None):
    val_loader = make_finetune_dataloader(val_examples, args.batch_size, tokenizer.pad_id, False, args.seed)
    loader = make_finetune_dataloader(train_examples, args.batch_size, tokenizer.pad_id, True, args.seed)
    choice_ids = torch.tensor(choice_ids, device=device)
    best_accuracy, step = -1.0, 0
    output = args.output_dir / logger.run_id
    output.mkdir(parents=True, exist_ok=False)

    def save(name, epoch, batch_index, metrics, source_model=None):
        source_model = model if source_model is None else source_model
        state = {"stage": "finetuning", "model_config": asdict(source_model.config),
                 "model_state_dict": source_model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(),
                 "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                 "epoch": epoch, "batch_index": batch_index, "step": step,
                 "metrics": metrics, "metadata": metadata,
                 "weight_type": "ema" if source_model is not model else "regular",
                 "tokenizer_sha256": metadata["tokenizer_sha256"]}

        if source_model is model:
            state["optimizer_state_dict"] = optimizer.state_dict()
            state["scheduler_state_dict"] = (
                scheduler.state_dict() if scheduler else None
            )

        path = output / name
        torch.save(state, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    confusion = torch.zeros(4, 4, dtype=torch.long)
    initial = evaluate_choices(model, val_loader, choice_ids, device, args.bf16)
    logger.log("eval", step=0, **initial)
    print(f"Initial validation: {initial}", flush=True)
    best_accuracy = initial["accuracy"]
    save("best.pt", 0, 0, initial)
    best_ema_accuracy = -1.0

    if ema_model is not None:
        ema_metrics = evaluate_choices(
            ema_model.module,
            val_loader,
            choice_ids,
            device,
            args.bf16,
        )
        best_ema_accuracy = ema_metrics["accuracy"]

        logger.log("eval_ema", step=0, **ema_metrics)
        save(
            "best_ema.pt", 0, 0, ema_metrics,
            source_model=ema_model.module,
        )
    for epoch in range(args.epochs):
        loader.sampler.set_epoch(epoch)
        model.train()
        for batch_index, batch in enumerate(loader, 1):
            labels = batch["targets"][batch["targets"] != IGNORE_INDEX].to(device)
            optimizer.zero_grad(set_to_none=True)
            lr = optimizer.param_groups[0]["lr"]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                logits, labels = answer_logits(model, batch, device)
                # Equivalent to masking all prompt targets except the answer with -100.
                # CE uses the full vocabulary, NOT only the four candidate logits.
                loss = F.cross_entropy(
                    logits,
                    labels,
                    label_smoothing=args.label_smoothing
                )
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if ema_model:
                ema_model.update_parameters(model)

            if scheduler:
                scheduler.step()
            step += 1
            logger.log("train", step=step, epoch=epoch, batch_index=batch_index,
                       loss=loss.item(), learning_rate=lr, num_examples=labels.numel())
            if step % 20 == 0:
                print(f"epoch {epoch+1} batch {batch_index}/{len(loader)} loss={loss.item():.5f}", flush=True)
            if step % args.eval_every == 0 or batch_index == len(loader):
                metrics = evaluate_choices(model, val_loader, choice_ids, device, args.bf16)
                logger.log("eval", step=step, **metrics)
                print(f"step {step} validation: {metrics}", flush=True)
                if metrics["accuracy"] > best_accuracy:
                    best_accuracy = metrics["accuracy"]
                    save("best.pt", epoch, batch_index, metrics)
                save("last.pt", epoch, batch_index, metrics)
                if ema_model is not None:
                    ema_metrics = evaluate_choices(
                        ema_model.module,
                        val_loader,
                        choice_ids,
                        device,
                        args.bf16,
                    )

                    logger.log("eval_ema", step=step, **ema_metrics)
                    print(f"step {step} EMA validation: {ema_metrics}", flush=True)

                    if ema_metrics["accuracy"] > best_ema_accuracy:
                        best_ema_accuracy = ema_metrics["accuracy"]
                        save(
                            "best_ema.pt",
                            epoch,
                            batch_index,
                            ema_metrics,
                            source_model=ema_model.module,
                        )

                    save(
                        "last_ema.pt",
                        epoch,
                        batch_index,
                        ema_metrics,
                        source_model=ema_model.module,
                    )
    print(f"Checkpoints: {output}", flush=True)
