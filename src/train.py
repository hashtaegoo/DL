"""Epoch와 배치 위치를 기준으로 학습·검증·체크포인트 저장을 수행한다."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data import TokenDataset
from src.sampler import ResumeRandomSampler
from src.checkpoint import save_checkpoint
from src.evaluate import evaluate

def train_step(model, batch, optimizer, device, use_bf16=False):
    model.train()
    input_ids = batch["input_ids"].to(device)
    targets = batch["targets"].to(device)
    assert input_ids.ndim == 2 and input_ids.shape == targets.shape, "input_ids and targets must be 2D tensors."

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_bf16
    ):
        logits = model(input_ids)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

    assert torch.isfinite(loss), "Loss is not finite."

    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return loss.detach().item()


def train(model, optimizer, dataset, device, *, data_dir, meta, data_sha256,
          epochs, batch_size, seq_len, seed, checkpoint_path, save_every,
          eval_every, eval_max_batches=None, epoch=0, batch_index=0,
          step=0, min_eval_loss=float("inf"), data_mode="small_model", logger=None,
          scheduler=None, scheduler_config=None, use_bf16):
    """epochs는 총 목표 epoch 수. epoch/batch_index는 다음 읽을 위치다.

    저장·평가 주기는 현재 epoch에서 완료한 배치 수 기준이다.
    step은 기존 체크포인트 호환을 위한 누적 갱신 횟수로만 유지한다.
    """
    def log(event, **values):
        if logger is not None:
            logger.log(event, **values)

    log("train_start", step=step, epoch=epoch, batch_index=batch_index)
    batches_per_epoch = len(dataset) // batch_size
    if epochs <= epoch or batches_per_epoch <= 0:
        raise ValueError("Need remaining epochs and at least one full batch.")
    if not 0 <= batch_index < batches_per_epoch:
        raise ValueError("Invalid batch_index.")
    if step != epoch * batches_per_epoch + batch_index:
        raise ValueError("Checkpoint step and epoch/batch_index disagree.")
    if save_every <= 0 or eval_every <= 0:
        raise ValueError("Save/evaluation batch intervals must be positive.")
    print(f"Device: {device} | Parameters: {model.count_parameters():,}")
    print(f"Batches per epoch: {batches_per_epoch}")
    loss_sum = 0.0
    token_count = 0
    val_dataset = TokenDataset(
        data_dir / "val.bin",
        seq_len,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )

    best_checkpoint_path = checkpoint_path.with_name(checkpoint_path.stem + "_best" + checkpoint_path.suffix)
    before_train_loss = evaluate(model, val_loader, device, max_batches=eval_max_batches, use_bf16=use_bf16)
    log("eval", phase="initial", step=step, epoch=epoch, batch_index=batch_index,
        val_loss=before_train_loss["loss"], num_tokens=before_train_loss["num_tokens"],
        num_batches=before_train_loss["num_batches"])
    if before_train_loss["loss"] < min_eval_loss:
        min_eval_loss = before_train_loss["loss"]
        save_checkpoint(
            best_checkpoint_path, model, optimizer, step, epoch,
            batch_index, device, meta, data_sha256, seed, batch_size, seq_len, data_mode, min_eval_loss,
            scheduler=scheduler, scheduler_config=scheduler_config
        )
    print(f"[eval] step={step} | val_loss={before_train_loss["loss"]:.4f} | num_tokens={before_train_loss["num_tokens"]}")

    for current_epoch in range(epoch, epochs):
        epoch = current_epoch
        epoch_loss_sum = 0.0
        epoch_token_count = 0
        sampler = ResumeRandomSampler(
            dataset,
            seed=seed + current_epoch,
            start_index=batch_index * batch_size,
        )
        train_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
            # DataLoader의 난수를 모델의 난수와 분리한다.
            generator=torch.Generator().manual_seed(seed + epoch),
        )

        for batch in train_loader:
            learning_rate = optimizer.param_groups[0]["lr"]
            loss = train_step(model, batch, optimizer, device, use_bf16=use_bf16)
            if scheduler is not None:
                scheduler.step()
            step += 1
            batch_index += 1
            num_tokens = batch["targets"].numel()
            epoch_loss_sum += loss * num_tokens
            epoch_token_count += num_tokens
            loss_sum += loss * num_tokens
            token_count += num_tokens
            print(
                f"epoch {current_epoch + 1}/{epochs} | "
                f"batch {batch_index}/{batches_per_epoch} | loss {loss:.4f} | lr {learning_rate:.6g}"
            )

            log("train", step=step, epoch=current_epoch, batch_index=batch_index,
                train_loss=loss, learning_rate=learning_rate,
                num_tokens=num_tokens, tokens_seen=step * batch_size * seq_len)

            # 마지막 배치 직후에는 다음 epoch의 시작 위치를 저장한다.
            epoch_finished = batch_index == batches_per_epoch
            completed_batches = batch_index
            if epoch_finished:
                epoch += 1
                batch_index = 0

            if completed_batches % eval_every == 0 or epoch_finished:
                val_loss = evaluate(model, val_loader, device, max_batches=eval_max_batches, use_bf16=use_bf16)
                log("eval", phase="periodic", step=step, epoch=current_epoch,
                    batch_index=completed_batches, val_loss=val_loss["loss"],
                    num_tokens=val_loss["num_tokens"], num_batches=val_loss["num_batches"])
                if val_loss["loss"] < min_eval_loss:
                    min_eval_loss = val_loss["loss"]
                    save_checkpoint(
                        best_checkpoint_path, model, optimizer, step, epoch,
                        batch_index, device, meta, data_sha256, seed, batch_size, seq_len, data_mode, min_eval_loss,
            scheduler=scheduler, scheduler_config=scheduler_config
                    )
                print(f"[eval] step={step} | val_loss={val_loss['loss']:.4f} | num_tokens={val_loss['num_tokens']}")

            if completed_batches % save_every == 0 or epoch_finished:
                save_checkpoint(
                    checkpoint_path, model, optimizer, step, epoch,
                    batch_index, device, meta, data_sha256, seed, batch_size, seq_len, data_mode, min_eval_loss,
            scheduler=scheduler, scheduler_config=scheduler_config
                )


        log("epoch_end", epoch=current_epoch, step=step,
            mean_train_loss=epoch_loss_sum / epoch_token_count,
            num_tokens=epoch_token_count, scope="batches_processed_this_run")
        print(f"[epoch {current_epoch + 1}] mean loss for processed batches: "
              f"{epoch_loss_sum / epoch_token_count:.4f}")

    print(f"Mean training loss (this run): {loss_sum / token_count:.4f}")

    log("train_end", step=step, epoch=epoch, batch_index=batch_index,
        mean_train_loss=loss_sum / token_count, best_val_loss=min_eval_loss,
        num_tokens=token_count)
    return {"epoch": epoch, "batch_index": batch_index, "step": step,
            "best_val_loss": min_eval_loss}
