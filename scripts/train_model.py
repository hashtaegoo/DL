"""토큰 파일을 작은 모델로 학습하고 epoch 내 위치부터 재개한다."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from src.data import load_meta, file_sha256

from src.config import ModelConfig, TrainConfig
from src.model import TeamLanguageModel
from src.sampler import ResumeRandomSampler
from src.data import TokenDataset
from src.checkpoint import save_checkpoint, restore_rng_state
from src.evaluate import evaluate

# VS Code에서 파일을 직접 실행해도 src를 찾을 수 있게 한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))


def train_step(model, batch, optimizer, device):
    """입력과 정답은 같은 길이이며, 정답은 데이터에서 이미 한 칸 이동했다."""
    model.train()
    input_ids = batch["input_ids"].to(device)
    targets = batch["targets"].to(device)
    assert input_ids.ndim == 2 and input_ids.shape == targets.shape, "input_ids and targets must be 2D tensors."

    optimizer.zero_grad(set_to_none=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100, help="Total target steps, including completed steps.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume from.")
    parser.add_argument("--checkpoint", type=Path,
                        default=None,
                        help="Output checkpoint (overwritten at each save).")
    parser.add_argument("--save-every",
                        type=int,
                        default=None,
                        help="Checkpoint interval; overrides configs/train.json.",)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "small")
    parser.add_argument("--eval-every", type=int, default=None, help="Evaluation interval.")
    parser.add_argument("--eval-max-batches",
                        type=int,
                        default=None,
                        help="Maximum number of batches to evaluate at each checkpoint.")
    parser.add_argument("--full-model", action="store_true", help="Train the full model instead of a small model.")
    args = parser.parse_args()

    assert args.steps >= 1, "steps must be a positive integer."
    assert 0 < args.lr < float("inf"), "lr must be a positive finite number."


    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)

    train_config = TrainConfig.from_json(PROJECT_ROOT / "configs" / "train.json")
    SEED = train_config.train_seed
    BATCH_SIZE = train_config.batch_size
    SEQ_LEN = train_config.full_model_seq_len if args.full_model else train_config.small_model_seq_len

    torch.manual_seed(SEED)

    if args.save_every is None:
        args.save_every = train_config.save_every
    if args.save_every <= 0:
        raise ValueError("save_every must be positive.")

    if args.eval_every is None:
        args.eval_every = train_config.eval_every
    if args.eval_every <= 0:
        raise ValueError("eval_every must be positive.")

    if args.checkpoint is None:
        file_name = "full_model.pt" if args.full_model else "small_model.pt"
        args.checkpoint = PROJECT_ROOT / "checkpoints" / file_name

    data_dir = args.data_dir
    meta = load_meta(data_dir)
    dataset = TokenDataset(data_dir / "train.bin", SEQ_LEN)
    batches_per_epoch = len(dataset) // BATCH_SIZE  # drop_last=True
    assert batches_per_epoch > 0, "Dataset is too small for the given batch size."
    data_sha256 = file_sha256(data_dir / "train.bin")

    checkpoint = None
    epoch = 0
    batch_index = 0  # 현재 epoch에서 학습을 완료한 배치 수
    step = 0        # 전체 epoch의 optimizer 갱신 횟수
    data_mode = "small_model" if not args.full_model else "full_model"
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        expected = {
            "format_version": 2, "data_mode": data_mode,
            "seed": SEED, "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN,
            "tokenizer_sha256": meta["tokenizer_sha256"],
            "data_sha256": data_sha256,
        }
        for key, value in expected.items():
            assert checkpoint.get(key) == value, f"Checkpoint {key} mismatch: expected {value}, got {checkpoint.get(key)}"
        config = ModelConfig(**checkpoint["model_config"])
        assert config.vocab_size == meta["vocab_size"], "Checkpoint vocab_size mismatch."
        epoch = checkpoint["epoch"]
        batch_index = checkpoint["batch_index"]
        step = checkpoint["step"]
        min_eval_loss = checkpoint["best_val_loss"]
        assert epoch >= 0 and 0 <= batch_index < batches_per_epoch, "Invalid checkpoint data position."
        assert step == epoch * batches_per_epoch + batch_index, "Checkpoint step and data position disagree."
        assert args.steps > step, f"steps must exceed saved step {step}."
    else:
        baseline = ModelConfig.from_json(PROJECT_ROOT / "configs" / "baseline.json")
        min_eval_loss = float("inf")
        if not args.full_model:
            config = replace(
                baseline, vocab_size=meta["vocab_size"], hidden_size=64,
                intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2,
                max_seq_len=SEQ_LEN, attention_dropout=0.0,
            )
        else:
            config = replace(
                baseline, vocab_size=meta["vocab_size"]
            )
        

    model = TeamLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        restore_rng_state(checkpoint, device)
        print(f"Resumed: step={step}, epoch={epoch}, batch_index={batch_index}")

    print(f"Device: {device} | Parameters: {model.count_parameters():,}")
    print(f"Batches per epoch: {batches_per_epoch}")
    loss_sum = 0.0
    token_count = 0
    val_dataset = TokenDataset(
        data_dir / "val.bin",
        SEQ_LEN,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(SEED),
    )

    best_checkpoint_path = args.checkpoint.with_name(args.checkpoint.stem + "_best" + args.checkpoint.suffix)
    before_train_loss = evaluate(model, val_loader, device, max_batches=args.eval_max_batches)
    if before_train_loss["loss"] < min_eval_loss:
        min_eval_loss = before_train_loss["loss"]
        save_checkpoint(
            best_checkpoint_path, model, optimizer, step, epoch,
            batch_index, device, meta, data_sha256, SEED, BATCH_SIZE, SEQ_LEN, data_mode, min_eval_loss
        )
    print(f"[eval] step={step} | val_loss={before_train_loss["loss"]:.4f} | num_tokens={before_train_loss["num_tokens"]}")

    while step < args.steps:
        sampler = ResumeRandomSampler(
            dataset,
            seed=SEED + epoch,
            start_index=batch_index * BATCH_SIZE,
        )
        train_loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            drop_last=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
            # DataLoader의 난수를 모델의 난수와 분리한다.
            generator=torch.Generator().manual_seed(SEED + epoch),
        )

        for batch in train_loader:
            loss = train_step(model, batch, optimizer, device)
            step += 1
            batch_index += 1
            num_tokens = batch["targets"].numel()
            loss_sum += loss * num_tokens
            token_count += num_tokens
            print(
                f"step {step}/{args.steps} | epoch {epoch} | "
                f"batch {batch_index}/{batches_per_epoch} | loss {loss:.4f}"
            )

            # 마지막 배치 직후에는 다음 epoch의 시작 위치를 저장한다.
            if batch_index == batches_per_epoch:
                epoch += 1
                batch_index = 0

            if step % args.eval_every == 0 or step == args.steps:
                val_loss = evaluate(model, val_loader, device, max_batches=args.eval_max_batches)
                if val_loss["loss"] < min_eval_loss:
                    min_eval_loss = val_loss["loss"]
                    save_checkpoint(
                        best_checkpoint_path, model, optimizer, step, epoch,
                        batch_index, device, meta, data_sha256, SEED, BATCH_SIZE, SEQ_LEN, data_mode, min_eval_loss
                    )
                print(f"[eval] step={step} | val_loss={val_loss['loss']:.4f} | num_tokens={val_loss['num_tokens']}")

            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(
                    args.checkpoint, model, optimizer, step, epoch,
                    batch_index, device, meta, data_sha256, SEED, BATCH_SIZE, SEQ_LEN, data_mode, min_eval_loss
                )
            if step >= args.steps:
                break

    print(f"Mean training loss (this run): {loss_sum / token_count:.4f}")


if __name__ == "__main__":
    main()
