"""토큰 파일을 작은 모델로 학습하고 epoch 내 위치부터 재개한다."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys
import platform
import random
import numpy as np

import torch
# VS Code에서 파일을 직접 실행해도 src를 찾을 수 있게 한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_meta, file_sha256

from src.config import ModelConfig, TrainConfig
from src.model import TeamLanguageModel
from src.data import TokenDataset
from src.checkpoint import restore_rng_state
from src.train import train
from src.scheduler import build_scheduler
from src.run_logger import RunLogger


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1, help="Total target epochs, including completed epochs.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume from.")
    parser.add_argument("--checkpoint", type=Path,
                        default=None,
                        help="Output checkpoint (overwritten at each save).")
    parser.add_argument("--save-every",
                        type=int,
                        default=None,
                        help="Save every N batches within each epoch; also save at epoch end.",)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "small")
    parser.add_argument("--eval-every", type=int, default=None, help="Evaluate every N batches within each epoch and at epoch end.")
    parser.add_argument("--eval-max-batches",
                        type=int,
                        default=None,
                        help="Maximum number of batches to evaluate at each checkpoint.")
    parser.add_argument("--full-model", action="store_true", help="Train the full model instead of a small model.")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "logs")
    parser.add_argument("--scheduler", choices=("none", "cosine"), default="cosine",
                        help="cosine: linear warmup then cosine decay; none: constant LR.")
    parser.add_argument("--bf16",
                        action="store_true",
                        help="Enable CUDA BF16 mixed precision",)
    parser.add_argument("--compile",
                        action="store_true",
                        help="Enable model compile"
                        )
    args = parser.parse_args()

    assert args.epochs >= 1, "epochs must be positive."
    assert args.eval_max_batches is None or args.eval_max_batches > 0, "eval-max-batches must be positive or None."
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

    set_seed(SEED)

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

    if args.bf16:
        if device.type != "cuda":
            raise ValueError("--bf16 requires CUDA in this training script.")
        if not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support BF16.")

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
        assert args.epochs > epoch, "epochs must exceed completed epochs."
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
        

    assert SEQ_LEN <= config.max_seq_len, "seq_len exceeds model max_seq_len."
    model = TeamLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    scheduler, scheduler_config = build_scheduler(
        optimizer, args.scheduler, args.epochs * batches_per_epoch,
        train_config.warmup_ratio, train_config.min_lr_ratio,
    )
    if checkpoint is not None:
        saved_scheduler_config = checkpoint.get("scheduler_config", {"name": "none"})
        if saved_scheduler_config != scheduler_config:
            raise ValueError("Scheduler settings changed. Resume with the original scheduler, epochs, lr and ratios.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if scheduler.last_epoch != step:
                raise ValueError("Scheduler progress does not match checkpoint step.")
        restore_rng_state(checkpoint, device)
        print(f"Resumed: step={step}, epoch={epoch}, batch_index={batch_index}")

    if args.compile:
        model.compile()

    with RunLogger(args.log_dir) as logger:
        logger.write_metadata({
            "command": [sys.executable, *sys.argv],
            "arguments": vars(args), "seed": SEED,
            "model_config": asdict(config), "train_config": asdict(train_config),
            "scheduler": scheduler_config,
            "effective_seq_len": SEQ_LEN, "data_mode": data_mode,
            "optimizer": {"name": "AdamW", "effective_lr": optimizer.param_groups[0]["lr"]},
            "data_meta": meta, "train_sha256": data_sha256,
            "val_sha256": file_sha256(data_dir / "val.bin"),
            "resume": {"path": str(args.resume) if args.resume else None,
                       "step": step, "epoch": epoch, "batch_index": batch_index},
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "pytorch": str(torch.__version__), "numpy": np.__version__,
                            "cuda": torch.version.cuda, "device": str(device),
                            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
            "epoch_indexing": "zero_based",
        })
        print(f"Log directory: {logger.directory}")
        train(
            model, optimizer, dataset, device,
            data_dir=data_dir, meta=meta, data_sha256=data_sha256,
            epochs=args.epochs, batch_size=BATCH_SIZE, seq_len=SEQ_LEN,
            seed=SEED, checkpoint_path=args.checkpoint,
            save_every=args.save_every, eval_every=args.eval_every,
            eval_max_batches=args.eval_max_batches,
            epoch=epoch, batch_index=batch_index, step=step,
            min_eval_loss=min_eval_loss, data_mode=data_mode, logger=logger,
            scheduler=scheduler, scheduler_config=scheduler_config, use_bf16=args.bf16
        )


if __name__ == "__main__":
    main()
