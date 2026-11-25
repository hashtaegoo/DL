"""Finetune pretrained LM to predict one multiple-choice label token."""
import argparse
from dataclasses import asdict
import math
from pathlib import Path
import random
import sys
import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from src.data import file_sha256
from src.tokenizer import TeamTokenizer
from src.finetuning import load_pretrained_model, train_finetuning
from src.finetune_data import FinetuneDataset, answer_token_ids, load_finetune_rows, split_of, VAL_FRACTION, SPLIT_SALT, ANSWER_OPTIONS, build_context
from src.run_logger import RunLogger
from src.scheduler import build_scheduler

def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained-checkpoint", type=Path, default=Path("~/models/pretrained.pt"))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION, help="Question-hash validation fraction.")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/finetuning"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs/finetuning"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.eval_every) <= 0 or not 0 < args.lr < float("inf"):
        parser.error("epochs, batch-size, eval-every and lr must be positive")
    if args.val_file is None and (args.val_fraction is None or not 0 < args.val_fraction < 1):
        parser.error("Provide --val-file or explicitly choose --val-fraction")
    if not 0.0 <= args.label_smoothing < 1.0:
        parser.error("label-smoothing must be in [0, 1)")

    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser())
    device = torch.device(args.device)

    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("BF16 requires supported CUDA GPU")
    if args.fused and device.type != "cuda":
        parser.error("--fused requires CUDA")

    if args.ema and not 0.0 <= args.ema_decay < 1.0:
        parser.error("--ema-decay must be in [0, 1)")

    set_seed(args.seed)
    tokenizer = TeamTokenizer.from_file(args.tokenizer)
    tokenizer_hash = file_sha256(args.tokenizer)
    checkpoint = torch.load(args.pretrained_checkpoint, map_location="cpu", weights_only=True)

    if checkpoint.get("tokenizer_sha256") != tokenizer_hash:
        raise ValueError("Tokenizer hash does not match pretraining checkpoint.")
    if checkpoint["model_config"]["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("Vocabulary size mismatch.")
    del checkpoint

    choice_ids = answer_token_ids(tokenizer)
    rows = load_finetune_rows(str(args.train_file))
    if args.val_file:
        train_rows = rows
        val_rows = load_finetune_rows(str(args.val_file))
        if {r["question"] for r in train_rows} & {r["question"] for r in val_rows}:
            raise ValueError("Train/validation contain overlapping questions.")
    else:
        train_rows, val_rows = [], []
        for row in rows:
            target = val_rows if split_of(row["question"], args.val_fraction) == "val" else train_rows
            target.append(row)

    model = load_pretrained_model(args.pretrained_checkpoint, device)
    train_data = FinetuneDataset(train_rows, tokenizer, model.config.max_seq_len, drop_long=True)
    val_data = FinetuneDataset(val_rows, tokenizer, model.config.max_seq_len, drop_long=False)
    if not len(train_data) or not len(val_data):
        raise ValueError("Training and validation datasets must both be nonempty.")
    metadata = {"arguments": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                "model_config": asdict(model.config), "tokenizer_sha256": tokenizer_hash,
                "train_sha256": file_sha256(args.train_file),
                "val_sha256": file_sha256(args.val_file) if args.val_file else None,
                "choice_token_ids": choice_ids, "train_examples": len(train_data),
                "val_examples": len(val_data), "train_skipped": train_data.num_dropped,
                "val_truncated": val_data.num_truncated, "split_salt": SPLIT_SALT,
                "answer_options": ANSWER_OPTIONS,
                "prompt_example": build_context("QUESTION", ["one", "two", "three", "four"]),
                "torch_version": str(torch.__version__)}
    print(metadata, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=args.fused)
    scheduler, settings = build_scheduler(optimizer, args.scheduler,
        args.epochs * math.ceil(len(train_data)/args.batch_size), args.warmup_ratio, args.min_lr_ratio)
    metadata["scheduler"] = settings
    ema_model = None

    if args.ema:
        ema_model = AveragedModel(
            model,
            multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay),
        )
        # 사전학습 가중치를 EMA의 초기값으로 등록
        ema_model.update_parameters(model)
    if args.compile:
        model.compile()
        if args.ema:
            ema_model.module.compile()
    with RunLogger(args.log_dir) as logger:
        logger.write_metadata(metadata)
        train_finetuning(model, train_data, val_data, tokenizer, choice_ids,
                         device, optimizer, scheduler, args, logger, metadata, ema_model = ema_model)


if __name__ == "__main__":
    main()
