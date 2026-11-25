import argparse
from pathlib import Path

import torch

from src.config import ModelConfig
from src.model import TeamLanguageModel
from src.tokenizer import TeamTokenizer
from src.data import file_sha256
from src.finetune_data import (
    FinetuneDataset,
    answer_token_ids,
    load_finetune_rows,
    make_finetune_dataloader,
)
from src.finetuning import evaluate_choices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)

    if args.bf16 and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("BF16을 지원하는 CUDA GPU가 필요합니다.")

    checkpoint = torch.load(
        args.checkpoint.expanduser(),
        map_location="cpu",
        weights_only=True,
    )

    tokenizer_path = args.tokenizer.expanduser()
    data_path = args.data.expanduser()

    if file_sha256(tokenizer_path) != checkpoint["tokenizer_sha256"]:
        raise ValueError("학습 때와 다른 토크나이저입니다.")

    metadata = checkpoint["metadata"]
    saved_args = metadata["arguments"]

    # 현재 실험처럼 train 파일을 해시로 분할한 경우만 지원
    if saved_args.get("val_file") is not None:
        raise ValueError("이 스크립트는 train 파일의 해시 분할 검증용입니다.")

    if file_sha256(data_path) != metadata["train_sha256"]:
        raise ValueError("학습 때 사용한 데이터 파일과 다릅니다.")

    tokenizer = TeamTokenizer.from_file(tokenizer_path)
    choice_ids = answer_token_ids(tokenizer)

    if choice_ids != metadata["choice_token_ids"]:
        raise ValueError("정답 후보 토큰 ID가 다릅니다.")

    config = ModelConfig(**checkpoint["model_config"])
    model = TeamLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)

    step = checkpoint["step"]
    saved_metrics = checkpoint.get("metrics")
    expected_count = metadata.get("val_examples")
    del checkpoint

    rows = load_finetune_rows(
        str(data_path),
        split="val",
        val_fraction=saved_args["val_fraction"],
    )
    dataset = FinetuneDataset(
        rows,
        tokenizer,
        max_len=config.max_seq_len,
        drop_long=False,
    )

    if expected_count is not None and len(dataset) != expected_count:
        raise ValueError(
            f"검증 문항 수 불일치: {len(dataset)} != {expected_count}"
        )

    loader = make_finetune_dataloader(
        dataset,
        batch_size=args.batch_size,
        pad_id=tokenizer.pad_id,
        shuffle=False,
        seed=saved_args["seed"],
    )

    if args.compile:
        model.compile()

    print(f"Checkpoint step: {step}")
    print(f"Saved metrics: {saved_metrics}")
    print(f"Validation examples: {len(dataset)}")

    # 네가 추가한 confusion 출력도 이 함수 안에서 실행됨
    metrics = evaluate_choices(
        model,
        loader,
        torch.tensor(choice_ids, device=device),
        device,
        bf16=args.bf16,
    )
    print("Validation:", metrics)


if __name__ == "__main__":
    main()