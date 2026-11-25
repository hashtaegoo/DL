import argparse
import re
from pathlib import Path

import torch

from src.config import ModelConfig
from src.model import TeamLanguageModel
from src.tokenizer import TeamTokenizer
from src.data import file_sha256
from src.finetune_data import (
    IGNORE_INDEX,
    FinetuneDataset,
    answer_token_ids,
    build_context,
    load_finetune_rows,
    make_finetune_dataloader,
)

# 순서 참조 가능성이 있는 문항을 보수적으로 제외.
# 완벽한 판별기는 아니므로 제외 정책을 결과와 함께 기록해야 함.
ORDER_REFERENCE = re.compile(
    r"\b(?:above|below|former|latter)\b"
    r"|\b(?:both|either|neither)\s+\(?[a-d]\)?\s+(?:and|or)"
    r"|\b(?:option|choice|answer)\s*\(?[a-d]\)?\b"
    r"\([a-d]\)",
    re.IGNORECASE,
)


def rotate_row(row, shift):
    # 새 위치 j에는 원래 위치 order[j]의 내용이 들어감
    order = [(j + shift) % 4 for j in range(4)]
    return {
        **row,
        "choices": [row["choices"][i] for i in order],
        "answer": order.index(int(row["answer"])),
    }


@torch.no_grad()
def predict(model, dataset, tok, choice_ids, device, batch_size, bf16):
    loader = make_finetune_dataloader(
        dataset,
        batch_size=batch_size,
        pad_id=tok.pad_id,
        shuffle=False,
    )

    predictions = []
    for batch in loader:
        targets = batch["targets"].to(device)
        mask = targets != IGNORE_INDEX

        if not mask.sum(dim=1).eq(1).all().item():
            raise ValueError("문항당 정답 위치가 하나여야 합니다.")

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=bf16,
        ):
            logits = model(batch["input_ids"].to(device))
            scores = logits[mask][:, choice_ids]

        predictions.append(scores.argmax(dim=-1).cpu())

    return torch.cat(predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    meta = checkpoint["metadata"]
    saved_args = meta["arguments"]

    if saved_args.get("val_file") is not None:
        raise ValueError("이 스크립트는 train 파일의 해시 분할 검증용입니다.")
    if file_sha256(tokenizer_path) != checkpoint["tokenizer_sha256"]:
        raise ValueError("토크나이저가 학습 때와 다릅니다.")
    if file_sha256(data_path) != meta["train_sha256"]:
        raise ValueError("데이터 파일이 학습 때와 다릅니다.")

    tok = TeamTokenizer.from_file(tokenizer_path)
    ids = answer_token_ids(tok)
    if ids != meta["choice_token_ids"]:
        raise ValueError("정답 토큰 ID가 다릅니다.")

    config = ModelConfig(**checkpoint["model_config"])
    model = TeamLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    del checkpoint

    if args.compile:
        model.compile()

    rows = load_finetune_rows(
        str(data_path),
        split="val",
        val_fraction=saved_args["val_fraction"],
    )

    # 모든 순서에서 절단 없이 처리 가능한 동일한 문항 집합만 사용
    selected = []
    excluded_reference = excluded_length = 0

    for row in rows:
        text = "\n".join([row["question"], *row["choices"]])
        if ORDER_REFERENCE.search(text):
            excluded_reference += 1
            continue

        fits = True
        for shift in range(4):
            variant = rotate_row(row, shift)
            context = build_context(
                variant["question"], variant["choices"]
            )
            # 공식 형식의 BOS 1개 포함
            if 1 + len(tok.encode(context)) > config.max_seq_len:
                fits = False
                break

        if fits:
            selected.append(row)
        else:
            excluded_length += 1

    if not selected:
        raise ValueError("평가할 문항이 없습니다.")

    print(
        f"문항 수={len(selected)}, "
        f"순서 참조 제외={excluded_reference}, "
        f"길이 초과 제외={excluded_length}",
        flush=True,
    )

    choice_ids = torch.tensor(ids, device=device)
    original_answers = torch.tensor(
        [int(row["answer"]) for row in selected]
    )

    base_predictions = None

    for shift in range(4):
        variants = [rotate_row(row, shift) for row in selected]
        dataset = FinetuneDataset(
            variants, tok,
            max_len=config.max_seq_len,
            drop_long=False,
        )

        if dataset.num_truncated or len(dataset) != len(selected):
            raise ValueError("선별 후에도 문항이 절단되거나 누락됐습니다.")

        pred = predict(
            model, dataset, tok, choice_ids,
            device, args.batch_size, args.bf16,
        )

        # 새 라벨 위치를 원래 선택지 위치로 복원
        original_indices = (pred + shift) % 4
        accuracy = (
            original_indices == original_answers
        ).float().mean().item()

        if shift == 0:
            base_predictions = pred
            print(f"원본 accuracy={accuracy:.4%}", flush=True)
        else:
            same_content = (
                original_indices == base_predictions
            ).float().mean().item()
            same_label = (
                pred == base_predictions
            ).float().mean().item()

            print(
                f"shift={shift} | accuracy={accuracy:.4%} | "
                f"내용 선택 일치율={same_content:.4%} | "
                f"같은 라벨 유지율={same_label:.4%}",
                flush=True,
            )

        print(
            "예측 개수 [A,B,C,D]:",
            torch.bincount(pred, minlength=4).tolist(),
            flush=True,
        )


if __name__ == "__main__":
    main()