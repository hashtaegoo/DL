"""파인튜닝 데이터 처리(src/finetune_data.py)가 수업 평가 형식과 맞는지 검사한다.

데이터 없이 예시 문제로 검사하고, --data를 주면 실제 데이터 통계도 출력한다.

실행 예:
    python -m scripts.check_finetune_format                       # 맥에서도 가능
    python -m scripts.check_finetune_format --data /data/finetuning-dataset/train.parquet   # 서버
"""

import argparse

import torch

from src.finetune_data import (
    ANSWER_OPTIONS,
    IGNORE_INDEX,
    FinetuneDataset,
    answer_token_ids,
    build_context,
    load_finetune_rows,
    make_finetune_dataloader,
    split_of,
)
from src.tokenizer import DEFAULT_TOKENIZER_PATH, TeamTokenizer

SAMPLE_ROWS = [
    {"question": "What is the boiling point of water at sea level?",
     "choices": ["50 C", "100 C", "150 C", "200 C"], "answer": 1, "subject": ""},
    {"question": "Which planet is known as the Red Planet?",
     "choices": ["Venus", "Jupiter", "Mars", "Saturn"], "answer": 2, "subject": ""},
    {"question": "Read the passage. " + "long passage " * 600 + "\nWhat is the main idea?",
     "choices": ["one", "two", "three", "four"], "answer": 3, "subject": ""},
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--data", default=None, help="실제 파인튜닝 parquet 경로 (서버)")
    args = parser.parse_args()

    tok = TeamTokenizer.from_file(args.tokenizer)

    # 1. A/B/C/D가 토큰 하나씩이어야 평가처럼 네 개만 비교할 수 있다
    option_ids = answer_token_ids(tok)
    print(f"PASS: answer options are single tokens {dict(zip(ANSWER_OPTIONS, option_ids))}")

    # 2. 따로 encode한 결과와 합쳐서 encode한 결과가 다르다는 것 확인 (따로 해야 평가와 같다)
    context = build_context(SAMPLE_ROWS[0]["question"], SAMPLE_ROWS[0]["choices"])
    separate = tok.encode(context) + tok.encode("B")
    joined = tok.encode(context + "B")
    assert separate != joined
    print(f"PASS: separate encoding ends {separate[-3:]}, joined encoding ends {joined[-2:]} (different)")
    print("Context example:")
    print(context + "B")

    # 3. 정답 자리 하나만 채점되고, 그 값이 정답 토큰이어야 한다
    ds = FinetuneDataset(SAMPLE_ROWS[:2], tok, max_len=args.max_len)
    for row, (input_ids, targets) in zip(SAMPLE_ROWS, ds.examples):
        scored = [t for t in targets if t != IGNORE_INDEX]
        assert scored == [option_ids[row["answer"]]], scored
        assert targets[-1] == option_ids[row["answer"]]
        assert len(input_ids) == len(targets)
        assert tok.decode(input_ids) == build_context(row["question"], row["choices"])
    print("PASS: only the answer token is scored, input decodes back to the context")

    # 4. 긴 문제: 학습용은 빠지고, 평가용은 앞부분만 잘려서 끝("Answer: ")이 남는다
    train_ds = FinetuneDataset(SAMPLE_ROWS, tok, max_len=args.max_len, drop_long=True)
    eval_ds = FinetuneDataset(SAMPLE_ROWS, tok, max_len=args.max_len, drop_long=False)
    assert (len(train_ds), train_ds.num_dropped) == (2, 1)
    assert (len(eval_ds), eval_ds.num_truncated) == (3, 1)
    long_input, long_targets = eval_ds.examples[2]
    assert len(long_input) == args.max_len
    assert tok.decode(long_input).endswith("Answer: ")
    assert long_targets[-1] == option_ids[3]
    print(f"PASS: long example dropped for train, truncated to {args.max_len} tokens for eval")

    # 5. 배치: 오른쪽을 [PAD]로 채우고, 채운 자리는 채점하지 않는다
    batch = next(iter(make_finetune_dataloader(eval_ds, batch_size=3, pad_id=tok.pad_id, shuffle=False)))
    assert batch["input_ids"].shape == batch["targets"].shape == (3, args.max_len)
    assert (batch["targets"] != IGNORE_INDEX).sum().item() == 3
    assert batch["input_ids"][0, -1].item() == tok.pad_id
    print(f"PASS: batch shape {tuple(batch['input_ids'].shape)}, padding ignored")

    # 6. 분할은 실행할 때마다 같아야 한다
    assert [split_of(r["question"]) for r in SAMPLE_ROWS] == [split_of(r["question"]) for r in SAMPLE_ROWS]
    print("PASS: split is deterministic")

    if args.data:
        for split in ("train", "val"):
            rows = load_finetune_rows(args.data, split=split)
            ds = FinetuneDataset(rows, tok, max_len=args.max_len, drop_long=(split == "train"))
            lengths = torch.tensor(ds.lengths(), dtype=torch.float)
            print(f"[{split}] rows {len(rows):,} | examples {len(ds):,} | dropped {ds.num_dropped:,}"
                  f" | truncated {ds.num_truncated:,} | mean len {lengths.mean():.1f} | max len {int(lengths.max())}")


if __name__ == "__main__":
    main()
