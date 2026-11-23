"""파인튜닝 데이터를 공통 토크나이저로 토큰화해서 길이를 확인한다.

입출력 형식은 24일 수업에서 설명할 예정이라, 지금은 글자(문자열) 컬럼마다 토큰 수를 따로 세고
모든 글자 컬럼을 합친 길이도 함께 본다. 형식이 정해지면 합치는 방식만 바꾸면 된다.
GPU는 쓰지 않고 CPU로만 돈다.

실행 예 (서버):
    python -m scripts.check_finetune_lengths
    python -m scripts.check_finetune_lengths --max-rows 5000   # 앞 5,000개만 빠르게 확인
"""

import argparse

from datasets import load_dataset

from src.config import ModelConfig
from src.tokenizer import DEFAULT_TOKENIZER_PATH, TeamTokenizer

DEFAULT_DATA = "/data/finetuning-dataset/train.parquet"
LIMITS = [256, 512, 1024, 2048]
# 형식이 정해지면 [BOS], [EOS], 구분 문구 같은 토큰이 더 붙으므로 여유분을 더해서 본다.
EXTRA_TOKENS = 8
BATCH = 1000


def to_text(value):
    # 문자열은 그대로, 문자열 목록(예: 보기 목록)은 줄바꿈으로 이어 붙인다.
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "\n".join(value)
    return None


def percentile(sorted_lengths, q):
    index = min(len(sorted_lengths) - 1, int(len(sorted_lengths) * q))
    return sorted_lengths[index]


def summarize(name, lengths, seq_len):
    s = sorted(lengths)
    print(f"\n[{name}] examples: {len(s):,}")
    print(
        f"  mean {sum(s) / len(s):.1f} | median {percentile(s, 0.5)} | p90 {percentile(s, 0.9)}"
        f" | p95 {percentile(s, 0.95)} | p99 {percentile(s, 0.99)} | max {s[-1]}"
    )
    for limit in sorted(set(LIMITS + [seq_len])):
        over = sum(1 for x in s if x > limit)
        mark = "  <- model max_seq_len" if limit == seq_len else ""
        print(f"  > {limit:>5} tokens: {over:,} ({over / len(s):.2%}){mark}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default = DEFAULT_DATA)
    parser.add_argument("--tokenizer", default = DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--config", default = "configs/baseline.json")
    parser.add_argument("--max-rows", type = int, default = None, help = "앞에서부터 이 개수만 확인")
    args = parser.parse_args()

    tok = TeamTokenizer.from_file(args.tokenizer)
    seq_len = ModelConfig.from_json(args.config).max_seq_len

    ds = load_dataset("parquet", data_files = args.data, split = "train")
    print(f"Rows: {len(ds):,}")
    print(f"Columns: {ds.column_names}")
    if args.max_rows is not None:
        ds = ds.select(range(min(args.max_rows, len(ds))))
        print(f"Checking first {len(ds):,} rows")

    # 첫 줄을 보고 글자 컬럼만 고른다. 숫자 라벨 같은 컬럼은 토큰화하지 않는다.
    first = ds[0]
    text_cols = [c for c in ds.column_names if to_text(first[c]) is not None]
    other_cols = [c for c in ds.column_names if c not in text_cols]
    print(f"Text columns: {text_cols}")
    print(f"Other columns (not tokenized): {other_cols}")
    if not text_cols:
        print("No text columns found.")
        return

    lengths = {c: [] for c in text_cols}
    missing = {c: 0 for c in text_cols}
    for start in range(0, len(ds), BATCH):
        rows = ds[start : start + BATCH]
        for c in text_cols:
            texts = []
            for value in rows[c]:
                text = to_text(value)
                if text is None:  # 비어 있거나 형식이 다른 값
                    missing[c] += 1
                    text = ""
                texts.append(text)
            lengths[c].extend(len(ids) for ids in tok.encode_batch(texts))

    for c in text_cols:
        summarize(c, lengths[c], seq_len)
        if missing[c]:
            print(f"  missing or non-text values: {missing[c]:,}")

    # 모든 글자 컬럼을 이어 붙였을 때의 길이 (+ 형식 토큰 여유분)
    combined = [sum(parts) + EXTRA_TOKENS for parts in zip(*lengths.values())]
    summarize(f"all text columns + {EXTRA_TOKENS} format tokens", combined, seq_len)

    longest = max(range(len(combined)), key = combined.__getitem__)
    print(f"\nLongest example: row {longest:,} ({combined[longest]:,} tokens)")


if __name__ == "__main__":
    main()
