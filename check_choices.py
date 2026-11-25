from collections import Counter
import random
import re

from datasets import load_dataset

ds = load_dataset(
    "parquet",
    data_files="/data/finetuning-dataset/train.parquet",
    split="train",
)

print("문항 수:", len(ds))
print("선택지 개수 분포:", Counter(len(row["choices"]) for row in ds))

print("\n=== 무작위 샘플 10개 ===")
rng = random.Random(42)

for index in rng.sample(range(len(ds)), min(10, len(ds))):
    row = ds[index]
    print(f"\nrow={index}")
    for label, choice in zip("ABCD", row["choices"]):
        print(f"{label}: {choice!r}")

# 자동 제외용이 아니라, 사람이 확인할 후보를 찾는 용도
patterns = {
    "above/below": re.compile(r"\b(?:above|below)\b", re.I),
    "선택지 라벨 참조": re.compile(
        r"\b(?:both|either|neither)\s+\(?[A-D]\)?\s+(?:and|or)\b"
        r"|\b(?:option|choice|answer)s?\s+\(?[A-D]\)?\b"
        r"|\([A-D]\)",
        re.I,
    ),
    "former/latter": re.compile(r"\b(?:former|latter)\b", re.I),
}

counts = Counter()
printed = 0

print("\n=== 순서 참조 의심 샘플 ===")

for index, row in enumerate(ds):
    hits = {
        name: [
            choice for choice in row["choices"]
            if pattern.search(choice)
        ]
        for name, pattern in patterns.items()
    }
    hits = {name: choices for name, choices in hits.items() if choices}

    if not hits:
        continue

    for name in hits:
        counts[name] += 1

    if printed < 50:
        print(f"\nrow={index}, 유형={list(hits)}")
        print("질문:", row["question"])
        for label, choice in zip("ABCD", row["choices"]):
            print(f"{label}: {choice!r}")
        printed += 1

print("\n유형별 해당 문항 수:", dict(counts))
print("※ 유형 간 중복 집계 가능")