import argparse
import json

import pyarrow.parquet as pq

DEFAULT_DATA = "/data/finetuning-dataset/train.parquet"


def is_missing(value):
    # 값이 없거나, 공백만 있는 문자열·빈 목록이면 비어 있는 것으로 본다
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, list):
        return len(value) == 0
    return False


def to_key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--num-samples", type=int, default=3)
    args = parser.parse_args()

    table = pq.read_table(args.data)
    rows = table.to_pylist()
    print(f"Rows: {len(rows):,}")
    print("Columns:")
    for field in table.schema:
        print(f"  {field.name}: {field.type}")

    print(f"\nFirst {args.num_samples} samples:")
    for row in rows[: args.num_samples]:
        print(json.dumps(row, ensure_ascii=False, default=str))

    print("\nMissing values:")
    for name in table.column_names:
        count = sum(is_missing(row[name]) for row in rows)
        print(f"  {name}: {count:,} ({count / len(rows):.2%})")

    # 값 종류가 적은 컬럼은 정답 라벨, 거의 다른 컬럼은 입력일 가능성이 크다
    print("\nUnique values per column:")
    for name in table.column_names:
        unique = len({to_key(row[name]) for row in rows})
        print(f"  {name}: {unique:,} unique, {len(rows) - unique:,} repeated")

    row_keys = [to_key(row) for row in rows]
    duplicates = len(row_keys) - len(set(row_keys))
    print(f"\nDuplicate rows (all columns equal): {duplicates:,} ({duplicates / len(rows):.2%})")


if __name__ == "__main__":
    main()
