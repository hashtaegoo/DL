# summarize_val.py
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("log_path", type=Path)
args = parser.parse_args()

with args.log_path.expanduser().open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue

        record = json.loads(line)
        event = record.get("event")
        if event not in ("eval", "eval_ema"):
            continue

        print(
            f"{event}: ({record['step']}, "
            f"{record['loss']:.5f}, "
            f"{record['accuracy']:.5f})"
        )