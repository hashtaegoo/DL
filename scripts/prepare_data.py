import argparse
import time
from pathlib import Path

from tqdm import tqdm

from src.data import (
    DATASET_CONFIG,
    DATASET_NAME,
    SPLIT_SALT,
    SPLITS,
    TokenFileWriter,
    file_sha256,
    iter_documents,
    save_meta,
    split_of,
)
from src.tokenizer import TeamTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-docs", type=int, default=20_000)
    # 서버에서는 --data-dir /data/fineweb-edu/sample/10BT, 생략하면 HF에서 받아 옴
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--out-dir", default="data/small")
    parser.add_argument("--encode-batch-size", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer = TeamTokenizer.from_file(args.tokenizer)
    out_dir = Path(args.out_dir)

    writers = {
        split: TokenFileWriter(out_dir / f"{split}.bin", tokenizer.vocab_size)
        for split in SPLITS
    }
    pending = {split: [] for split in SPLITS}

    def flush(split):
        # 문서 끝에 [EOS]를 붙여서 이어 붙인 뒤에도 문서 경계를 알 수 있게 한다.
        for token_ids in tokenizer.encode_batch(pending[split], add_eos=True):
            writers[split].add_document(token_ids)
        pending[split] = []

    start_time = time.time()
    documents = iter_documents(
        args.num_docs, val_fraction=args.val_fraction, data_dir=args.data_dir
    )
    for doc_id, text in tqdm(documents, total=args.num_docs, unit="doc"):
        split = split_of(doc_id, args.val_fraction)
        pending[split].append(text)
        if len(pending[split]) >= args.encode_batch_size:
            flush(split)

    for split in SPLITS:
        flush(split)
        writers[split].close()
    elapsed = time.time() - start_time

    meta = {
        "dataset": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        # 입력한 --num-docs가 아니라 실제로 읽은 문서 수를 기록
        "num_docs_scanned": sum(writer.num_docs for writer in writers.values()),
        "split_salt": SPLIT_SALT,
        "val_fraction": args.val_fraction,
        "token_dtype": "uint16",
        "eos_appended": True,
        "tokenizer_path": str(args.tokenizer),
        "tokenizer_sha256": file_sha256(args.tokenizer),
        "vocab_size": tokenizer.vocab_size,
        "elapsed_seconds": round(elapsed, 1),
        "splits": {
            split: {"num_docs": writer.num_docs, "num_tokens": writer.num_tokens}
            for split, writer in writers.items()
        },
    }
    save_meta(out_dir, meta)

    for split, info in meta["splits"].items():
        print(f"{split}: {info['num_docs']:,} docs, {info['num_tokens']:,} tokens")
    print(f"Saved to {out_dir} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
