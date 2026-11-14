import tempfile
from pathlib import Path

import numpy as np
import torch

from src.data import TokenFileWriter, load_tokens, make_dataloader, split_of

EOS_ID = 2


def check_split():
    doc_ids = [f"<urn:uuid:test-{i}>" for i in range(20_000)]
    first = [split_of(doc_id) for doc_id in doc_ids]
    reverse = [split_of(doc_id) for doc_id in reversed(doc_ids)][::-1]
    assert first == reverse

    val_ratio = first.count("val") / len(first)
    assert 0.007 < val_ratio < 0.013, val_ratio
    print(f"PASS: split is reproducible (val ratio {val_ratio:.4f})")


def check_save_and_load(tmp_dir):
    documents = [[5, 6, 7, EOS_ID], [8, 9, EOS_ID], [10, 11, 12, 13, EOS_ID]]
    path = Path(tmp_dir) / "train.bin"

    # 버퍼를 작게 해서 여러 번 나눠 쓰는 경우도 확인
    with TokenFileWriter(path, vocab_size=49_152, buffer_tokens=3) as writer:
        for document in documents:
            writer.add_document(document)

    expected = [token for document in documents for token in document]
    tokens = load_tokens(path)
    assert tokens.dtype == np.uint16
    assert tokens.tolist() == expected
    assert writer.num_tokens == len(expected)
    assert writer.num_docs == len(documents)
    del tokens  # Windows에서는 열린 파일이 있으면 임시 폴더를 지울 수 없다.

    with TokenFileWriter(Path(tmp_dir) / "bad.bin", vocab_size=100) as bad_writer:
        try:
            bad_writer.add_document([100])
        except ValueError:
            pass
        else:
            raise AssertionError("out-of-range token id was not rejected")
    print("PASS: token file save and load")


def check_batches(tmp_dir):
    path = Path(tmp_dir) / "seq.bin"
    with TokenFileWriter(path, vocab_size=49_152) as writer:
        writer.add_document(list(range(1000)))
    batch_size, seq_len = 4, 16

    train_loader = make_dataloader(path, batch_size, seq_len, shuffle=True, seed=0)
    batch = next(iter(train_loader))
    input_ids, targets = batch["input_ids"], batch["targets"]
    assert input_ids.shape == targets.shape == (batch_size, seq_len)
    assert input_ids.dtype == targets.dtype == torch.int64
    assert torch.equal(targets[:, :-1], input_ids[:, 1:])
    assert torch.equal(targets[:, -1], input_ids[:, -1] + 1)

    again = next(iter(make_dataloader(path, batch_size, seq_len, shuffle=True, seed=0)))["input_ids"]
    assert torch.equal(again, input_ids)  # 같은 seed면 같은 순서
    print("PASS: train batch shape, dtype and one-step shift")

    val_loader = make_dataloader(path, batch_size, seq_len, shuffle=False)
    windows = torch.cat([batch["input_ids"] for batch in val_loader])
    assert windows.shape[0] == (1000 - 1) // seq_len
    assert torch.equal(windows[:, 0], torch.arange(windows.shape[0]) * seq_len)
    print(f"PASS: eval batches cover {windows.shape[0]} non-overlapping windows")
    del train_loader, val_loader


def main():
    check_split()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        check_save_and_load(tmp_dir)
        check_batches(tmp_dir)


if __name__ == "__main__":
    main()
