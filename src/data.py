import hashlib
import json
from pathlib import Path

import numpy as np
import torch

DATASET_NAME = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"

# 바꾸면 학습·검증 문서가 달라지므로 팀 합의 후에만 변경
VAL_FRACTION = 0.01
SPLIT_SALT = "dl-team-split-v1"

TOKEN_DTYPE = np.uint16
SPLITS = ("train", "val")


def split_of(doc_id, val_fraction=VAL_FRACTION):
    # 문서 id 해시로 분할을 정한다. 내장 hash()는 실행마다 값이 바뀌어서 사용하지 않음
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1).")

    digest = hashlib.sha256(f"{SPLIT_SALT}:{doc_id}".encode("utf-8")).digest()
    position = int.from_bytes(digest[:8], "big") / 2**64
    return "val" if position < val_fraction else "train"


def iter_documents(num_docs, split=None, val_fraction=VAL_FRACTION):
    from datasets import load_dataset

    dataset = load_dataset(
        DATASET_NAME, name=DATASET_CONFIG, split="train", streaming=True
    )
    for index, example in enumerate(dataset):
        if index >= num_docs:
            break
        doc_id = example["id"]
        if split is None or split_of(doc_id, val_fraction) == split:
            yield doc_id, example["text"]


class TokenFileWriter:
    def __init__(self, path, vocab_size, buffer_tokens=1_000_000):
        if vocab_size > np.iinfo(TOKEN_DTYPE).max + 1:
            raise ValueError("vocab_size is too large for uint16 token files.")

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.vocab_size = vocab_size
        self.buffer_tokens = buffer_tokens
        self.buffer = []
        self.num_tokens = 0
        self.num_docs = 0
        self.file = self.path.open("wb")

    def add_document(self, token_ids):
        if len(token_ids) == 0:
            return
        if max(token_ids) >= self.vocab_size or min(token_ids) < 0:
            raise ValueError("token id is outside the vocabulary range.")

        self.buffer.extend(token_ids)
        self.num_docs += 1
        # 버퍼가 차면 파일에 이어 쓴다. 전체 토큰을 메모리에 올리지 않기 위함
        if len(self.buffer) >= self.buffer_tokens:
            self._flush()

    def _flush(self):
        if self.buffer:
            np.asarray(self.buffer, dtype=TOKEN_DTYPE).tofile(self.file)
            self.num_tokens += len(self.buffer)
            self.buffer = []

    def close(self):
        self._flush()
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_tokens(path):
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


def save_meta(data_dir, meta):
    with (Path(data_dir) / "meta.json").open("w", encoding="utf-8") as file:
        json.dump(meta, file, ensure_ascii=False, indent=2)


def load_meta(data_dir):
    with (Path(data_dir) / "meta.json").open("r", encoding="utf-8") as file:
        return json.load(file)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_batch(windows, device):
    tokens = torch.from_numpy(windows.astype(np.int64))
    input_ids = tokens[:, :-1]
    # 정답은 여기서 한 칸 이동한다. 학습·평가에서는 다시 이동하지 않음
    targets = tokens[:, 1:]
    if device is not None:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
    return input_ids, targets


def get_batch(tokens, batch_size, seq_len, generator=None, device=None):
    # 학습용: 임의 위치에서 잘라 [batch, seq_len] 입력·정답 생성
    if len(tokens) <= seq_len:
        raise ValueError("token file is shorter than seq_len + 1.")

    starts = torch.randint(
        0, len(tokens) - seq_len, (batch_size,), generator=generator
    ).tolist()
    windows = np.stack([tokens[start : start + seq_len + 1] for start in starts])
    return _to_batch(windows, device)


def iter_eval_batches(tokens, batch_size, seq_len, max_batches=None, device=None):
    # 검증용: 처음부터 겹치지 않게 순서대로 잘라서 매번 같은 구간 평가
    num_windows = (len(tokens) - 1) // seq_len
    if num_windows == 0:
        raise ValueError("token file is shorter than seq_len + 1.")

    for batch_index, first in enumerate(range(0, num_windows, batch_size)):
        if max_batches is not None and batch_index >= max_batches:
            break
        last = min(first + batch_size, num_windows)
        windows = np.stack(
            [tokens[i * seq_len : i * seq_len + seq_len + 1] for i in range(first, last)]
        )
        yield _to_batch(windows, device)
