import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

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


def iter_documents(num_docs, split=None, val_fraction=VAL_FRACTION, data_dir=None):
    from datasets import load_dataset

    if data_dir is None:
        dataset = load_dataset(
            DATASET_NAME, name=DATASET_CONFIG, split="train", streaming=True
        )
    else:
        # 서버에 저장된 parquet를 읽는다
        dataset = load_dataset(
            "parquet", data_files=f"{data_dir}/*.parquet", split="train", streaming=True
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


class TokenDataset(Dataset):
    # 이어 붙인 토큰을 seq_len 길이로 겹치지 않게 나눈 조각 하나가 샘플 하나
    def __init__(self, path, seq_len):
        self.path = path
        self.seq_len = seq_len
        num_tokens = Path(path).stat().st_size // np.dtype(TOKEN_DTYPE).itemsize
        self.num_samples = (num_tokens - 1) // seq_len
        if self.num_samples == 0:
            raise ValueError("token file is shorter than seq_len + 1.")
        self.tokens = None

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        # 파일은 처음 읽을 때 연다. DataLoader worker마다 따로 열기 위함
        if self.tokens is None:
            self.tokens = load_tokens(self.path)

        start = index * self.seq_len
        window = torch.from_numpy(
            self.tokens[start : start + self.seq_len + 1].astype(np.int64)
        )
        # 정답은 여기서 한 칸 이동한다. 학습·평가에서는 다시 이동하지 않음
        return {"input_ids": window[:-1], "targets": window[1:]}


def make_dataloader(path, batch_size, seq_len, shuffle, seed=None, num_workers=0):
    # 학습: shuffle=True, 검증: shuffle=False (매번 같은 순서로 평가)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        TokenDataset(path, seq_len),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        generator=generator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
