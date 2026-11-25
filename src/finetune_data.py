"""파인튜닝(4지선다 객관식) 데이터를 수업 평가 형식에 맞춰 토큰화한다.

평가 형식 (11/24 수업):
    context = f"{question}\\n{choice_str}\\nAnswer: "
    정답    = "A" / "B" / "C" / "D" 토큰 하나
평가는 context 다음 토큰에서 A/B/C/D 네 토큰의 확률만 비교해 가장 큰 것을 고른다.
그래서 학습도 context 다음 토큰으로 정답 글자 하나를 맞히도록 한다.

주의: context와 정답은 반드시 따로 encode해서 이어 붙인다.
encode(context + "A")처럼 합치면 공백이 붙은 다른 토큰("ĠA")이 되어 평가와 어긋난다.
"""

import hashlib

import torch
import random
import re
from torch.utils.data import DataLoader, Dataset, Sampler

ANSWER_OPTIONS = ["A", "B", "C", "D"]
IGNORE_INDEX = -100  # F.cross_entropy가 기본으로 채점에서 빼는 값

# 바꾸면 train/val 문제가 달라지므로 팀 합의 후에만 변경
VAL_FRACTION = 0.05
SPLIT_SALT = "dl-team-finetune-split-v1"


def format_choices(choices):
    # 보기 모양. 공식 입출력 형태에 맞추었음.
    return " ".join(f"({ANSWER_OPTIONS[i]}) {choice}" for i, choice in enumerate(choices))


def build_context(question, choices):
    return f"{question.strip()}\n{format_choices(choices)}\nAnswer: "


def split_of(question, val_fraction=VAL_FRACTION):
    # 문제 글의 해시로 나눈다. 같은 문제가 여러 번 있어도 train/val 한쪽에만 들어간다.
    digest = hashlib.sha256(f"{SPLIT_SALT}:{question.strip()}".encode("utf-8")).digest()
    position = int.from_bytes(digest[:8], "big") / 2**64
    return "val" if position < val_fraction else "train"


def answer_token_ids(tok):
    # A/B/C/D 각각의 토큰 번호. 평가는 이 네 개만 비교하므로 하나짜리여야 한다.
    ids = [tok.encode(option) for option in ANSWER_OPTIONS]
    assert all(len(x) == 1 for x in ids), f"answer options must be single tokens: {ids}"
    return [x[0] for x in ids]


def encode_example(context_ids, answer_ids, max_len, bos_id):
    """문제 하나를 input_ids/targets로 만든다. 길면 context 앞부분을 자른다.

    input_ids = context + 정답[:-1], targets = 한 칸 뒤 토큰.
    정답 자리만 진짜 번호이고 나머지는 IGNORE_INDEX라서 정답만 채점된다.
    공식 입출력 형식이 나와서 그것대로 수정했습니다.
    """
    keep = max_len - 1
    truncated = len(context_ids) > keep
    if truncated:
        # 끝쪽(질문, 보기, "Answer: ")이 중요하므로 앞의 지문을 자른다.
        context_ids = context_ids[-keep:]

    full = context_ids + answer_ids
    input_ids = [bos_id] + full[:-1]
    targets = [IGNORE_INDEX] * len(context_ids) + answer_ids
    return input_ids, targets, truncated


class FinetuneDataset(Dataset):
    """rows: question, choices, answer 키를 가진 dict 목록.

    drop_long=True면 max_len을 넘는 문제를 뺀다 (학습용).
    False면 앞부분을 잘라서 남긴다 (평가용, 테스트에는 긴 문제도 있을 수 있음).
    """

    def __init__(self, rows, tok, max_len=1024, drop_long=True):
        option_ids = answer_token_ids(tok)
        rows = list(rows)
        contexts = [build_context(r["question"], r["choices"]) for r in rows]
        context_ids_list = tok.encode_batch(contexts)  # 정답과 따로 encode

        self.examples = []
        self.num_dropped = 0
        self.num_truncated = 0
        for row, context_ids in zip(rows, context_ids_list):
            answer_ids = [option_ids[int(row["answer"])]]
            input_ids, targets, truncated = encode_example(context_ids, answer_ids, max_len, bos_id = tok.bos_id)
            if truncated and drop_long:
                self.num_dropped += 1
                continue
            self.num_truncated += truncated
            self.examples.append((input_ids, targets))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        input_ids, targets = self.examples[index]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "targets": torch.tensor(targets, dtype=torch.long),
        }

    def lengths(self):
        return [len(input_ids) for input_ids, _ in self.examples]


def make_collate(pad_id):
    # 배치 안에서 가장 긴 문제에 맞춰 오른쪽을 채운다.
    # 모델은 앞쪽만 보므로(causal) 뒤에 붙은 [PAD]가 진짜 토큰에 영향을 주지 않는다.
    def collate(batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        targets = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long)
        for i, item in enumerate(batch):
            n = len(item["input_ids"])
            input_ids[i, :n] = item["input_ids"]
            targets[i, :n] = item["targets"]
        return {"input_ids": input_ids, "targets": targets}

    return collate


class LengthGroupedSampler(Sampler):
    """섞은 뒤 일정 묶음 안에서 길이순으로 정렬해, 길이가 비슷한 문제끼리 배치를 만든다.

    대부분 400토큰 안팎이라 1024에 맞춰 채우면 [PAD] 낭비가 크다.
    """

    def __init__(self, lengths, batch_size, seed, group_batches=50):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.group_size = batch_size * group_batches
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.lengths), generator=generator).tolist()
        batches = []
        for start in range(0, len(indices), self.group_size):
            group = sorted(indices[start : start + self.group_size], key=lambda i: self.lengths[i])
            batches += [group[i : i + self.batch_size] for i in range(0, len(group), self.batch_size)]
        # 배치 순서도 섞어서 짧은 것만 연달아 나오지 않게 한다.
        order = torch.randperm(len(batches), generator=generator).tolist()
        for b in order:
            yield from batches[b]

    def __len__(self):
        return len(self.lengths)


def load_finetune_rows(path, split=None, val_fraction=VAL_FRACTION):
    from datasets import load_dataset

    ds = load_dataset("parquet", data_files=path, split="train")
    rows = ds.to_list()
    if split is None:
        return rows
    return [r for r in rows if split_of(r["question"], val_fraction) == split]


def make_finetune_dataloader(dataset, batch_size, pad_id, shuffle, seed=42, num_workers=0):
    # 학습: shuffle=True(길이별 묶음), 검증: shuffle=False(매번 같은 순서)
    sampler = LengthGroupedSampler(dataset.lengths(), batch_size, seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=make_collate(pad_id),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def choice_accuracy(model, loader, choice_ids, device, use_bf16=False):
    """수업 평가와 같은 방식: 정답 자리에서 A/B/C/D 네 토큰의 점수만 비교한다."""
    was_training = model.training
    model.eval()
    choice_ids = torch.tensor(choice_ids, device=device)
    correct = total = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids)
        answer_mask = targets != IGNORE_INDEX  # 문제마다 정답 자리 하나
        choice_logits = logits[answer_mask][:, choice_ids]  # (문제 수, 4)
        pred = choice_ids[choice_logits.argmax(dim=-1)]
        correct += (pred == targets[answer_mask]).sum().item()
        total += answer_mask.sum().item()
    model.train(was_training)
    return correct / total