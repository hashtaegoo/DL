from typing import Iterator, List, Tuple

import numpy as np
import torch
from datasets import Dataset


class NanoGPTDataset(torch.utils.data.Dataset):
    def __init__(self, data: Dataset):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[idx]

        input_ids = sample["input_ids"]
        label_ids = sample["label_ids"]

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(label_ids, dtype=torch.long)


class BatchCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
        input_ids, label_ids = zip(*batch)

        # Pad the sequences
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        label_ids = torch.nn.utils.rnn.pad_sequence(label_ids, batch_first=True, padding_value=self.pad_token_id)

        return input_ids, label_ids


# Single GPU 상황에서의 GroupByLengthSampler 구현
class GroupByLengthSampler(torch.utils.data.Sampler):
    def __init__(
        self, dataset: Dataset, batch_size: int, num_memory_test_steps: int = 0, shuffle: bool = False, seed: int = 42
    ):
        self.lengths = dataset["length"]

        self.batch_size = batch_size
        # 초기 memory test steps 동안은 길이가 긴 배치부터 구성해서 메모리 테스트
        self.num_memory_test_steps = num_memory_test_steps
        self.shuffle = shuffle
        self.seed = seed
        self.generator = None

        # 간단하게 하기 위해 기본적으로 drop_last=True로 설정하여 구현
        self.num_samples = len(self.lengths) - (len(self.lengths) % batch_size)

    def __iter__(self) -> Iterator[int]:
        indices = np.array(self.lengths).argsort()[::-1]  # 길이 기준 내림차순으로 정렬된 인덱스
        indices = indices[: self.num_samples]  # drop_last=True로 인해 남는 샘플 제거
        indices = indices.reshape(-1, self.batch_size)  # batch_size 단위로 reshape

        if self.num_memory_test_steps > 0:
            memory_test_batches = indices[: self.num_memory_test_steps]
            indices = indices[self.num_memory_test_steps :]

        if self.shuffle:
            if self.generator is None:
                self.generator = np.random.default_rng(seed=self.seed)

            self.generator.shuffle(indices)

            for i in range(len(indices)):
                self.generator.shuffle(indices[i])  # batch 내에서도 shuffle

        if self.num_memory_test_steps > 0:
            indices = np.concatenate([memory_test_batches, indices], axis=0)

        yield from indices.flatten().tolist()

    def __len__(self):
        return self.num_samples
