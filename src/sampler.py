import torch
from torch.utils.data import Sampler


class ResumeRandomSampler(Sampler):
    def __init__(self, dataset, seed, start_index=0):
        self.dataset = dataset
        self.seed = seed
        self.start_index = start_index

        assert 0 <= start_index < len(dataset), "start_index must be in the range [0, len(dataset))"

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)

        # 해당 epoch의 전체 셔플 순서를 재현한다.
        indices = torch.randperm(
            len(self.dataset),
            generator=generator,
        )

        # 앞부분 데이터는 읽지 않고, 남은 인덱스만 전달한다.
        for position in range(self.start_index, len(indices)):
            yield int(indices[position])

    def __len__(self):
        return len(self.dataset) - self.start_index