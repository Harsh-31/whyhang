"""A small training script with a hidden bug: rank 3 gets one batch fewer than the others.

Find it with:

    whyhang count uneven_sampler:build_dataloader --world-size 4
"""

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler


class Tokens(Dataset):
    def __len__(self):
        return 33_663

    def __getitem__(self, index):
        return torch.zeros(128)


class EveryNth(Sampler):
    """Rank r takes samples r, r+4, r+8, ... The leftovers are not evened out: that is the bug."""

    def __init__(self, dataset):
        self.indices = range(dist.get_rank(), len(dataset), dist.get_world_size())

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def build_dataloader():
    data = Tokens()
    return DataLoader(data, batch_size=8, sampler=EveryNth(data), drop_last=True)


def train_step(batch): ...  # forward, backward and optimizer step


def main():
    dist.init_process_group("nccl")
    for batch in build_dataloader():
        train_step(batch)


if __name__ == "__main__":
    main()
