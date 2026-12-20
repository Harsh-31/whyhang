"""The same script with the bug fixed: DistributedSampler pads so every rank gets the same count.

Check it with:

    whyhang count fixed_sampler:build_dataloader --world-size 4
"""

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler


class Tokens(Dataset):
    def __len__(self):
        return 33_663

    def __getitem__(self, index):
        return torch.zeros(128)


def build_dataloader():
    data = Tokens()
    return DataLoader(data, batch_size=8, sampler=DistributedSampler(data), drop_last=True)


def train_step(batch): ...  # forward, backward and optimizer step


def main():
    dist.init_process_group("nccl")
    for batch in build_dataloader():
        train_step(batch)


if __name__ == "__main__":
    main()
