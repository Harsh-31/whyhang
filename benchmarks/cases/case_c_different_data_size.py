"""Case c: each rank loads its own shard of data, and rank 1's shard is smaller."""

import torch.distributed as dist
from common import Samples, train
from torch.utils.data import DataLoader

BATCH_SIZE = 8


def build_dataloader():
    # Rank 1's shard has 60 samples instead of 64. With drop_last=True: 7 batches instead of 8.
    size = 60 if dist.get_rank() == 1 else 64
    return DataLoader(Samples(size), batch_size=BATCH_SIZE, drop_last=True, shuffle=True)


if __name__ == "__main__":
    train(build_dataloader)
