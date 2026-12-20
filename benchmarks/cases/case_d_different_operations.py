"""Case d: every rank gets the same data, but rank 0 calls a different operation afterwards.

whyhang v0.1 only counts batches, so it should NOT catch this. It is here to show where
PyTorch's own debug mode is better.
"""

import torch.distributed as dist
from common import Samples, average_across_ranks, train
from torch.utils.data import DataLoader, DistributedSampler

BATCH_SIZE = 8


def build_dataloader():
    data = Samples(4 * 64)
    return DataLoader(data, batch_size=BATCH_SIZE, sampler=DistributedSampler(data))


def end_of_epoch(total):
    if dist.get_rank() == 0:
        # The bug: rank 0 sends its own value to everyone instead of joining the average.
        dist.broadcast(total, src=0)
    else:
        average_across_ranks(total)


if __name__ == "__main__":
    train(build_dataloader, end_of_epoch)
