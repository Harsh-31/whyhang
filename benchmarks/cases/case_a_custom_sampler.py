"""Case a: a custom sampler splits the data unevenly. Rank 3 gets one batch fewer."""

import torch.distributed as dist
from common import Samples, train
from torch.utils.data import DataLoader, Sampler

BATCH_SIZE = 8
# 4 ranks x 8 batches x 8 samples, minus 1: rank 3 is one sample short. With drop_last=True,
# that costs rank 3 a whole batch.
DATASET_SIZE = 4 * 8 * BATCH_SIZE - 1


class EveryNth(Sampler):
    """Rank r takes samples r, r+4, r+8, ... It does not even out the leftovers."""

    def __init__(self, size):
        self.indices = range(dist.get_rank(), size, dist.get_world_size())

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def build_dataloader():
    data = Samples(DATASET_SIZE)
    return DataLoader(data, batch_size=BATCH_SIZE, sampler=EveryNth(len(data)), drop_last=True)


if __name__ == "__main__":
    train(build_dataloader)
