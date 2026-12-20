"""Case b: an IterableDataset (a stream) ends early on one rank. Rank 2 gets one batch fewer."""

import torch
import torch.distributed as dist
from common import FEATURES, train
from torch.utils.data import DataLoader, IterableDataset

BATCH_SIZE = 8


class RankStream(IterableDataset):
    """Each rank streams its own part of the data, for example its own files.

    Rank 2's part is 8 samples (one batch) shorter, as happens when files differ in size.
    """

    def __iter__(self):
        count = 64 - BATCH_SIZE if dist.get_rank() == 2 else 64
        for index in range(count):
            yield torch.full((FEATURES,), float(index))


def build_dataloader():
    return DataLoader(RankStream(), batch_size=BATCH_SIZE)


if __name__ == "__main__":
    train(build_dataloader)
