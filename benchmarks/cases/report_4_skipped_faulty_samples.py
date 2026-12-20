"""Reproduction of a public report: ranks skip faulty samples, so shards end at different times.

Reports, by the same person:
- "How to do distributed training when each data loader may have a different # of samples?",
  PyTorch forum, 2022-09-28
  https://discuss.pytorch.org/t/how-to-do-distributed-training-when-each-data-loader-may-have-a-different-of-samples/162404
- "Timed out receiving the shared seed from the distribtued store on Rank 2",
  pytorch/pytorch #85775, 2022-09-28
  https://github.com/pytorch/pytorch/issues/85775

From the reports:
- 800 samples, 8 GPUs, a shard of 100 samples per training process.
- About 10% of samples are faulty and skipped, so "some dataloaders, purely by luck, will finish
  faster than other dataloaders".
- On GitHub, a PyTorch maintainer agreed it then fails at the beginning of the second epoch, and
  suggested synchronizing the length of the data across ranks.

Chosen by us, because the reports do not say:
- Batch size 8. Whether a sample is faulty is decided by a fixed random seed, so every run is the
  same. A plain IterableDataset instead of the poster's DataPipes: so our training freezes at the
  end of epoch 1 rather than failing at the start of epoch 2 with a timeout as in the report.

With these choices, the ranks keep 88, 89, 87, 92, 92, 89, 89 and 92 samples, so ranks 0 and 2
get 11 batches and the others get 12.
"""

import torch
import torch.distributed as dist
from common import FEATURES, train
from torch.utils.data import DataLoader, IterableDataset

SAMPLES = 800
FAULTY_CHANCE = 0.10
BATCH_SIZE = 8


def is_faulty(index):
    generator = torch.Generator().manual_seed(1000 + index)
    return torch.rand(1, generator=generator).item() < FAULTY_CHANCE


class ShardSkippingFaulty(IterableDataset):
    def __init__(self):
        self.rank = dist.get_rank()
        self.shard = SAMPLES // dist.get_world_size()

    def __iter__(self):
        for index in range(self.rank * self.shard, (self.rank + 1) * self.shard):
            if is_faulty(index):
                continue  # skip the faulty sample, as in the report
            yield torch.full((FEATURES,), float(index))


def build_dataloader():
    return DataLoader(ShardSkippingFaulty(), batch_size=BATCH_SIZE)


if __name__ == "__main__":
    train(build_dataloader)
