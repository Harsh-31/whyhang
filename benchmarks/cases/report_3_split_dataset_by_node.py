"""Reproduction of a public report: a streamed dataset split by node gives one GPU no batch.

Report: "streaming datasets doesn't work properly with multi-node", huggingface/datasets #6623,
2024-01-27
https://github.com/huggingface/datasets/issues/6623

From the report:
- 5 samples [1, 2, 3, 4, 5], 2 GPUs, batch size 2, a streamed IterableDataset split with
  split_dataset_by_node, without DistributedSampler.
- In the second iteration one GPU gets a batch and the other gets nothing, which the poster says
  "creates an issue" for gradient sync.
- The docstring quoted in the report: if the number of shards does not divide by world_size,
  "each node keeps 1 example out of world_size, skipping the other examples".

Chosen by us:
- The rule from that docstring, written as a plain IterableDataset, so that the `datasets`
  package is not needed: rank r keeps the examples r, r + world_size, ...

With these numbers, rank 0 keeps [1, 3, 5] (2 batches) and rank 1 keeps [2, 4] (1 batch).
"""

import torch
import torch.distributed as dist
from common import FEATURES, train
from torch.utils.data import DataLoader, IterableDataset

SAMPLES = [1, 2, 3, 4, 5]
BATCH_SIZE = 2


class SplitByNode(IterableDataset):
    def __init__(self):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def __iter__(self):
        for index, value in enumerate(SAMPLES):
            if index % self.world_size == self.rank:
                yield torch.full((FEATURES,), float(value))


def build_dataloader():
    return DataLoader(SplitByNode(), batch_size=BATCH_SIZE)


if __name__ == "__main__":
    train(build_dataloader)
