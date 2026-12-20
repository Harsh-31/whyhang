"""Reproduction of a public report: tar files sharded by file across 2 GPUs.

Report: "Data missing with torchdata + ddp?", PyTorch forum, 2022-09-15
https://discuss.pytorch.org/t/data-missing-with-torchdata-ddp/161475

From the report:
- 17 tar files: files 0 to 15 have 5,120 entries each, the last one has 2,730.
- 2 GPUs (sometimes 6). With sharding_filter right after FileLister, the files are shared out
  between the ranks, file by file. The DataLoader has drop_last=False.
- The poster saw missing samples. A PyTorch maintainer replied that with files shared out like
  this, "there will be one rank having more data from the last tar file than the another rank",
  and "I think your script should be hanging at the end of epoch caused by the unbalanced data."
  Note: the poster reported missing data, not a hang. The hang is the maintainer's prediction.

Chosen by us, because the report does not say:
- Batch size 64, and file i goes to rank i % 2, which is how sharding_filter shares out items.
- A plain IterableDataset with files in memory instead of torchdata, which is no longer developed.

With these numbers, rank 0 gets 9 files (43,690 entries, 683 batches) and rank 1 gets 8 files
(40,960 entries, 640 batches).
"""

import torch
import torch.distributed as dist
from common import FEATURES, train
from torch.utils.data import DataLoader, IterableDataset

FILES = [5120] * 16 + [2730]  # entries per tar file, from the report
BATCH_SIZE = 64


class TarFiles(IterableDataset):
    def __init__(self):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def __iter__(self):
        for file, entries in enumerate(FILES):
            if file % self.world_size != self.rank:  # what sharding_filter does
                continue
            for entry in range(entries):
                yield torch.full((FEATURES,), float(entry))


def build_dataloader():
    return DataLoader(TarFiles(), batch_size=BATCH_SIZE, drop_last=False)


if __name__ == "__main__":
    train(build_dataloader)
