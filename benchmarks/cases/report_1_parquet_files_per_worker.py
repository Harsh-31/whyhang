"""Reproduction of a public report: IterableDataset over parquet files, split by rank and worker.

Report: "Iterable Dataset Reading from Disk - Hangs DDP", PyTorch forum, 2024-02-18
https://discuss.pytorch.org/t/iterable-dataset-reading-from-disk-hangs-ddp/197268

From the report:
- An IterableDataset reads parquet files. The list of files is split with np.array_split into
  (number of DataLoader workers x world size) parts, and global_worker_id = worker_id *
  world_size + rank picks one part. The DataLoader has drop_last=True and num_workers > 0.
- The training hung "at various places". The poster later wrote: after limiting every rank to
  the minimum number of batches, "all the hangs went away".

Chosen by us, because the report does not say:
- 10 files of 1,000 rows each, 4 ranks, 2 workers per rank, batch size 32.
- Files are lists of numbers in memory instead of parquet files, so that no extra package is
  needed. np.array_split is replaced by the same split in plain Python.

With these numbers, 10 files are split into 8 parts of 2, 2, 1, 1, 1, 1, 1, 1 files. Parts 0 and
1 belong to worker 0 of ranks 0 and 1, so ranks 0 and 1 read 3 files and ranks 2 and 3 read 2.
"""

import torch
import torch.distributed as dist
from common import FEATURES, train
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

FILES = [1000] * 10  # rows per file
BATCH_SIZE = 32
NUM_WORKERS = 2


def array_split(items, parts):
    """Same split as numpy.array_split: the first parts get one item more."""
    size, extra = divmod(len(items), parts)
    result, start = [], 0
    for part in range(parts):
        end = start + size + (1 if part < extra else 0)
        result.append(items[start:end])
        start = end
    return result


class ParquetLikeDataset(IterableDataset):
    def __init__(self):
        # As in the report: rank and world size are stored when the dataset is made.
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()

    def __iter__(self):
        worker_total_num = get_worker_info().num_workers * self.world_size
        global_worker_id = get_worker_info().id * self.world_size + self.rank
        files = array_split(list(range(len(FILES))), worker_total_num)[global_worker_id]
        for file in files:
            for row in range(FILES[file]):
                yield torch.full((FEATURES,), float(row))


def build_dataloader():
    return DataLoader(
        ParquetLikeDataset(),
        shuffle=False,
        batch_size=BATCH_SIZE,
        drop_last=True,
        num_workers=NUM_WORKERS,
    )


if __name__ == "__main__":
    train(build_dataloader)
