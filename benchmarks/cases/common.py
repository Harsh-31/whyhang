"""A small but real DDP training loop, shared by all benchmark cases.

Each case only changes the data (or, in case d, one line after training). The loop is what a
startup's training script typically looks like: DDP model, backward pass, optimizer step, and a
metric averaged across ranks at the end of each epoch.
"""

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

EPOCHS = 1
FEATURES = 16
# BENCHMARK_DDP=0 averages gradients with plain all_reduce calls instead of DDP. Needed on macOS,
# where PyTorch crashes when DDP is created with TORCH_DISTRIBUTED_DEBUG=DETAIL.
USE_DDP = os.environ.get("BENCHMARK_DDP", "1") == "1"


class Samples(torch.utils.data.Dataset):
    """Random-looking but fixed data: the content does not matter, only how much there is."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        return torch.randn(FEATURES, generator=generator)


def train(build_dataloader, end_of_epoch=None):
    """Run the training loop. Started by run_comparison.py with RANK, WORLD_SIZE etc. set."""
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.manual_seed(0)
    model = nn.Linear(FEATURES, 1)
    if USE_DDP:
        model = DistributedDataParallel(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = build_dataloader()

    for epoch in range(EPOCHS):
        for item in (loader.sampler, loader.dataset):
            if hasattr(item, "set_epoch"):
                item.set_epoch(epoch)
        total = torch.zeros(1)
        steps = 0
        for batch in loader:
            loss = model(batch).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()  # DDP averages the gradients across all ranks here
            if not USE_DDP:
                average_gradients(model)
            optimizer.step()
            total += loss.detach()
            steps += 1
        # Average the loss over all ranks for logging.
        (end_of_epoch or average_across_ranks)(total)
        print(f"rank {rank}: epoch {epoch} done after {steps} steps", flush=True)

    dist.destroy_process_group()
    print(f"rank {rank}: finished", flush=True)


def average_gradients(model):
    for parameter in model.parameters():
        dist.all_reduce(parameter.grad)
        parameter.grad /= dist.get_world_size()


def average_across_ranks(value):
    dist.all_reduce(value)
    value /= dist.get_world_size()


def world_size():
    return int(os.environ["WORLD_SIZE"])
