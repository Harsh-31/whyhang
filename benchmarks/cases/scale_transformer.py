"""Scale test: a small transformer trained on ~50k samples, with the uneven sampler of case a.

Rank 3 gets one batch fewer, so the job freezes at the end of epoch 1. The question is how long
each tool needs to tell you, when there is a real (if small) model to train first.

Gradients are averaged with one all_reduce over all of them per step, as DDP does with its
buckets. DDP itself is not used, because PyTorch crashes on macOS when DDP is created with
TORCH_DISTRIBUTED_DEBUG=DETAIL (see RESULTS.md).
"""

import time

import torch
import torch.distributed as dist
from common import setup
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

VOCABULARY = 2000
SEQUENCE = 128
WIDTH = 256
LAYERS = 4
HEADS = 4
BATCH_SIZE = 32
WORLD = 4
# 391 full batches per rank, minus one sample on the last rank: rank 3 gets 390 batches.
DATASET_SIZE = WORLD * BATCH_SIZE * 391 - 1  # 50,047


class Tokens(Dataset):
    """Token sequences. Each one is made from its index, so every run sees the same data."""

    def __len__(self):
        return DATASET_SIZE

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        return torch.randint(VOCABULARY, (SEQUENCE + 1,), generator=generator)


class EveryNth(Sampler):
    """Rank r takes samples r, r+4, r+8, ... It does not even out the leftovers."""

    def __init__(self, size):
        self.indices = range(dist.get_rank(), size, dist.get_world_size())

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def build_dataloader():
    data = Tokens()
    return DataLoader(data, batch_size=BATCH_SIZE, sampler=EveryNth(len(data)), drop_last=True)


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY, WIDTH)
        self.position = nn.Parameter(torch.zeros(SEQUENCE, WIDTH))
        layer = nn.TransformerEncoderLayer(WIDTH, HEADS, 4 * WIDTH, dropout=0.0, batch_first=True)
        self.layers = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.head = nn.Linear(WIDTH, VOCABULARY)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(SEQUENCE))

    def forward(self, tokens):
        hidden = self.embed(tokens) + self.position
        return self.head(self.layers(hidden, mask=self.mask, is_causal=True))


def average_gradients(model):
    gradients = [parameter.grad for parameter in model.parameters()]
    flat = torch.cat([gradient.flatten() for gradient in gradients])
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    offset = 0
    for gradient in gradients:
        gradient.copy_(flat[offset : offset + gradient.numel()].view_as(gradient))
        offset += gradient.numel()


def main():
    start = time.monotonic()
    device = setup()  # BENCHMARK_DEVICE=cuda: NCCL on GPUs; default: Gloo on CPU
    rank = dist.get_rank()
    torch.manual_seed(0)
    model = TinyTransformer().to(device)
    for parameter in model.parameters():  # same start on every rank, as DDP would do
        dist.broadcast(parameter.data, src=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = build_dataloader()
    if rank == 0:
        params = sum(p.numel() for p in model.parameters())
        print(f"{params:,} parameters, {len(loader)} batches on rank 0", flush=True)

    total = torch.zeros(1, device=device)
    for step, tokens in enumerate(loader, start=1):
        tokens = tokens.to(device)
        logits = model(tokens[:, :-1])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        average_gradients(model)
        optimizer.step()
        total += loss.detach()
        if step % 50 == 0:
            print(f"rank {rank}: step {step} at {time.monotonic() - start:.1f} s", flush=True)

    print(f"rank {rank}: end of epoch 1 at {time.monotonic() - start:.1f} s", flush=True)
    dist.all_reduce(total)  # the ranks that still have a batch are waiting elsewhere: freeze
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
