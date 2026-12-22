# whyhang

In multi-GPU training, every GPU process ("rank") must take part in each shared step. If one rank runs out of batches before the others, the others wait for it. In our tests on 4 NVIDIA GPUs, the job then froze for 10 minutes without a word, until PyTorch's timeout; after that, a rank stayed frozen for good, or every rank exited as if training had succeeded. **whyhang finds this on a normal computer, without a GPU, before you start the job, and explains the cause in plain words.**

## Results so far

Measured on 4 NVIDIA L4 GPUs and on Linux CPUs (one run each, on Modal), and on one Mac (Apple M5, CPU only, two runs). Details and every command: [benchmarks/RESULTS.md](https://github.com/Harsh-31/whyhang/blob/master/benchmarks/RESULTS.md).

- **Seconds, before training.** whyhang answered in 3 to 8 seconds on Linux and in under a second on the Mac, because it does not train. PyTorch's debug mode (`TORCH_DISTRIBUTED_DEBUG=DETAIL`) has to train until the end of the epoch first: for a small transformer (4.2M parameters, 50,047 samples), 18.5 seconds on the 4 GPUs and 3 to 4 minutes on the Mac. Real jobs have much longer epochs; we did not measure one.
- **Without any tool, the GPU job gave no useful error.** In 7 cases on GPUs, the job showed nothing for 10 minutes, then printed `Operation timed out after 600000 ms`. In 4 cases one rank stayed frozen after that; in 2, every rank exited with code 0, as if training had succeeded.
- **The counts match what the GPUs really did.** For every rank that reached the end of its data on the 4 GPUs (21 ranks over 7 cases, plus 4 in a second run of case a), the number of steps it ran was exactly the number of batches whyhang had counted on CPU. The 3 ranks that froze before the end were the ones whyhang said have more batches.
- **4 real bug reports.** We reproduced four public reports about uneven batches and IterableDataset hangs (from the PyTorch forum, PyTorch GitHub and Hugging Face GitHub). whyhang found all four and named every short rank and the cause. Debug mode also found all four, but its messages clearly pointed to a short rank in only one of them, and even there it missed the second short rank.
- **Debug mode catches bugs that whyhang does not.** See [below](#what-pytorchs-debug-mode-does-better).

## Install

It needs Python 3.10 or newer and PyTorch. It is tested on macOS and on Linux (in Modal's containers). Windows is not supported.

```bash
pip install whyhang
```

Or from source:

```bash
git clone https://github.com/Harsh-31/whyhang.git
cd whyhang
pip install .
```

## Try it in 5 minutes

The [examples/](https://github.com/Harsh-31/whyhang/tree/master/examples) folder has a training script with a hidden bug: a custom sampler that does not even out the leftovers.

```bash
cd examples
whyhang count uneven_sampler:build_dataloader --world-size 4
```

```
PROBLEM: ranks do not get the same number of batches (epoch 0)

           batches   samples
  rank 0      1052      8416
  rank 1      1052      8416
  rank 2      1052      8416
  rank 3      1051      8415   <- stops first

What can happen:
  Ranks 0, 1 and 2 start batch 1052, but rank 3 has no batch left.
  Training will probably freeze there, unless your loop handles uneven data.

Likely cause:
  Custom sampler "EveryNth" (uneven_sampler.py:21) gave rank 3 fewer samples
  than the other ranks.

  drop_last=True on the DataLoader does not fix this. It drops the last,
  incomplete batch on each rank separately. It does not make the ranks equal.

How to fix it:
  Make the sampler give every rank the same number of samples: drop the extra
  samples, or pad by repeating a few. PyTorch's DistributedSampler does this.

Method: counted batches of indices. The samples themselves were not loaded.
```

The fixed version uses `DistributedSampler`:

```bash
whyhang count fixed_sampler:build_dataloader --world-size 4
```

```
OK: all 4 ranks got 1052 batches (1 epoch checked).
This checks batch counts only. It does not prove that training cannot freeze.
```

`--world-size` is the number of GPUs you will train on. whyhang starts that many CPU processes, one per simulated rank.

## Use it on your own code

whyhang needs a function, without arguments, that returns your DataLoader. If your script builds the DataLoader inside the training code, move it into a function:

Before:

```python
# train.py
dist.init_process_group("nccl")
dataset = MyDataset("data/")
loader = DataLoader(dataset, batch_size=32, sampler=MySampler(dataset))
for epoch in range(10):
    for batch in loader:
        ...
```

After:

```python
# train.py
def build_dataloader():
    dataset = MyDataset("data/")
    return DataLoader(dataset, batch_size=32, sampler=MySampler(dataset))


def main():
    dist.init_process_group("nccl")
    loader = build_dataloader()
    for epoch in range(10):
        for batch in loader:
            ...


if __name__ == "__main__":
    main()
```

Then run, from the folder that contains `train.py`:

```bash
whyhang count train:build_dataloader --world-size 8
```

Two things matter:

- **The `if __name__ == "__main__":` guard.** whyhang imports your file. Without the guard, importing it starts training.
- **`init_process_group()` stays outside `build_dataloader()`.** whyhang has already connected its simulated ranks, so `dist.get_rank()` and `DistributedSampler` work inside your function. If the call must stay, guard it with `if not dist.is_initialized():`.

whyhang sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` in each simulated rank, as `torchrun` does, and hides all GPUs.

## What whyhang catches

It counts the batches every rank gets, compares them, and names a cause only when it has evidence:

- **A custom sampler** that gives ranks different numbers of samples, with the class, file and line, and whether `drop_last=True` hides it
- **A custom batch sampler** that gives ranks different numbers of batches
- **An IterableDataset** (a stream) that ends earlier on some ranks
- **Ranks that load different amounts of data**, for example each rank reading its own shard
- **`len(loader)` that is wrong**, which throws off learning rate schedules and progress bars
- **A last batch of a different size** on some ranks, shown as a note, not a problem

If there is no evidence for a cause, it says "Cause unknown" and shows what it saw.

For a normal DataLoader, whyhang only reads the batches of sample indices, without loading the samples. That is why it is fast. Use `--full` to load the real data.

## What whyhang does not catch

- A `break` or `return` on only one rank inside the training loop
- Ranks calling different operations, or the same ones in a different order
- Freezes caused by GPUs, CUDA, NCCL or the network
- Differences that only appear with the real data, if you test with sample data
- It may report uneven counts that are harmless, for example if your loop uses DDP's `join()` or a fixed number of steps

An "OK" means: every rank got the same number of batches in the epochs checked. It does not mean the job cannot freeze.

## What PyTorch's debug mode does better

`TORCH_DISTRIBUTED_DEBUG=DETAIL` checks every collective operation while your job runs. In our tests:

- **It found a bug whyhang cannot find.** In [case d](https://github.com/Harsh-31/whyhang/blob/master/benchmarks/cases/case_d_different_operations.py), every rank gets the same data, but rank 0 calls `broadcast` while the others call `all_reduce`. Debug mode named the operations and rank 0. whyhang said "OK".
- **It sees your real job**, with your real data and model. whyhang only looks at the DataLoader.
- **It needs no code changes** on GPUs: one environment variable. On 4 NVIDIA GPUs it worked with DDP and found every case in 9 to 12 seconds.

What it does less well: it has to train until the freeze, it names the operation that differs but not the data problem behind it, and it often does not say clearly which rank is short. With 2 ranks, each rank blames the other. On CPU, it crashed every time when DDP was used: on macOS in PyTorch 2.11, 2.15 and 2.16, and on Linux in Modal's sandbox in PyTorch 2.16 ([details](https://github.com/Harsh-31/whyhang/blob/master/benchmarks/RESULTS.md#pytorch-crashes-with-detail-and-ddp-on-macos)).

The two tools work well together: whyhang before you start a job, debug mode when a job freezes for a reason whyhang does not check.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--world-size N` | required | Number of ranks to simulate, 2 or more |
| `--epochs N` | 1 | Epochs to check |
| `--max-batches N` | no limit | Stop each rank after N batches per epoch |
| `--timeout SECONDS` | 300 | Time limit for the whole run |
| `--full` | off | Always load the real data, never only the indices |
| `--json` | off | Print machine-readable output. Only JSON goes to stdout; prints from your code go to stderr. |

| Exit code | Meaning |
|---|---|
| 0 | All ranks got the same count |
| 1 | Counts are different |
| 2 | Error in your code, the command or whyhang |
| 3 | Not sure: the time limit or batch limit was reached before an answer |

The exit codes are the same with `--json`.

## Privacy

whyhang runs only the function you name, on your computer. It sends nothing anywhere. The simulated ranks talk to each other only through this computer's loopback interface (`127.0.0.1`).

## License

Apache-2.0. See [LICENSE](https://github.com/Harsh-31/whyhang/blob/master/LICENSE).
