# whyhang vs PyTorch's debug mode

Can whyhang find uneven-data freezes as well as PyTorch's own `TORCH_DISTRIBUTED_DEBUG=DETAIL`?
These are the real results of two runs on one machine, including where PyTorch does better.

## Setup

| | |
|---|---|
| Machine | Apple M5 (10 cores), macOS 26.5.1, arm64 |
| PyTorch | 2.16.0 (CPU, Gloo backend) |
| Python | 3.12.14 |
| whyhang | commit `59b76c4` |
| Ranks | 4 CPU processes, one machine |
| Time limit | 60 seconds for every run, for both tools |
| Runs | The whole comparison ran twice. All results matched; only the seconds varied a little. |

### The four cases

All four are small but real DDP training scripts in [`cases/`](cases/). They share one training loop ([`cases/common.py`](cases/common.py)): a linear model, backward pass, optimizer step, and a loss averaged across ranks at the end of the epoch.

| Case | What is wrong | Different rank |
|---|---|---|
| a | A custom sampler splits the data unevenly (with `drop_last=True`). | 3 is one batch short |
| b | An `IterableDataset` (a stream) ends early. | 2 is one batch short |
| c | Each rank loads its own data, and one rank's data is smaller. | 1 is one batch short |
| d | Same data on every rank, but rank 0 calls `broadcast` while the others call `all_reduce`. **whyhang v0.1 is not meant to catch this.** | 0 |

### How PyTorch was run

Three ways, so that each one gets a fair chance:

- **Normal run.** The DDP training, without debug mode. This is what a user normally sees.
- **DETAIL, DDP.** The same training with `TORCH_DISTRIBUTED_DEBUG=DETAIL`.
- **DETAIL, plain all_reduce.** The same training, but gradients are averaged with plain `all_reduce` calls instead of DDP. We added this because of the crash described below.

The ranks are started the way `torchrun` starts them on one machine (`RANK`, `WORLD_SIZE`, `MASTER_ADDR=127.0.0.1`, ...), but directly, so that nothing looks up this computer's name on the network. Both tools use only the loopback interface.

## Results

Seconds: first run / second run, from start until the answer (or until the time limit).

| Case | Tool | Found it? | Seconds | Correct rank named? | Cause explained? |
|---|---|---|---|---|---|
| a | PyTorch, normal run | no: ranks 0–2 froze, rank 3 aborted with a Gloo error | 60 / 60 (limit) | no | no |
| a | PyTorch, DETAIL, DDP | no: PyTorch crashed when DDP was created | 1.6 / 1.6 | no | no |
| a | PyTorch, DETAIL, plain all_reduce | **yes** | 1.6 / 1.9 | **yes** (rank 3, by 3 of 4 ranks) | partly |
| a | whyhang | **yes** | 0.6 / 0.6 | **yes** (rank 3) | **yes**: custom sampler, with file and line |
| b | PyTorch, normal run | no: ranks 0, 1 and 3 froze, rank 2 aborted with a Gloo error | 60 / 60.1 (limit) | no | no |
| b | PyTorch, DETAIL, DDP | no: PyTorch crashed when DDP was created | 1.5 / 1.5 | no | no |
| b | PyTorch, DETAIL, plain all_reduce | **yes** | 1.5 / 1.9 | **yes** (rank 2, by 3 of 4 ranks) | partly |
| b | whyhang | **yes** | 0.6 / 0.6 | **yes** (rank 2) | **yes**: stream ended early, with file and line |
| c | PyTorch, normal run | no: ranks 0, 2 and 3 froze, rank 1 aborted with a Gloo error | 60 / 60 (limit) | no | no |
| c | PyTorch, DETAIL, DDP | no: PyTorch crashed when DDP was created | 1.4 / 1.7 | no | no |
| c | PyTorch, DETAIL, plain all_reduce | **yes** | 1.8 / 1.5 | **yes** (rank 1, by 3 of 4 ranks) | partly |
| c | whyhang | **yes** | 0.6 / 0.6 | **yes** (rank 1) | **yes**: ranks load different amounts of data (64 vs 60 samples) |
| d | PyTorch, normal run | no: all 4 ranks froze | 60 / 60 (limit) | no | no |
| d | PyTorch, DETAIL, DDP | no: PyTorch crashed when DDP was created | 1.5 / 1.6 | no | no |
| d | PyTorch, DETAIL, plain all_reduce | **yes** | 1.5 / 1.5 | **yes** (rank 0, by 3 of 4 ranks) | **yes**: BROADCAST on rank 0, ALLREDUCE on the others |
| d | whyhang | **no**: said "OK", as expected for v0.1 | 0.6 / 0.6 | no | no |

"Found it?", seconds and "correct rank named?" were measured by [`run_comparison.py`](run_comparison.py). "Cause explained?" is our judgement from reading the messages, explained below.

### What each tool says

**PyTorch, normal run.** The short rank aborts with:

```
libc++abi: terminating due to uncaught exception of type gloo::EnforceNotMet:
[enforce fail at .../gloo/transport/uv/pair.cc:253] op.nread == op.preamble.nbytes.
```

The other ranks print nothing and wait until they are killed. This is the freeze that whyhang is about.

**PyTorch, DETAIL, plain all_reduce** (case a, shortened):

```
RuntimeError: Detected mismatch between collectives on ranks. Rank 0 is running collective:
CollectiveFingerPrint(SequenceNumber=14, OpType=ALLREDUCE, TensorShape=[1, 16], ...),
but Rank 3 is running collective: CollectiveFingerPrint(SequenceNumber=0, OpType=GATHER) ...
```

It stops the job within seconds instead of freezing, and three of the four ranks name the right rank. We call the explanation "partly" for cases a to c because:

- it says *which operation* differs, not *why*; nothing mentions data or batches
- the different rank's own message is confusing: rank 3 says that rank 0 runs `SCATTER`, an operation the user never called
- the other ranks only report shapes ([1] vs [1, 16]), and the user has to work out that rank 3 left the training loop early

For case d, the message *is* the cause, `BROADCAST` versus `ALLREDUCE`, so it explains it fully.

**whyhang** (case a):

```
Likely cause:
  Custom sampler "EveryNth" (case_a_custom_sampler.py:13) gave rank 3 fewer samples than
  the other ranks.

  drop_last=True on the DataLoader does not fix this. ...
```

## Scale test: a small transformer and 50,047 samples

The four cases above train for about a second, so their times say little. This test trains a real (if small) model, to measure how long each tool needs when PyTorch has to train until the freeze.

| | |
|---|---|
| Script | [`cases/scale_transformer.py`](cases/scale_transformer.py), run by [`run_scale.py`](run_scale.py) |
| Model | Transformer, 4 layers, width 256, 4 heads, sequence length 128: 4,217,808 parameters |
| Data | 50,047 token sequences, batch size 32, the uneven sampler of case a: ranks 0–2 get 391 batches, rank 3 gets 390 |
| Training | 4 CPU ranks, 1 thread each, AdamW. Gradients averaged with one `all_reduce` per step, like a DDP bucket. DDP itself is not used because of the macOS crash below. |
| Time limit | 15 minutes per run. **No run reached it.** |
| Runs | Two complete runs |

| Tool | Found it? | Seconds (run 1 / run 2) | Correct rank? | Cause explained? |
|---|---|---|---|---|
| PyTorch DETAIL | yes, at the end of epoch 1 | **226.2 / 181.7** | yes (rank 3, by 3 of 4 ranks) | partly: `ALLREDUCE` of shape [4217808] versus [1] |
| PyTorch, normal run | no: rank 3 aborted with the Gloo error, ranks 0–2 were still frozen 30 s later | freeze began at 168.4 / 174.4 | no | no |
| whyhang (fast path) | yes | **0.7 / 0.7** | yes (rank 3) | yes: custom sampler, with file and line |
| whyhang `--full` (loads every sample) | yes | 0.6 / 0.6 | yes (rank 3) | yes |

What this shows:

- **PyTorch DETAIL needs the whole epoch.** It can only report the mismatch when training reaches it: here after 3 to 4 minutes of training on CPU. The time grows with the size of the model and the data, because DETAIL has to train until the freeze.
- **whyhang does not train.** It took under a second, whether it only read indices or loaded all 50,047 samples.
- **DETAIL's slowdown is not clear.** Training with DETAIL reached the end of epoch 1 34% later than without it in run 1 (224.6 s vs 167.3 s), but only 4% later in run 2 (180.3 s vs 173.3 s). Two runs are not enough to measure it.

Be careful with these numbers:

- **The samples here are cheap to make.** Each one is generated from its index, so `whyhang --full` loaded 50,047 samples in under a second. Real data that is read from disk, decoded or tokenized is slower, and `--full` time then grows with it. The fast path only reads indices, so it does not depend on how slow the samples are.
- **Training on CPU is not training on GPUs.** On GPUs, the epoch would be much faster, but you pay for GPU time while waiting. We did not measure on GPUs.
- **The bug is at the end of epoch 1.** If the uneven count only appears in a later epoch, for example because a sampler shuffles differently per epoch, DETAIL needs to train even longer. whyhang can check several epochs with `--epochs`.

## How much setup each tool needed

| | PyTorch DETAIL | whyhang |
|---|---|---|
| Change to the code | None on Linux (not tested here). On macOS, replace DDP with plain `all_reduce` calls, because of the crash below. | The DataLoader must be built by a function without arguments, and the file needs an `if __name__ == "__main__":` guard. Our scripts already had both. |
| What must run | The whole training job, up to the point where it would freeze: model, data, optimizer. On a laptop, that means the code must also work on CPU with Gloo. | Only the DataLoader function. No model, no training. |
| Command | Set `TORCH_DISTRIBUTED_DEBUG=DETAIL` and start the job as usual. | `whyhang count file:function --world-size 4` |

## Where PyTorch does better

- **It catches more kinds of bugs.** DETAIL checks every collective operation, so it found case d, which whyhang cannot find. It should also find a `break` on one rank, collectives in a different order, and other mismatches that have nothing to do with data (not tested here).
- **It sees the real job.** It runs your real training with your real data. whyhang only looks at the DataLoader, and its fast path does not load samples.
- **No restructuring needed** (on Linux): one environment variable.

## Where whyhang does better

- **It explains the cause in plain words**, names the class, file and line, and says how to fix it.
- **No training needed**: it does not need the model, an optimizer or GPUs, and it does not need to run until the freeze.
- **It works on macOS** with code that uses DDP, where DETAIL crashed.

## PyTorch crashes with DETAIL and DDP on macOS

Creating `DistributedDataParallel` with `TORCH_DISTRIBUTED_DEBUG=DETAIL` crashed every time with a segmentation fault on this Mac, inside PyTorch's own DDP logging (`Logger.set_construction_data_and_log`, called from `DistributedDataParallel.__init__`). A tiny script with only `init_process_group`, one `all_reduce` and `DistributedDataParallel(nn.Linear(16, 1))` crashes the same way. We saw it with:

- PyTorch 2.16.0, Python 3.12
- PyTorch 2.15.0, Python 3.12
- PyTorch 2.11.0, Python 3.14

With `TORCH_DISTRIBUTED_DEBUG=INFO`, and without debug mode, DDP works. We have not checked whether this is already reported to PyTorch.

## Limits of this comparison

- **We wrote the cases, and we also wrote whyhang.** Three of the four cases are the kind of bug that whyhang is built for. The cases are small and synthetic, not taken from real bug reports yet.
- **Not tested on Linux or with GPUs.** DETAIL with DDP probably works on Linux, as most users run it there. With NCCL on GPUs, DETAIL may behave differently. All runs here are Gloo on CPU.
- **The seconds of the four cases say little about real jobs**, because each trains for about a second. The scale test above is closer, but it is still a small model on CPU, not a real job on GPUs.
- **DETAIL's slowdown of normal training is not clear**: 34% in one run and 4% in the other (see the scale test).
- **One machine, two runs** of each test.

## Run it yourself

From the repository root, with whyhang installed (`pip install -e .`):

```bash
python benchmarks/run_comparison.py --timeout 60
python benchmarks/run_scale.py --timeout 900    # the scale test, about 7 minutes
```

`run_comparison.py` writes the table to `benchmarks/last_run.md` and all details to `benchmarks/last_run.json`. `run_scale.py` writes `benchmarks/scale_run.json`. Both write the log of every rank to `benchmarks/logs/`. The full run takes about 5 minutes, because the four normal runs wait for the time limit.

The exact commands it runs, for one case:

```bash
cd benchmarks/cases

# PyTorch: 4 processes like this, with RANK and LOCAL_RANK set to 0, 1, 2 and 3.
# Use GLOO_SOCKET_IFNAME=lo on Linux. Add BENCHMARK_DDP=0 for the plain all_reduce version.
RANK=0 LOCAL_RANK=0 WORLD_SIZE=4 MASTER_ADDR=127.0.0.1 MASTER_PORT=<free port> \
GLOO_SOCKET_IFNAME=lo0 OMP_NUM_THREADS=1 TORCH_DISTRIBUTED_DEBUG=DETAIL \
python -X faulthandler case_a_custom_sampler.py

# whyhang
whyhang count case_a_custom_sampler:build_dataloader --world-size 4 --timeout 60 --json
```
