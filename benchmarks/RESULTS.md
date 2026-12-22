# whyhang vs PyTorch's debug mode

Can whyhang find uneven-data freezes as well as PyTorch's own `TORCH_DISTRIBUTED_DEBUG=DETAIL`?
These are the real results, including where PyTorch does better: first on 4 NVIDIA GPUs and
on Linux CPUs (one run each, on Modal), then on a Mac (two runs, CPU only).

## On NVIDIA GPUs and Linux (Modal)

| | GPU run | Linux CPU run |
|---|---|---|
| Hardware | 4 x NVIDIA L4, one node | 24 vCPUs, no GPU |
| Training | NCCL 2.32.3, one GPU per rank | Gloo, as on the Mac |
| Software | PyTorch 2.16.0+cu132, Python 3.12.16, Linux in Modal's gVisor sandbox (`4.19.0-gvisor`) | the same |
| Time limit | 900 s per run (longer than NCCL's default timeout of 600 s) | 60 s per run |
| Results | [`results-modal-full-L4x4-20261221-184102/`](results-modal-full-L4x4-20261221-184102/) | [`results-modal-cpu-20261221-181330/`](results-modal-cpu-20261221-181330/) |
| Command | `modal run --detach benchmarks/modal_app.py --stage full` | `modal run benchmarks/modal_app.py --stage cpu` |

Each was run once. The cases and reports are the same scripts as on the Mac (described below);
only the device changes. whyhang itself always runs on CPU. The Linux CPU run also ran the test
suite: 69 passed, 1 skipped (`test_ranks_only_talk_inside_this_computer`).

### Results on 4 GPUs

| Case | whyhang | PyTorch DETAIL (DDP) | PyTorch, normal run |
|---|---|---|---|
| a: custom sampler | **yes**, 3.7 s, rank 3, cause: custom sampler | yes, 10.4 s, rank 3 | timed out at 612 s, then **every rank exited with code 0** |
| b: stream ends early | **yes**, 3.8 s, rank 2, cause: stream | yes, 11.3 s, rank 2 | timed out at 612 s, then **every rank exited with code 0** |
| c: different data size | **yes**, 3.1 s, rank 1, cause: different data | yes, 11.2 s, rank 1 | ranks 0, 2, 3 timed out; **rank 1 still frozen at 900 s** |
| d: different operations | **no** (says "OK", as expected) | yes, 11.7 s, rank 0 | ranks 1–3 timed out; **rank 0 still frozen at 900 s** |
| report 1 | **yes**, 8.0 s, ranks 2 and 3 | yes, 12.3 s, rank **unclear** (tie: 0 and 2) | timed out, ranks 0 and 1 aborted at 624 s |
| report 2 | **yes**, 3.1 s, rank 1 | yes, 11.7 s, rank **unclear** (each blames the other) | rank 0 timed out and exited with an error; **rank 1 still frozen at 900 s** |
| report 3 | **yes**, 3.2 s, rank 1 | yes, 10.3 s, rank **unclear** (each blames the other) | rank 0 timed out; **rank 1 still frozen at 900 s** |
| report 4 | skipped: needs 8 GPUs | skipped | skipped |

DETAIL with plain `all_reduce` instead of DDP gave the same answers, 1 to 3 seconds faster.

What a user sees in a normal run on GPUs:

- **No error for 10 minutes.** The job just stops making progress. After NCCL's default timeout
  of 600 s, the waiting ranks print `Operation timed out after 600000 ms`, which says nothing
  about data, batches or which rank is short.
- **Then, in 2 of 7 cases, success.** In cases a and b, `destroy_process_group()` treated the
  timed-out work as a no-op (`finalize() raised, treating as no-op`), the script went on and
  every rank exited with code 0. A scheduler or CI job would count this run as passed.
- **In 4 of 7 cases, a frozen rank that never stops.** The rank that ran out of data (or, in
  case d, called a different operation) printed no timeout and was still frozen at 900 s, still
  holding its GPU. A launcher like `torchrun` waits for every rank, so the job would not end.
- **The short rank often said its epoch was done.** In cases a to c, report 3 and the scale
  test, every rank printed the end of its epoch, also the rank that had one batch fewer. Its last
  `all_reduce` (the loss: 1 value) was matched with the others' gradient `all_reduce` (17
  values), and NCCL did not notice. The freeze only came after that.

`report_1` took 8.0 s with whyhang, longer than the others, for the same reason as on the Mac: it
uses 2 DataLoader workers per rank.

### whyhang's counts against what the GPUs really did

The answer key above says which rank is short. This check does not rely on it: it compares the
number of batches whyhang counted for each rank, on CPU before training, with the number of
steps that rank really ran on the GPUs. The training loop prints
`rank R: epoch 0 done after N steps` when a rank runs out of batches, one step per batch.
`python benchmarks/check_counts.py` reads those lines from the normal runs; the tables are in
`count_check.md` in each results folder.

| Run | Ranks with a real count in the logs | Same count as whyhang |
|---|---|---|
| Full run (7 cases) | 21 | 21 |
| Smoke test (case a) | 4 | 4 |

Three ranks (ranks 0 and 1 in report 1, rank 0 in report 2) froze before reaching the end of
their data, so their real count is not in the logs. They are the three ranks that whyhang said
have more batches than the shortest rank, which is why they were left waiting. The scale test
logs only every 50th step, so it is not part of this check, and the Linux CPU run has no counts
to compare because its ranks stopped with errors before the end of their data. A copy of the
smoke-test logs with one count changed made the check fail, as it should.

### Scale test on 4 GPUs

The small transformer from the scale test below, on 4 L4 GPUs:

| Tool | Found it? | Seconds | Correct rank? | Cause explained? |
|---|---|---|---|---|
| PyTorch DETAIL | yes, at the end of epoch 1 | **18.5** | yes (rank 3) | partly |
| PyTorch, normal run | no: the epoch ended at 12.7 s on every rank, then all timed out, and **every rank exited with code 0** at 619 s | 619.1 | no | no |
| whyhang (fast path) | yes | **4.7** | yes (rank 3) | yes: custom sampler, with file and line |
| whyhang `--full` | yes | 3.5 | yes (rank 3) | yes |

On GPUs this model trains one epoch in about 13 seconds, so DETAIL answers in 18.5 s instead of
3 to 4 minutes on the Mac. whyhang's lead in speed is small here. It grows with the time an epoch
takes, which is much longer in real jobs; we did not measure a real job.

### Results on Linux CPUs

whyhang gave the same answers as on the Mac and on the GPUs: it found all 7 uneven-data bugs,
named every short rank and the cause, and said "OK" for case d. Each run took 2.7 to 6.8 s (0.5
to 0.8 s on the Mac; most of this is probably the slower start of Python and PyTorch in the
container).

PyTorch behaved differently than on the Mac:

- **The normal run mostly crashed instead of freezing.** In 6 of 8 cases every rank exited
  within 6 to 10 seconds, with Gloo errors such as `Connection reset by peer`. Only case d and
  report 3 froze until the time limit. On the Mac, the other ranks kept waiting.
- **DETAIL with DDP crashed here too**, with a segmentation fault when DDP was created, in all 8
  cases, as on the Mac. It did not crash on the GPUs. This sandbox is not a normal Linux kernel,
  so this may not happen on other Linux machines.
- DETAIL with plain `all_reduce` found all 8, as on the Mac.
- Scale test: whyhang 3.7 s, DETAIL 244 s (at the end of epoch 1). The normal run crashed at
  256 s.

## On a Mac (CPU only)

Everything from here on was measured on the Mac, unless a section says otherwise.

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
- **Training on CPU is not training on GPUs.** On GPUs the epoch is much faster: on 4 L4 GPUs, DETAIL answered in 18.5 s ([above](#scale-test-on-4-gpus)).
- **The bug is at the end of epoch 1.** If the uneven count only appears in a later epoch, for example because a sampler shuffles differently per epoch, DETAIL needs to train even longer. whyhang can check several epochs with `--epochs`.

## Reproductions of public bug reports

Four real reports, each reproduced as a small training script in [`cases/`](cases/). The docstring of each script links the report and says which details come from the report and which we chose because the report does not give them. We used the same training loop, time limit and method as for the four cases above.

| # | Report | What happens | Ranks |
|---|---|---|---|
| 1 | [Iterable Dataset Reading from Disk - Hangs DDP](https://discuss.pytorch.org/t/iterable-dataset-reading-from-disk-hangs-ddp/197268) (PyTorch forum, 2024) | An IterableDataset splits parquet files across ranks and DataLoader workers with `np.array_split`. The poster confirmed that the hangs went away once every rank used the same number of batches. | 4 |
| 2 | [Data missing with torchdata + ddp?](https://discuss.pytorch.org/t/data-missing-with-torchdata-ddp/161475) (PyTorch forum, 2022) | 17 tar files (16 x 5,120 entries and 1 x 2,730) are shared out by file over 2 GPUs. A PyTorch maintainer replied that it "should be hanging at the end of epoch caused by the unbalanced data". **The poster reported missing samples, not a hang**; the hang is the maintainer's prediction. | 2 |
| 3 | [streaming datasets doesn't work properly with multi-node](https://github.com/huggingface/datasets/issues/6623) (huggingface/datasets #6623, 2024) | 5 samples, 2 GPUs, batch size 2, `split_dataset_by_node`: one GPU gets a second batch, the other gets nothing. | 2 |
| 4 | [How to do distributed training when each data loader may have a different # of samples?](https://discuss.pytorch.org/t/how-to-do-distributed-training-when-each-data-loader-may-have-a-different-of-samples/162404) (PyTorch forum, 2022) and [pytorch/pytorch #85775](https://github.com/pytorch/pytorch/issues/85775) | 800 samples on 8 GPUs, about 10% faulty samples are skipped, so shards end at different times. A PyTorch maintainer agreed this was the likely cause. | 8 |

What we changed to make them runnable without extra packages: report 1 uses lists in memory instead of parquet files, report 2 a plain IterableDataset instead of torchdata, report 3 the splitting rule from the `datasets` docstring instead of the `datasets` package, and report 4 a plain IterableDataset instead of DataPipes. In report 4, this moves the failure: the original timed out at the start of epoch 2, ours freezes at the end of epoch 1.

### Results

| # | Tool | Found it? | Seconds | Correct rank named? | Cause explained? |
|---|---|---|---|---|---|
| 1 | PyTorch, normal run | no: 3 ranks froze, rank 3 aborted | 60 (limit) | no | no |
| 1 | PyTorch, DETAIL, DDP | no: PyTorch crashed | 1.3 | no | no |
| 1 | PyTorch, DETAIL, plain all_reduce | **yes** | 12.7 | **unclear**: 2 ranks blame rank 0, 2 blame rank 2 (truth: ranks 2 and 3) | partly |
| 1 | whyhang | **yes** | 13.6 | **yes** (ranks 2 and 3) | **yes**: IterableDataset, with file and line |
| 2 | PyTorch, normal run | no: rank 1 froze, rank 0 aborted | 60 (limit) | no | no |
| 2 | PyTorch, DETAIL, DDP | no: PyTorch crashed | 1.1 | no | no |
| 2 | PyTorch, DETAIL, plain all_reduce | **yes** | 2.3 | **unclear**: each rank blames the other (truth: rank 1) | partly |
| 2 | whyhang | **yes** | 0.5 | **yes** (rank 1) | **yes** |
| 3 | PyTorch, normal run | no: both ranks froze | 60 (limit) | no | no |
| 3 | PyTorch, DETAIL, DDP | no: PyTorch crashed | 1.1 | no | no |
| 3 | PyTorch, DETAIL, plain all_reduce | **yes** | 1.1 | **unclear**: each rank blames the other (truth: rank 1) | partly |
| 3 | whyhang | **yes** | 0.5 | **yes** (rank 1) | **yes** |
| 4 | PyTorch, normal run | no: 6 ranks froze, ranks 0 and 2 aborted | 60 (limit) | no | no |
| 4 | PyTorch, DETAIL, DDP | no: PyTorch crashed | 2.7 | no | no |
| 4 | PyTorch, DETAIL, plain all_reduce | **yes** | 2.2 | **partly**: 6 of 8 ranks blame rank 0, 2 blame rank 1; rank 2 is not named (truth: ranks 0 and 2) | partly |
| 4 | whyhang | **yes** | 0.8 | **yes** (ranks 0 and 2) | **yes** |

What this shows:

- **Both tools found all four.** DETAIL stopped the job in seconds instead of letting it freeze, every time.
- **DETAIL is weak at naming the rank.** Each rank's message names one other rank it disagrees with. With 2 ranks, each one blames the other, so the messages alone do not say which rank ran out of data. You can work it out from the shapes in the messages: the short rank runs an `ALLREDUCE` of shape [1] while the others still average gradients of shape [1, 16]. With several short ranks, DETAIL named at most one of them.
- **whyhang named every short rank and the cause in all four.** But all four reports are IterableDataset problems, the kind whyhang is built to find, and we chose these reports ourselves.
- **Report 1 took 13 seconds with both tools.** It uses 2 DataLoader workers per rank, and on this Mac PyTorch takes about 10 seconds to close the workers at the end of an epoch. whyhang has to use the real DataLoader for an IterableDataset, so it pays this too.

### Reports we found but did not use

| Report | Why not |
|---|---|
| [Stucks on 8gpu training setting](https://discuss.pytorch.org/t/stucks-on-8gpu-training-setting/108788) | The poster later found the cause was their own `max_epochs` setting, not uneven batches. |
| [DDP Training Hangs after completing Epoch](https://discuss.pytorch.org/t/ddp-training-hangs-after-completing-epoch/217935) | Ranks call different classifiers: different operations, not uneven batches. Like case d, whyhang would not find it. |
| [Pytorch dataloader is freezing](https://discuss.pytorch.org/t/pytorch-dataloader-is-freezing/219939) | Cause confirmed (files sharded by rank), but no code, file counts or sizes, so we would have to guess. Also uses TorchRec model parallelism. |
| [Best practice for uneven dataset sizes with DistributedDataParallel](https://discuss.pytorch.org/t/best-practice-for-uneven-dataset-sizes-with-distributeddataparallel/67308) | One GPU gets one extra batch, but the post does not say how the data was split. |

## How much setup each tool needed

| | PyTorch DETAIL | whyhang |
|---|---|---|
| Change to the code | None on GPUs. On CPU (macOS, and Linux in Modal's sandbox), replace DDP with plain `all_reduce` calls, because of the crash below. | The DataLoader must be built by a function without arguments, and the file needs an `if __name__ == "__main__":` guard. Our scripts already had both. |
| What must run | The whole training job, up to the point where it would freeze: model, data, optimizer. On a laptop, that means the code must also work on CPU with Gloo. | Only the DataLoader function. No model, no training. |
| Command | Set `TORCH_DISTRIBUTED_DEBUG=DETAIL` and start the job as usual. | `whyhang count file:function --world-size 4` |

## Where PyTorch does better

- **It catches more kinds of bugs.** DETAIL checks every collective operation, so it found case d, which whyhang cannot find. It should also find a `break` on one rank, collectives in a different order, and other mismatches that have nothing to do with data (not tested here).
- **It sees the real job.** It runs your real training with your real data. whyhang only looks at the DataLoader, and its fast path does not load samples.
- **No restructuring needed** (on GPUs): one environment variable.

## Where whyhang does better

- **It explains the cause in plain words**, names the class, file and line, and says how to fix it.
- **No training needed**: it does not need the model, an optimizer or GPUs, and it does not need to run until the freeze.
- **It works on CPU** with code that uses DDP, where DETAIL crashed (on macOS, and on Linux in Modal's sandbox).

## PyTorch crashes with DETAIL and DDP on macOS

Creating `DistributedDataParallel` with `TORCH_DISTRIBUTED_DEBUG=DETAIL` crashed every time with a segmentation fault on this Mac, inside PyTorch's own DDP logging (`Logger.set_construction_data_and_log`, called from `DistributedDataParallel.__init__`). A tiny script with only `init_process_group`, one `all_reduce` and `DistributedDataParallel(nn.Linear(16, 1))` crashes the same way. We saw it with:

- PyTorch 2.16.0, Python 3.12
- PyTorch 2.15.0, Python 3.12
- PyTorch 2.11.0, Python 3.14

With `TORCH_DISTRIBUTED_DEBUG=INFO`, and without debug mode, DDP works. We have not checked whether this is already reported to PyTorch.

On Linux in Modal's sandbox (PyTorch 2.16.0, CPU, Gloo), DETAIL with DDP crashed the same way, with a segmentation fault in `DistributedDataParallel.__init__`. On 4 NVIDIA GPUs with NCCL, it did not crash.

## Limits of this comparison

- **We wrote the cases, and we also wrote whyhang.** Three of the four cases are the kind of bug that whyhang is built for. The four public reports are real, but we chose them, filled in details they do not give, and all four are the kind of bug whyhang is built for.
- **GPUs: one run, one kind of GPU, one node.** 4 NVIDIA L4 GPUs in Modal's sandbox, not a normal Linux machine, and no runs across several nodes. Report 4 needs 8 GPUs and was not run on GPUs.
- **The seconds of the four cases say little about real jobs**, because each trains for about a second. The scale test is closer, but it is still a small model, not a real job.
- **DETAIL's slowdown of normal training is not clear**: 34% in one run and 4% in the other (see the scale test).
- **Mac: one machine, two runs** of each test. **Modal: one run** of each test.

## Run it yourself

From the repository root, with whyhang installed (`pip install -e .`):

```bash
python benchmarks/run_comparison.py --timeout 60                  # cases and reports, about 10 minutes
python benchmarks/run_comparison.py --set reports --timeout 60    # only the public reports
python benchmarks/run_scale.py --timeout 900    # the scale test, about 7 minutes
```

On GPUs, add `--device cuda` (one GPU per rank). To run everything on Modal, see [`modal_app.py`](modal_app.py); on a Slurm cluster, see [`slurm/`](slurm/README.md).

`run_comparison.py` writes the table to `benchmarks/last_run.md` and all details to `benchmarks/last_run.json`. `run_scale.py` writes `benchmarks/scale_run.json`. Both write the log of every rank to `benchmarks/logs/`. The normal runs take longest, because they wait for the time limit.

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
