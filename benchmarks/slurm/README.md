# Running the benchmarks on a Slurm cluster (USC CARC)

Two batch scripts:

| Script | What it runs | GPUs |
|---|---|---|
| [cpu.sbatch](cpu.sbatch) | Tests, the examples, and both benchmarks on Linux, CPU only | none |
| [gpu.sbatch](gpu.sbatch) | Both benchmarks with training on 4 NVIDIA GPUs (NCCL) | 4 on one node |

whyhang itself always runs on CPU. On the GPU node, only the PyTorch training runs on GPUs.

## 1. Set up once, on a login node

Compute nodes may have no internet, so install on the login node:

```bash
git clone https://github.com/Harsh-31/whyhang.git
cd whyhang
python3 -m venv .venv          # Python 3.10 or newer; load a Python module first if needed
source .venv/bin/activate
pip install --upgrade pip
pip install torch              # the Linux wheel includes CUDA and NCCL
pip install -e ".[dev]"
```

## 2. Edit the scripts

In both scripts:

- `--account=CHANGE_ME`: your CARC project account.
- `--partition`: `main` for CPU and `gpu` for GPUs are guesses. Check CARC's docs.
- `--gres=gpu:4` in gpu.sbatch: some clusters want the GPU type too, for example `gpu:a100:4`.

## 3. Run, cheapest first

```bash
sbatch benchmarks/slurm/cpu.sbatch          # Linux, no GPU hours
sbatch benchmarks/slurm/gpu.sbatch smoke    # one case on GPUs, about 5 minutes
sbatch benchmarks/slurm/gpu.sbatch full     # everything on GPUs, up to about 4 hours
squeue -u $USER                             # see your jobs
```

Run `full` only after `smoke` worked. Look at `benchmarks/last_run.md` after the smoke run.

## What you get

Each job writes a folder `benchmarks/results-carc-<cpu|gpu>-<job id>/` with the result tables,
the JSON files, every rank's log, the Slurm output, and `collect_env.txt` (GPU model, PyTorch,
CUDA and NCCL versions). Copy that folder back to report the results.

The `full` GPU run uses a time limit of 900 seconds per run. That is longer than PyTorch's usual
NCCL watchdog timeout (often 10 minutes), so the results show whether a frozen job is stopped by
the watchdog, after how long, and what error the user sees. Look for "NCCL watchdog timeout" in
the Outcome column.

## Limits

- One node only. Several nodes are not supported by these scripts yet.
- `report_4` needs 8 ranks, so it is skipped on a node with 4 GPUs.
