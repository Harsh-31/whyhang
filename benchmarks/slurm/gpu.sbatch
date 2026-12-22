#!/bin/bash
# Run the benchmarks on one node with 4 NVIDIA GPUs (NCCL). See benchmarks/slurm/README.md.
#
# Submit from the repository root:
#   sbatch benchmarks/slurm/gpu.sbatch smoke   # one case, about 5 minutes: check that it works
#   sbatch benchmarks/slurm/gpu.sbatch full    # everything, can take up to about 4 hours
#
# Before the first run, change --account and check --partition and --gres in CARC's docs.
#SBATCH --job-name=whyhang-gpu
#SBATCH --account=CHANGE_ME
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=benchmarks/slurm-%x-%j.out

set -euo pipefail
stage="${1:-smoke}"
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
results="benchmarks/results-carc-gpu-${SLURM_JOB_ID}"
mkdir -p "$results"

echo "== Machine"
hostname
nvidia-smi
python -m torch.utils.collect_env | tee "$results/collect_env.txt"
python -c "import torch; assert torch.cuda.device_count() >= 4, torch.cuda.device_count()"

case "$stage" in
  smoke)
    # One case: shows that NCCL training, debug mode and whyhang all run on this node.
    python benchmarks/run_comparison.py --device cuda --cases case_a_custom_sampler --timeout 120
    cp benchmarks/last_run.md benchmarks/last_run.json "$results/"
    ;;
  full)
    # A time limit of 900 s is longer than the usual NCCL watchdog timeout (often 10 minutes),
    # so the results show whether the watchdog stops a frozen job, and when.
    # report_4 needs 8 GPUs and is skipped on a 4-GPU node.
    python benchmarks/run_comparison.py --device cuda --timeout 900
    cp benchmarks/last_run.md benchmarks/last_run.json "$results/"
    python benchmarks/run_scale.py --device cuda --timeout 1800 --frozen-check 900
    cp benchmarks/scale_run.json "$results/"
    ;;
  *)
    echo "unknown stage '$stage': use smoke or full" >&2
    exit 2
    ;;
esac

cp -r benchmarks/logs "$results/logs"
cp "benchmarks/slurm-${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out" "$results/" 2>/dev/null || true
echo "== Done. Results in $results"
