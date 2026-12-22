#!/bin/bash
# Run the tests and the benchmarks on Linux, CPU only (Gloo). Uses no GPU hours.
# See benchmarks/slurm/README.md.
#
# Submit from the repository root:
#   sbatch benchmarks/slurm/cpu.sbatch
#
# Before the first run, change --account and check --partition in CARC's docs.
#SBATCH --job-name=whyhang-cpu
#SBATCH --account=CHANGE_ME
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=benchmarks/slurm-%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
results="benchmarks/results-carc-cpu-${SLURM_JOB_ID}"
mkdir -p "$results"

echo "== Machine"
hostname
python -m torch.utils.collect_env | tee "$results/collect_env.txt"

echo "== Tests"
pytest -v 2>&1 | tee "$results/pytest.txt" || echo "== Some tests failed: see pytest.txt"

echo "== whyhang on the examples"
(cd examples && whyhang count uneven_sampler:build_dataloader --world-size 4 || true) \
  | tee "$results/example_uneven.txt"
(cd examples && whyhang count fixed_sampler:build_dataloader --world-size 4) \
  | tee "$results/example_fixed.txt"

echo "== Benchmarks (about 30 minutes)"
python benchmarks/run_comparison.py --timeout 60
cp benchmarks/last_run.md benchmarks/last_run.json "$results/"
python benchmarks/run_scale.py --timeout 900
cp benchmarks/scale_run.json "$results/"

cp -r benchmarks/logs "$results/logs"
cp "benchmarks/slurm-${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out" "$results/" 2>/dev/null || true
echo "== Done. Results in $results"
