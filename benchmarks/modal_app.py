"""Run the benchmarks on Modal (modal.com): on 4 NVIDIA GPUs, or on Linux CPUs only.

Run from the repository root, logged in to Modal (`modal setup`):

    modal run benchmarks/modal_app.py --stage cpu      # Linux, no GPU: tests, examples, benchmarks
    modal run benchmarks/modal_app.py --stage smoke    # 4 GPUs, one case, a few minutes
    modal run --detach benchmarks/modal_app.py --stage full   # 4 GPUs, everything, ~3 hours

Add --gpu to choose the GPUs, for example --gpu A100:4 (default L4:4). Training uses one GPU per
rank, so the count must be 4. whyhang itself always runs on CPU.

Your local files are copied into the container, without .git, .venv, drafts/ and Build_Spec.md.
The results come back to benchmarks/results-modal-<stage>-<time>/. They are also saved in the
Modal Volume "whyhang-results", in case your computer disconnects during a long run (--detach
keeps the run going without it). Then download them with:

    modal volume ls whyhang-results
    modal volume get whyhang-results <name>.tar.gz .
"""

import io
import subprocess
import tarfile
import time
from pathlib import Path

import modal

LOCAL_REPO = Path(__file__).resolve().parent.parent
REMOTE_REPO = "/root/whyhang"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch", "pytest", "ruff")
    .add_local_dir(
        LOCAL_REPO,
        REMOTE_REPO,
        copy=True,
        ignore=[
            ".git",
            ".venv",
            "**/__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            "drafts",
            "Build_Spec.md",
            "benchmarks/logs",
            "benchmarks/results-*",
            "benchmarks/slurm-*.out",
        ],
    )
    .run_commands(f"pip install -e '{REMOTE_REPO}[dev]'")
)
app = modal.App("whyhang-benchmarks", image=image)
volume = modal.Volume.from_name("whyhang-results", create_if_missing=True)

# The results that ship with the repository (measured on a Mac) are deleted in the container first,
# so that everything that comes back was measured there.
OLD_RESULTS = ["benchmarks/last_run.md", "benchmarks/last_run.json", "benchmarks/scale_run.json"]

STAGES = {
    "cpu": [
        "python -m torch.utils.collect_env > benchmarks/collect_env.txt",
        "pytest -v",
        "cd examples && whyhang count uneven_sampler:build_dataloader --world-size 4",
        "cd examples && whyhang count fixed_sampler:build_dataloader --world-size 4",
        "python benchmarks/run_comparison.py --timeout 60",
        "python benchmarks/run_scale.py --timeout 900",
    ],
    "smoke": [
        "nvidia-smi",
        "python -m torch.utils.collect_env > benchmarks/collect_env.txt",
        "python benchmarks/run_comparison.py --device cuda --cases case_a_custom_sampler "
        "--timeout 120",
    ],
    "full": [
        "nvidia-smi",
        "python -m torch.utils.collect_env > benchmarks/collect_env.txt",
        # 900 s is longer than the usual NCCL watchdog timeout (often 10 minutes), so the results
        # show whether the watchdog stops a frozen job, and when. report_4 needs 8 GPUs: skipped.
        "python benchmarks/run_comparison.py --device cuda --timeout 900",
        "python benchmarks/run_scale.py --device cuda --timeout 1800 --frozen-check 900",
    ],
}


def run_stage(stage, name):
    """Run one stage in the container. Saves the results as <name>.tar.gz in the volume and
    returns them."""
    repo = Path(REMOTE_REPO)
    for old in OLD_RESULTS:
        (repo / old).unlink(missing_ok=True)
    log = repo / "benchmarks" / "run.log"
    with open(log, "w") as out:
        for command in STAGES[stage]:
            header = f"\n== {command}\n"
            print(header, flush=True)
            out.write(header)
            out.flush()
            # Keep going after a failing step, so that later steps still produce results.
            done = subprocess.run(
                ["bash", "-c", command],
                cwd=repo,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            print(done.stdout, flush=True)
            out.write(done.stdout)
            out.write(f"(exit code {done.returncode})\n")
            out.flush()

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        extra = ["benchmarks/logs", "benchmarks/run.log", "benchmarks/collect_env.txt"]
        for path in [*OLD_RESULTS, *extra]:
            if (repo / path).exists():
                tar.add(repo / path, arcname=Path(path).name)
    # A failure to save in the volume must not lose the results: they are still returned.
    try:
        Path(f"/results/{name}.tar.gz").write_bytes(buffer.getvalue())
        volume.commit()
        print(f"Saved in the Modal Volume whyhang-results as {name}.tar.gz", flush=True)
    except Exception as error:
        print(f"Could not save in the Modal Volume: {error!r}", flush=True)
    return buffer.getvalue()


@app.function(cpu=8, memory=16384, timeout=2 * 60 * 60, volumes={"/results": volume})
def run_cpu(stage: str, name: str) -> bytes:
    return run_stage(stage, name)


@app.function(gpu="L4:4", cpu=8, memory=32768, timeout=4 * 60 * 60, volumes={"/results": volume})
def run_gpu(stage: str, name: str) -> bytes:
    return run_stage(stage, name)


@app.local_entrypoint()
def main(stage: str = "smoke", gpu: str = "L4:4"):
    if stage not in STAGES:
        raise SystemExit(f"--stage must be one of {', '.join(STAGES)}")
    if stage != "cpu" and not gpu.endswith(":4"):
        raise SystemExit("--gpu must ask for 4 GPUs, for example L4:4 or A100:4")
    label = stage if stage == "cpu" else f"{stage}-{gpu.replace(':', 'x')}"
    name = f"results-modal-{label}-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"Results will be saved as {name}.tar.gz in the Modal Volume whyhang-results")
    if stage == "cpu":
        archive = run_cpu.remote(stage, name)
    else:
        archive = run_gpu.with_options(gpu=gpu).remote(stage, name)

    folder = LOCAL_REPO / "benchmarks" / name
    folder.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(folder, filter="data")
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=LOCAL_REPO
    ).stdout.strip()
    (folder / "source.txt").write_text(
        f"whyhang commit {commit or 'unknown'}, plus any uncommitted local changes\n"
        f"stage {stage}, gpu {gpu if stage != 'cpu' else 'none'}\n"
    )
    print(f"\nResults in {folder.relative_to(LOCAL_REPO)}")
    table = folder / "last_run.md"
    if table.exists():
        print(table.read_text())
