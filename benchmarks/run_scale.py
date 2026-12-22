"""Scale test: how long until each tool reports the uneven batches of cases/scale_transformer.py?

Run from the repository root, with whyhang installed:

    python benchmarks/run_scale.py

Runs, each with the same time limit (default 15 minutes):

  PyTorch DETAIL  4 ranks train with TORCH_DISTRIBUTED_DEBUG=DETAIL until the mismatch is reported
  PyTorch normal  the same without debug mode: shows when the freeze starts, and how much DETAIL
                  slows training down
  whyhang         whyhang count, fast path (indices only)
  whyhang --full  whyhang count --full, which loads every sample

With --device cuda the training runs on 4 NVIDIA GPUs with NCCL (whyhang still runs on CPU).
There, a frozen job may be stopped by PyTorch's NCCL watchdog after its timeout (often 10
minutes). To see whether and when that happens, keep watching the other ranks for longer than
that timeout after the first rank stops, for example:

    python benchmarks/run_scale.py --device cuda --timeout 1800 --frozen-check 900

Results go to benchmarks/scale_run.json, logs to benchmarks/logs/scale_transformer/.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_comparison import CASES, HERE, LOGS, clean, free_port, gpu_count, machine, timed_out

WORLD_SIZE = 4

CASE = "scale_transformer"
EXPECTED_RANK = 3
# After the first rank stops, wait this long by default to see whether the others are frozen.
FROZEN_CHECK_SECONDS = 30


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--timeout", type=float, default=900, help="seconds per run (default 900)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--frozen-check",
        type=float,
        default=FROZEN_CHECK_SECONDS,
        help="after the first rank stops, keep watching the others this many seconds "
        f"(default {FROZEN_CHECK_SECONDS})",
    )
    args = parser.parse_args()
    if args.device == "cuda" and gpu_count() < WORLD_SIZE:
        raise SystemExit(f"--device cuda needs {WORLD_SIZE} GPUs, PyTorch sees {gpu_count()}")

    results = {
        "machine": machine(),
        "device": args.device,
        "timeout_seconds": args.timeout,
        "frozen_check_seconds": args.frozen_check,
        "runs": [],
    }
    for name, debug in [("PyTorch DETAIL", True), ("PyTorch normal", False)]:
        print(f"{name} ...", flush=True)
        results["runs"].append(run_pytorch(name, debug, args))
        print(json.dumps(results["runs"][-1], indent=2), flush=True)
    for name, options in [("whyhang", []), ("whyhang --full", ["--full"])]:
        print(f"{name} ...", flush=True)
        results["runs"].append(run_whyhang(name, options, args.timeout))
        print(json.dumps(results["runs"][-1], indent=2), flush=True)
    (HERE / "scale_run.json").write_text(json.dumps(results, indent=2) + "\n")


def run_pytorch(name, debug, args):
    timeout = args.timeout
    folder = LOGS / CASE / ("detail" if debug else "normal")
    folder.mkdir(parents=True, exist_ok=True)
    port = free_port()
    loopback = {"darwin": "lo0", "linux": "lo"}[sys.platform]
    processes = []
    start = time.monotonic()
    for rank in range(WORLD_SIZE):
        env = {k: v for k, v in os.environ.items() if k != "TORCH_DISTRIBUTED_DEBUG"}
        env.update(
            RANK=str(rank),
            LOCAL_RANK=str(rank),
            WORLD_SIZE=str(WORLD_SIZE),
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            GLOO_SOCKET_IFNAME=loopback,
            OMP_NUM_THREADS="1",
            PYTHONWARNINGS="ignore",
            BENCHMARK_DEVICE=args.device,
        )
        if debug:
            env["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
        log = open(folder / f"rank{rank}.log", "w")
        processes.append(
            subprocess.Popen(
                [sys.executable, "-X", "faulthandler", f"{CASE}.py"],
                cwd=CASES,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )

    first_exit = None
    while any(p.poll() is None for p in processes):
        now = time.monotonic() - start
        if first_exit is None and any(p.poll() is not None for p in processes):
            first_exit = now
        if now >= timeout or (first_exit is not None and now >= first_exit + args.frozen_check):
            break
        time.sleep(0.1)
    elapsed = time.monotonic() - start
    if first_exit is None and all(p.poll() is not None for p in processes):
        first_exit = elapsed  # every rank stopped between two checks
    still_running = [rank for rank, p in enumerate(processes) if p.poll() is None]
    for p in processes:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()

    logs = [(folder / f"rank{rank}.log").read_text(errors="replace") for rank in range(WORLD_SIZE)]
    named = re.findall(r"but Rank (\d+) is running", "\n".join(logs))
    epoch_ends = [
        float(found.group(1))
        for log in logs
        for found in [re.search(r"end of epoch 1 at ([\d.]+) s", log)]
        if found
    ]
    steps = [re.findall(r"step (\d+) at ([\d.]+) s", log) for log in logs]
    return {
        "tool": name,
        "time_limit_reached": first_exit is None,
        "seconds_until_first_rank_stopped": round(first_exit, 1) if first_exit else None,
        "mismatch_reported": any("Detected mismatch between collectives" in log for log in logs),
        "watchdog_timeout_ranks": [i for i, log in enumerate(logs) if timed_out(log)],
        "ranks_named": sorted({int(n) for n in named}),
        "most_named_rank": max(set(named), key=named.count) if named else None,
        "still_running_after_check": still_running,
        "seconds_total": round(elapsed, 1),
        "epoch_end_seconds_by_rank": epoch_ends,
        "last_step_by_rank": [s[-1] if s else None for s in steps],
        "exit_codes": [p.returncode for p in processes],
        "message": next(
            (
                clean(line)
                for log in logs
                for line in log.splitlines()
                if "Detected mismatch" in line
            ),
            None,
        ),
    }


def run_whyhang(name, options, timeout):
    command = [
        str(Path(sys.executable).parent / "whyhang"),
        "count",
        f"{CASE}:build_dataloader",
        "--world-size",
        str(WORLD_SIZE),
        "--timeout",
        f"{timeout:g}",
        "--json",
        *options,
    ]
    start = time.monotonic()
    done = subprocess.run(command, cwd=CASES, capture_output=True, text=True)
    elapsed = time.monotonic() - start
    output = json.loads(done.stdout)
    return {
        "tool": name,
        "seconds": round(elapsed, 1),
        "exit_code": done.returncode,
        "result": output["result"],
        "stops_first": (output.get("problem") or {}).get("stops_first"),
        "rank_correct": (output.get("problem") or {}).get("stops_first") == [EXPECTED_RANK],
        "cause": (output.get("cause") or {}).get("kind"),
        "batches": [r["batches"] for r in output["epochs"][0]["ranks"]]
        if output["epochs"]
        else None,
        "methods": output["methods"],
    }


if __name__ == "__main__":
    main()
