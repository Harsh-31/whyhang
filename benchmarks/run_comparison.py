"""Compare whyhang with PyTorch's own debug mode (TORCH_DISTRIBUTED_DEBUG=DETAIL).

Run from the repository root, with whyhang installed:

    python benchmarks/run_comparison.py

For every case in benchmarks/cases/ this runs the training script on 4 CPU ranks with Gloo
(or, with --device cuda, on one NVIDIA GPU per rank with NCCL) in three ways, and then whyhang
on the same data. whyhang itself always runs on CPU:

  normal      DDP training, no debug mode: what a user normally sees
  detail-ddp  DDP training with TORCH_DISTRIBUTED_DEBUG=DETAIL
  detail-ar   the same training with plain all_reduce calls instead of DDP, with DETAIL
              (on macOS, PyTorch crashes when DDP is created with DETAIL)

The ranks are started like torchrun does on one machine (RANK, WORLD_SIZE, MASTER_ADDR, ...),
but directly, so that nothing looks up this computer's name on the network. Every run has the
same time limit. Logs go to benchmarks/logs/ and results to benchmarks/last_run.json and
benchmarks/last_run.md.
"""

import argparse
import collections
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases"
LOGS = HERE / "logs"
DEFAULT_WORLD_SIZE = 4

# What is really wrong in each case: which ranks are different, and what whyhang should say.
TRUTH = {
    "case_a_custom_sampler": {"ranks": [3], "cause": "custom_sampler"},
    "case_b_stream_ends_early": {"ranks": [2], "cause": "iterable_dataset"},
    "case_c_different_data_size": {"ranks": [1], "cause": "different_data"},
    "case_d_different_operations": {"ranks": [0], "cause": None},
    # Reproductions of public bug reports: see the docstring of each file for the link.
    "report_1_parquet_files_per_worker": {"ranks": [2, 3], "cause": "iterable_dataset"},
    "report_2_tar_files_by_rank": {"ranks": [1], "cause": "iterable_dataset", "world": 2},
    "report_3_split_dataset_by_node": {"ranks": [1], "cause": "iterable_dataset", "world": 2},
    "report_4_skipped_faulty_samples": {"ranks": [0, 2], "cause": "iterable_dataset", "world": 8},
}
SETS = {
    "cases": [name for name in TRUTH if name.startswith("case_")],
    "reports": [name for name in TRUTH if name.startswith("report_")],
}

# What PyTorch prints when a rank waited for a collective longer than the NCCL timeout: the text
# of older versions, and that of PyTorch 2.16 ("WorkNCCL.cpp:379 ... Operation timed out after
# 600000 ms").
WATCHDOG_PATTERN = re.compile(
    r"Watchdog caught collective operation timeout|WorkNCCL.*Operation timed out after \d+ ms"
)


def timed_out(log):
    return bool(WATCHDOG_PATTERN.search(log))


VARIANTS = {
    "normal": {"BENCHMARK_DDP": "1"},
    "detail-ddp": {"BENCHMARK_DDP": "1", "TORCH_DISTRIBUTED_DEBUG": "DETAIL"},
    "detail-ar": {"BENCHMARK_DDP": "0", "TORCH_DISTRIBUTED_DEBUG": "DETAIL"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--timeout", type=float, default=60, help="seconds per run (default 60)")
    parser.add_argument("--set", choices=["cases", "reports", "all"], default="all")
    parser.add_argument("--cases", nargs="*", help="run only these cases")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="train on CPU with Gloo (default) or on NVIDIA GPUs with NCCL, one GPU per rank. "
        "whyhang itself always runs on CPU.",
    )
    args = parser.parse_args()
    cases = args.cases or (list(TRUTH) if args.set == "all" else SETS[args.set])
    gpus = gpu_count() if args.device == "cuda" else None
    if args.device == "cuda" and not gpus:
        raise SystemExit("--device cuda: PyTorch sees no GPU on this machine")

    results = {
        "machine": machine(),
        "device": args.device,
        "timeout_seconds": args.timeout,
        "runs": [],
        "skipped": [],
    }
    for case in cases:
        if gpus is not None and world_size(case) > gpus:
            note = f"{case}: skipped, needs {world_size(case)} GPUs, this machine has {gpus}"
            print(note, flush=True)
            results["skipped"].append(note)
            continue
        for variant, extra_env in VARIANTS.items():
            print(f"{case}: PyTorch {variant} ...", flush=True)
            env = {**extra_env, "BENCHMARK_DEVICE": args.device}
            results["runs"].append(run_pytorch(case, variant, env, args.timeout))
        print(f"{case}: whyhang ...", flush=True)
        results["runs"].append(run_whyhang(case, args.timeout))

    (HERE / "last_run.json").write_text(json.dumps(results, indent=2) + "\n")
    table = markdown(results)
    (HERE / "last_run.md").write_text(table)
    print()
    print(table)


def world_size(case):
    return TRUTH[case].get("world", DEFAULT_WORLD_SIZE)


def run_pytorch(case, variant, extra_env, timeout):
    world = world_size(case)
    folder = LOGS / case / variant
    folder.mkdir(parents=True, exist_ok=True)
    port = free_port()
    loopback = {"darwin": "lo0", "linux": "lo"}[sys.platform]
    processes = []
    start = time.monotonic()
    for rank in range(world):
        # Start from a clean environment: a debug setting left in the shell must not leak in.
        env = {k: v for k, v in os.environ.items() if k != "TORCH_DISTRIBUTED_DEBUG"}
        env.update(
            RANK=str(rank),
            LOCAL_RANK=str(rank),
            WORLD_SIZE=str(world),
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            GLOO_SOCKET_IFNAME=loopback,
            OMP_NUM_THREADS="1",
            PYTHONWARNINGS="ignore",
            **extra_env,
        )
        log = open(folder / f"rank{rank}.log", "w")
        command = [sys.executable, "-X", "faulthandler", f"{case}.py"]
        processes.append(
            subprocess.Popen(
                command,
                cwd=CASES,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )

    first_failure = None
    while time.monotonic() - start < timeout and any(p.poll() is None for p in processes):
        if first_failure is None and any(p.poll() not in (None, 0) for p in processes):
            first_failure = time.monotonic() - start
        time.sleep(0.05)
    elapsed = time.monotonic() - start
    still_running = [rank for rank, p in enumerate(processes) if p.poll() is None]
    for p in processes:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    if first_failure is None and any(p.returncode not in (0, None) for p in processes):
        first_failure = elapsed

    logs = [(folder / f"rank{rank}.log").read_text(errors="replace") for rank in range(world)]
    exit_codes = [
        None if rank in still_running else p.returncode for rank, p in enumerate(processes)
    ]
    return grade_pytorch(case, variant, logs, exit_codes, still_running, elapsed, first_failure)


def grade_pytorch(case, variant, logs, exit_codes, still_running, elapsed, first_failure):
    truth = TRUTH[case]
    mismatch = [i for i, log in enumerate(logs) if "Detected mismatch between collectives" in log]
    # Each rank's message names one other rank it disagrees with. Count the votes. A rank only
    # counts as named when it has more votes than any other rank: a tie names nobody.
    votes = collections.Counter(
        int(number) for log in logs for number in re.findall(r"but Rank (\d+) is running", log)
    )
    ranked = votes.most_common(2)
    clear = ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1])
    named_rank = ranked[0][0] if clear else None
    watchdog = [i for i, log in enumerate(logs) if timed_out(log)]
    if mismatch:
        outcome = f"mismatch reported by {len(mismatch)} of {len(logs)} ranks"
    elif watchdog:
        # NCCL only: PyTorch's watchdog stopped ranks that waited longer than its timeout.
        seconds = first_failure or elapsed
        outcome = f"NCCL timeout on ranks {watchdog}, after {seconds:.0f} s"
        if still_running:
            outcome += f"; ranks {still_running} still running at the time limit"
        elif all(code == 0 for code in exit_codes):
            outcome += "; then every rank exited with code 0 (success)"
    elif any(code == -signal.SIGSEGV for code in exit_codes):
        outcome = "PyTorch crashed (segmentation fault)"
    elif still_running:
        crashed = [i for i, code in enumerate(exit_codes) if code not in (None, 0)]
        outcome = f"frozen: ranks {still_running} still running at the time limit"
        if crashed:
            outcome += f"; ranks {crashed} had exited with an error"
    elif all(code == 0 for code in exit_codes):
        outcome = "finished without any error"
    else:
        outcome = f"exited with errors {exit_codes}: {last_error(logs)}"
    return {
        "case": case,
        "tool": f"PyTorch {variant}",
        "found": bool(mismatch),
        "seconds": round(first_failure if mismatch and first_failure else elapsed, 1),
        "rank_named": named_rank,
        "rank_correct": (named_rank in truth["ranks"]) if mismatch else None,
        "rank_votes": {str(rank): count for rank, count in sorted(votes.items())},
        "outcome": outcome,
        "exit_codes": exit_codes,
        "message": first_line_with(logs, "Detected mismatch") or last_error(logs),
    }


def run_whyhang(case, timeout):
    command = [
        str(Path(sys.executable).parent / "whyhang"),
        "count",
        f"{case}:build_dataloader",
        "--world-size",
        str(world_size(case)),
        "--timeout",
        f"{timeout:g}",
        "--json",
    ]
    start = time.monotonic()
    done = subprocess.run(command, cwd=CASES, capture_output=True, text=True, timeout=timeout + 30)
    elapsed = time.monotonic() - start
    folder = LOGS / case / "whyhang"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stdout.json").write_text(done.stdout)
    (folder / "stderr.log").write_text(done.stderr)

    truth = TRUTH[case]
    output = json.loads(done.stdout)
    stops_first = (output.get("problem") or {}).get("stops_first")
    cause = (output.get("cause") or {}).get("kind")
    found = done.returncode == 1
    return {
        "case": case,
        "tool": "whyhang",
        "found": found,
        "seconds": round(elapsed, 1),
        "rank_named": stops_first,
        "rank_correct": stops_first == truth["ranks"] if found else None,
        "cause": cause,
        "cause_correct": cause == truth["cause"] if found else None,
        "outcome": f"exit code {done.returncode} ({output['result']})",
        "exit_codes": [done.returncode],
        "message": output["report"].splitlines()[0],
    }


def markdown(results):
    machine_info = results["machine"]
    trained_on = "CPU, Gloo"
    if results.get("device") == "cuda":
        trained_on = f"{machine_info['gpu']}, NCCL {machine_info['nccl']}"
    lines = [
        f"Time limit per run: {results['timeout_seconds']:g} s. Training on {trained_on}. "
        f"PyTorch {machine_info['torch']}, Python {machine_info['python']}, "
        f"{machine_info['os']}, {machine_info['cpu']}.",
        "",
        *(f"- {note}" for note in results.get("skipped", [])),
        *([""] if results.get("skipped") else []),
        "| Case | Ranks | Tool | Found? | Seconds | Rank named | Cause (whyhang) | Outcome |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in results["runs"]:
        rank = run["rank_named"]
        if run["rank_correct"] is None:
            rank_text = "-"
        elif rank is None:
            rank_text = "unclear (tie)"
        else:
            rank_text = f"{rank} ({'correct' if run['rank_correct'] else 'wrong'})"
        if run.get("rank_votes"):
            votes = ", ".join(f"rank {r}: {n}" for r, n in run["rank_votes"].items())
            rank_text += f"; votes {votes}"
        found = "yes" if run["found"] else "no"
        lines.append(
            f"| {run['case']} | {world_size(run['case'])} | {run['tool']} | {found} "
            f"| {run['seconds']} | {rank_text} | {run.get('cause') or '-'} | {run['outcome']} |"
        )
    return "\n".join(lines) + "\n"


def machine():
    import torch

    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = run_text(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu
        os_name = f"macOS {platform.mac_ver()[0]} ({platform.machine()})"
    else:
        os_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {
        "os": os_name,
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count(),
        "nccl": nccl_version(torch),
        "whyhang_commit": run_text(["git", "rev-parse", "--short", "HEAD"], cwd=HERE),
    }


def nccl_version(torch):
    if not torch.cuda.is_available():
        return None
    try:
        version = torch.cuda.nccl.version()
    except (AttributeError, RuntimeError):
        return None
    return ".".join(map(str, version)) if isinstance(version, tuple) else str(version)


def gpu_count():
    import torch

    return torch.cuda.device_count()


def run_text(command, cwd=None):
    try:
        return subprocess.run(command, capture_output=True, text=True, cwd=cwd).stdout.strip()
    except OSError:
        return None


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def first_line_with(logs, text):
    for log in logs:
        for line in log.splitlines():
            if text in line:
                return clean(line)
    return None


def last_error(logs):
    for log in logs:
        errors = [line for line in log.splitlines() if re.search(r"(Error|error|Fatal)", line)]
        if errors:
            return clean(errors[-1])
    return None


def clean(line):
    """Shorten a log line, and keep paths on this computer out of the results."""
    line = line.replace(str(Path.home()), "~")
    return line[:300]


if __name__ == "__main__":
    main()
