"""Run the real command on small training files, with real processes and real PyTorch."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

COMMAND = Path(sys.executable).parent / "whyhang"

HEADER = """
import os, sys, time
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset, Sampler

RANK = int(os.environ.get("RANK", 0))

class Numbers(Dataset):
    def __init__(self, n):
        self.n = n
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return torch.tensor([i])

class FixedCount(Sampler):
    def __init__(self, n):
        self.n = n
    def __iter__(self):
        return iter(range(self.n))
    def __len__(self):
        return self.n

class Stream(IterableDataset):
    def __init__(self, n):
        self.n = n
    def __iter__(self):
        i = 0
        while self.n is None or i < self.n:
            yield torch.tensor([i])
            i += 1
"""


@pytest.fixture
def check(tmp_path):
    def run(code, *options, world_size=3, wait=True):
        (tmp_path / "train.py").write_text(HEADER + code)
        command = [COMMAND, "count", "train:build", "--world-size", str(world_size), *options]
        if not wait:
            return subprocess.Popen(command, cwd=tmp_path, stderr=subprocess.DEVNULL)
        return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=120)

    return run


def rank_line(result, rank):
    return next(line for line in result.stdout.splitlines() if line.startswith(f"  rank {rank} "))


def assert_all_gone(folder, expected):
    """Every process that wrote a pid file must be gone."""
    pids = [int(path.name.removeprefix("pid-")) for path in folder.glob("pid-*")]
    assert len(pids) == expected
    deadline = time.monotonic() + 10
    while pids and time.monotonic() < deadline:
        pids = [pid for pid in pids if is_running(pid)]
        time.sleep(0.05)
    assert pids == []


def is_running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# --- the nine tests from the spec ---


def test_distributed_sampler_pads_so_counts_match(check):
    result = check("""
def build():
    data = Numbers(10)
    return DataLoader(data, batch_size=2, sampler=DistributedSampler(data))
""")
    assert result.returncode == 0, result.stderr
    assert "OK: all 3 ranks got 2 batches (1 epoch checked)." in result.stdout
    assert "samples themselves were not loaded" in result.stdout


@pytest.mark.parametrize("options", [[], ["--full"]])
def test_custom_sampler_gives_one_rank_fewer(check, options):
    result = check(
        """
def build():
    return DataLoader(Numbers(100), batch_size=2, sampler=FixedCount(8 if RANK == 1 else 10))
""",
        *options,
    )
    assert result.returncode == 1, result.stderr
    assert rank_line(result, 0).split() == ["rank", "0", "5"]
    assert rank_line(result, 1).split() == ["rank", "1", "4", "<-", "stops", "first"]
    assert "Ranks 0 and 2 start batch 5, but rank 1 has no batch left." in result.stdout
    method = "loaded the real data" if options else "not loaded"
    assert method in result.stdout


def test_stream_ends_early_on_one_rank(check):
    result = check("""
def build():
    return DataLoader(Stream(4 if RANK == 2 else 6), batch_size=2)
""")
    assert result.returncode == 1, result.stderr
    assert "stops first" in rank_line(result, 2)
    assert result.stdout.count("stops first") == 1
    assert "loaded the real data" in result.stdout


@pytest.mark.parametrize("options", [[], ["--full"]])
def test_smaller_last_batch_is_only_a_note(check, options):
    result = check(
        """
def build():
    return DataLoader(Numbers(100), batch_size=4, sampler=FixedCount(9 if RANK == 0 else 12))
""",
        *options,
    )
    assert result.returncode == 0, result.stderr
    assert "OK: all 3 ranks got 3 batches" in result.stdout
    assert "Note: the last batch does not have the same size" in result.stdout
    assert rank_line(result, 0).split() == ["rank", "0", "1"]


def test_endless_stream_with_batch_limit_is_not_sure(check):
    result = check("def build():\n    return DataLoader(Stream(None))\n", "--max-batches", "5")
    assert result.returncode == 3, result.stderr
    assert "NOT SURE: the batch limit was reached" in result.stdout


def test_batch_limit_still_finds_a_certain_difference(check):
    result = check(
        "def build():\n    return DataLoader(Stream(3 if RANK == 1 else None))\n",
        "--max-batches",
        "5",
    )
    assert result.returncode == 1, result.stderr
    assert "stops first" in rank_line(result, 1)
    assert "5+" in rank_line(result, 0)


def test_crash_on_one_rank_shows_its_traceback(check):
    result = check("""
def build():
    if RANK == 2:
        raise RuntimeError("broken on purpose")
    time.sleep(1000)
""")
    assert result.returncode == 2
    assert "ERROR: rank 2 failed inside build()" in result.stderr
    assert "RuntimeError: broken on purpose" in result.stderr
    assert "train.py" in result.stderr
    assert result.stdout == ""


def test_function_that_never_returns_leaves_nothing_running(check, tmp_path):
    result = check(
        """
def build():
    open(f"pid-{os.getpid()}", "w").close()
    time.sleep(1000)
""",
        "--timeout",
        "8",
    )
    assert result.returncode == 3, result.stderr
    assert "still inside build()" in result.stdout
    assert_all_gone(tmp_path, expected=3)


def test_wrong_function_name(check):
    result = check("def build_dataloader():\n    pass\n")
    assert result.returncode == 2
    assert 'no function named "build"' in result.stderr
    assert "Functions found there: build_dataloader" in result.stderr
    assert "Traceback" not in result.stderr


# --- init_process_group() and the missing __main__ guard ---


def test_init_process_group_during_import(check):
    result = check("dist.init_process_group('gloo')\ndef build():\n    pass\n")
    assert result.returncode == 2
    assert "called init_process_group() while importing train" in result.stderr
    assert "if not dist.is_initialized():" in result.stderr


def test_init_process_group_inside_the_function(check):
    result = check("def build():\n    dist.init_process_group('nccl')\n")
    assert result.returncode == 2
    assert "called init_process_group() inside build()" in result.stderr
    assert "if not dist.is_initialized():" in result.stderr


def test_guarded_init_process_group_works(check):
    result = check("""
if not dist.is_initialized():
    dist.init_process_group("nccl")
def build():
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    return DataLoader(Stream(2))
""")
    assert result.returncode == 0, result.stderr


def test_import_that_crashes_suggests_the_guard(check):
    result = check("def build():\n    pass\nraise RuntimeError('training failed')\n")
    assert result.returncode == 2
    assert "failed while importing train" in result.stderr
    assert 'if __name__ == "__main__":' in result.stderr
    assert "RuntimeError: training failed" in result.stderr


def test_import_that_never_ends_suggests_the_guard(check, tmp_path):
    result = check('open(f"pid-{os.getpid()}", "w").close()\ntime.sleep(1000)\n', "--timeout", "8")
    assert result.returncode == 3, result.stderr
    assert "still importing train" in result.stdout
    assert 'if __name__ == "__main__":' in result.stdout
    assert_all_gone(tmp_path, expected=3)


# --- other ways it can go wrong ---

STUCK_WORKERS = """
class Stuck(Numbers):
    def __getitem__(self, i):
        open(f"pid-{os.getpid()}", "w").close()
        time.sleep(1000)

def build():
    open(f"pid-{os.getpid()}", "w").close()
    return DataLoader(Stuck(100), num_workers=2)
"""


def test_time_limit_also_stops_dataloader_workers(check, tmp_path):
    result = check(STUCK_WORKERS, "--full", "--timeout", "15", world_size=2)
    assert result.returncode == 3, result.stderr
    assert "still counting" in result.stdout
    assert_all_gone(tmp_path, expected=2 + 4)


@pytest.mark.parametrize("sent", [signal.SIGKILL, signal.SIGTERM, signal.SIGINT])
def test_stopping_whyhang_itself_leaves_nothing_running(tmp_path, sent):
    (tmp_path / "train.py").write_text(HEADER + STUCK_WORKERS)
    command = [COMMAND, "count", "train:build", "--world-size", "2", "--full"]
    process = subprocess.Popen(command, cwd=tmp_path, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 60
    while len(list(tmp_path.glob("pid-*"))) < 6 and time.monotonic() < deadline:
        time.sleep(0.1)
    process.send_signal(sent)
    process.wait(20)
    assert_all_gone(tmp_path, expected=6)


def test_time_limit_still_finds_a_certain_difference(check):
    result = check(
        """
class Stalls(Stream):
    def __iter__(self):
        yield from (torch.tensor([i]) for i in range(4))
        time.sleep(1000)

def build():
    return DataLoader(Stream(3) if RANK == 0 else Stalls(None))
""",
        "--timeout",
        "8",
    )
    assert result.returncode == 1, result.stderr
    assert "stops first" in rank_line(result, 0)
    assert "4+" in rank_line(result, 1)


def test_process_that_dies_without_a_python_error(check):
    result = check("def build():\n    os._exit(7) if RANK == 1 else time.sleep(1000)\n")
    assert result.returncode == 2
    assert "ERROR: rank 1 failed inside build()" in result.stderr
    assert "exit code 7" in result.stderr


def test_missing_module(tmp_path):
    command = [COMMAND, "count", "nothere:build", "--world-size", "2"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 2
    assert 'cannot find a Python module named "nothere"' in result.stderr


def test_function_that_returns_nothing(check):
    result = check("def build():\n    pass\n")
    assert result.returncode == 2
    assert "returned NoneType" in result.stderr


def test_set_epoch_reaches_a_sampler_inside_a_batch_sampler(check):
    result = check(
        """
from torch.utils.data import BatchSampler

class Grows(FixedCount):
    def set_epoch(self, epoch):
        self.n = 2 + epoch * (RANK + 1)

def build():
    return DataLoader(Numbers(100), batch_sampler=BatchSampler(Grows(2), 1, False))
""",
        "--epochs",
        "3",
    )
    assert result.returncode == 1, result.stderr
    assert "(epoch 1)" in result.stdout
    assert "also different in epoch 2" in result.stdout


def test_user_prints_do_not_mix_with_the_report(check):
    result = check("print('hello')\ndef build():\n    return DataLoader(Stream(2))\n")
    assert result.returncode == 0
    assert result.stdout.startswith("OK:")
    assert "hello" in result.stderr


def test_real_workers_count_correctly(check):
    result = check(
        """
def build():
    data = Numbers(20)
    return DataLoader(data, 2, sampler=DistributedSampler(data), num_workers=2,
                      persistent_workers=True)
""",
        "--full",
        "--epochs",
        "2",
        world_size=2,
    )
    assert result.returncode == 0, result.stderr
    assert "all 2 ranks got 5 batches (2 epochs checked)" in result.stdout


def test_ranks_only_talk_inside_this_computer(check, tmp_path):
    """Gloo must use the loopback interface, so no popup asks about the local network."""
    expected = {"darwin": "lo0", "linux": "lo"}[sys.platform]
    result = check(
        """
def build():
    with open(f"setting-{RANK}", "w") as file:
        file.write(os.environ.get("GLOO_SOCKET_IFNAME", "not set"))
    open(f"pid-{os.getpid()}", "w").close()
    time.sleep(1000)
""",
        "--timeout",
        "15",
        world_size=3,
        wait=False,
    )
    deadline = time.monotonic() + 60
    while len(list(tmp_path.glob("pid-*"))) < 3 and time.monotonic() < deadline:
        time.sleep(0.1)
    pids = ",".join(path.name.removeprefix("pid-") for path in tmp_path.glob("pid-*"))
    try:
        sockets = subprocess.run(
            ["lsof", "-nP", "-a", "-iTCP", "-p", pids, "-F", "n"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except FileNotFoundError:
        sockets = None
    finally:
        result.kill()
        result.wait()

    for rank in range(3):
        assert (tmp_path / f"setting-{rank}").read_text() == expected
    if sockets is None:
        pytest.skip("lsof is not installed, so the addresses could not be checked")
    addresses = [line[1:] for line in sockets.splitlines() if line.startswith("n")]
    assert addresses, "Gloo opened no TCP connections, which is unexpected"
    for address in addresses:
        for side in address.split("->"):
            assert side.startswith("127.0.0.1:"), address
