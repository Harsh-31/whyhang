"""Run the real command on small training files, with real processes and real PyTorch."""

import json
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
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=120)
        # The report wraps long sentences, so tests look for words, not line breaks.
        result.flat = " ".join(result.stdout.split())
        return result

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
    # Columns: rank, batches, samples.
    assert rank_line(result, 0).split() == ["rank", "0", "5", "10"]
    assert rank_line(result, 1).split() == ["rank", "1", "4", "8", "<-", "stops", "first"]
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


# --- milestone 3: causes, explanations and --json ---


def line_of(code, text):
    """Line number of `text` in the train.py that `check` writes."""
    lines = (HEADER + code).splitlines()
    return next(number for number, line in enumerate(lines, start=1) if text in line)


UNEVEN_SAMPLER = """
class Uneven(Sampler):
    def __init__(self, size):
        self.indices = range(RANK, size, int(os.environ["WORLD_SIZE"]))
    def __iter__(self):
        return iter(self.indices)
    def __len__(self):
        return len(self.indices)

def build():
    return DataLoader(Numbers(23), BATCH_SIZE, sampler=Uneven(23), drop_last=DROP_LAST)
"""


# 23 samples on 3 ranks: 8, 8 and 7.
#   batches of 4 with drop_last=True: 2, 2 and 1
#   batches of 1 without drop_last:   8, 8 and 7
@pytest.mark.parametrize(("drop_last", "batch_size"), [(True, 4), (False, 1)])
def test_custom_sampler_is_named_with_samples_per_rank(check, drop_last, batch_size):
    code = f"DROP_LAST = {drop_last}\nBATCH_SIZE = {batch_size}\n" + UNEVEN_SAMPLER
    result = check(code)
    assert result.returncode == 1, result.stderr
    line = line_of(code, "class Uneven(")
    assert f'Custom sampler "Uneven" (train.py:{line}) gave rank 2 fewer samples' in result.flat
    assert "samples" in result.stdout.splitlines()[2]
    assert rank_line(result, 2).split()[3] == "7"
    assert rank_line(result, 0).split()[3] == "8"
    assert ("drop_last=True on the DataLoader does not fix this" in result.flat) == drop_last
    assert "How to fix it:" in result.flat


def test_custom_batch_sampler_is_named(check):
    code = """
class Batches(Sampler):
    def __iter__(self):
        return iter([[0, 1], [2, 3], [4, 5]][: 2 if RANK == 0 else 3])
    def __len__(self):
        return 3

def build():
    return DataLoader(Numbers(6), batch_sampler=Batches())
"""
    result = check(code)
    assert result.returncode == 1, result.stderr
    line = line_of(code, "class Batches(")
    assert f'Custom batch sampler "Batches" (train.py:{line}) gave rank 0' in result.flat
    # It says 3 batches on every rank, but rank 0 gives 2.
    assert "rank 0 says 3, but gave 2" in result.flat


def test_stream_is_named_with_file_and_line(check):
    result = check(
        "def build():\n    return DataLoader(Stream(4 if RANK == 2 else 6), batch_size=2)\n"
    )
    assert result.returncode == 1, result.stderr
    line = line_of("", "class Stream(")
    assert f'Dataset "Stream" (train.py:{line}) is an IterableDataset' in result.flat
    assert "The stream ended earlier on rank 2." in result.flat


@pytest.mark.parametrize("sampler", ["None", "FixedCount(len(data))"])
def test_dataset_of_different_length_is_the_cause(check, sampler):
    """The data differs per rank, so the sampler is not blamed, even a custom one."""
    result = check(f"""
def build():
    data = Numbers(10 if RANK == 1 else 12)
    return DataLoader(data, batch_size=2, sampler={sampler})
""")
    assert result.returncode == 1, result.stderr
    line = line_of("", "class Numbers(")
    assert "Likely cause: Each rank loads a different amount of data." in result.flat
    assert (
        f'Dataset "Numbers" (train.py:{line}) has 12 samples on ranks 0 and 2; 10 samples on rank 1'
        in result.flat
    )
    assert "sampler" not in result.flat.split("How to fix it:")[0].lower()


def test_custom_sampler_with_equal_samples_is_not_blamed(check):
    """Different batch counts, but the custom sampler gave every rank the same samples."""
    result = check("""
class Same(FixedCount):
    pass

class Odd(DataLoader):
    def __iter__(self):
        batches = list(super().__iter__())
        return iter(batches[:-1] if RANK == 0 else batches)

def build():
    return Odd(Numbers(10), batch_size=2, sampler=Same(10))
""")
    assert result.returncode == 1, result.stderr
    assert "Cause unknown" in result.flat
    assert "The sampler gave every rank 10 samples." in result.flat
    assert "loaded the real data" in result.flat  # __iter__ is overridden: no fast path


def test_something_that_is_not_a_dataloader_is_unknown(check):
    code = """
class Loader:
    def __iter__(self):
        return iter(range(3 if RANK == 0 else 4))

def build():
    return Loader()
"""
    result = check(code)
    assert result.returncode == 1, result.stderr
    assert "Cause unknown" in result.flat
    assert f'"Loader" (train.py:{line_of(code, "class Loader")}), not a PyTorch' in result.flat


def test_wrong_length_is_a_note_even_when_counts_match(check):
    result = check("""
class Lies(Stream):
    def __len__(self):
        return 10

def build():
    return DataLoader(Lies(3))
""")
    assert result.returncode == 0, result.stderr
    assert "Note: len(loader) is not the real number of batches" in result.flat


NOISY = """
print("printed while importing")
sys.stdout.write("written to sys.stdout\\n")
os.write(1, b"written to file descriptor 1\\n")
"""

CASES = {
    "ok": ("def build():\n    print('in build')\n    return DataLoader(Stream(2))\n", [], 0),
    "problem": ("DROP_LAST, BATCH_SIZE = True, 4\n" + UNEVEN_SAMPLER, [], 1),
    "crash": ("def build():\n    print('about to fail')\n    raise ValueError('bad')\n", [], 2),
    "wrong name": ("def other():\n    pass\n", [], 2),
    "init twice": ("dist.init_process_group('gloo')\n", [], 2),
    "not sure": ("def build():\n    return DataLoader(Stream(None))\n", ["--max-batches", "3"], 3),
}


@pytest.mark.parametrize("case", CASES)
def test_json_gives_only_json_and_the_same_exit_code(check, case):
    code, options, exit_code = CASES[case]
    as_text = check(NOISY + code, *options)
    as_json = check(NOISY + code, *options, "--json")

    assert as_text.returncode == exit_code, as_text.stderr
    assert as_json.returncode == exit_code, as_json.stderr
    output = json.loads(as_json.stdout)  # fails if anything else is on stdout
    assert output["exit_code"] == exit_code
    assert "written to file descriptor 1" in as_json.stderr
    assert "printed while importing" in as_json.stderr
    # The text report is in the JSON as well, the same as without --json.
    if exit_code == 2:
        # Errors go to stderr, mixed with the prints. Which rank fails first can vary.
        assert output["report"].startswith("ERROR: ")
        assert output["report"].splitlines()[-1] in as_text.stderr
        assert as_text.stdout == ""
    else:
        assert output["report"] == as_text.stdout.rstrip("\n")


def test_json_fields_for_a_problem(check):
    code = "DROP_LAST, BATCH_SIZE = True, 4\n" + UNEVEN_SAMPLER
    output = json.loads(check(code, "--json").stdout)
    assert output["result"] == "problem"
    assert output["world_size"] == 3
    assert output["problem"] == {"epoch": 0, "stops_first": [2]}
    assert output["cause"]["kind"] == "custom_sampler"
    assert output["cause"]["class"] == "Uneven"
    assert output["cause"]["file"] == "train.py"
    assert output["cause"]["line"] == line_of(code, "class Uneven(")
    ranks = output["epochs"][0]["ranks"]
    assert [rank["batches"] for rank in ranks] == [2, 2, 1]
    assert [rank["samples"] for rank in ranks] == [8, 8, 7]
    assert all(rank["finished"] for rank in ranks)


def test_json_fields_for_an_error(check):
    output = json.loads(check("def build():\n    raise ValueError('bad')\n", "--json").stdout)
    assert output["result"] == "error"
    assert output["error"]["kind"] == "crash"
    assert output["error"]["stage"] == "function"
    assert "ValueError: bad" in output["error"]["traceback"]
