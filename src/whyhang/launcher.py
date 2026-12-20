"""Start the simulated ranks, collect their results, and always stop them again."""

import multiprocessing
import os
import signal
import socket
import sys
import tempfile
import time
from dataclasses import dataclass, field
from multiprocessing.connection import wait

from whyhang.worker import run_rank

# Stopped ranks leave DataLoader semaphores behind. Python's resource tracker removes them and
# prints a scary "leaked semaphore" warning. Python passes this option on to the tracker.
QUIET_TRACKER = "ignore::UserWarning:multiprocessing.resource_tracker"


@dataclass
class RankEpoch:
    """What we know about one rank in one epoch."""

    count: int = 0
    finished: bool = False  # True: the data ended, so `count` is the true count.
    last_batch_size: int | None = None
    # Evidence for the cause. Each is None when it could not be known.
    samples: int | None = None  # how many samples the sampler gave this rank
    reported_length: int | None = None  # what len(loader) said
    dataset_length: int | None = None


@dataclass
class RankError:
    rank: int
    kind: str  # "mistake", "init_twice", "crash" or "died"
    stage: str  # "start", "import", "function" or "count"
    text: str


@dataclass
class RunResult:
    epochs: list[list[RankEpoch]]  # epochs[epoch][rank]
    stages: list[str]
    infos: list[dict | None] = field(default_factory=list)  # what each rank's loader is made of
    methods: set[str] = field(default_factory=set)
    error: RankError | None = None
    timed_out: bool = False


def run_ranks(target, world_size, epochs, max_batches, timeout, full) -> RunResult:
    deadline = time.monotonic() + timeout
    if QUIET_TRACKER not in sys.warnoptions:
        sys.warnoptions.append(QUIET_TRACKER)
    # "spawn" starts clean processes, like separate training processes on a real machine.
    context = multiprocessing.get_context("spawn")
    counts = context.RawArray("q", world_size * epochs)
    options = {"epochs": epochs, "max_batches": max_batches, "full": full}
    result = RunResult(
        epochs=[[RankEpoch() for _ in range(world_size)] for _ in range(epochs)],
        stages=["start"] * world_size,
        infos=[None] * world_size,
    )
    processes = []
    connections = []

    with tempfile.TemporaryDirectory(prefix="whyhang-") as folder:
        store_path = os.path.join(folder, "store")
        port = _free_port()
        try:
            for rank in range(world_size):
                # One pipe per rank. With one shared queue, killing a rank could block the others.
                receiver, sender = context.Pipe(duplex=False)
                process = context.Process(
                    target=run_rank,
                    args=(
                        rank,
                        world_size,
                        port,
                        store_path,
                        target,
                        options,
                        counts,
                        sender,
                    ),
                )
                process.start()
                sender.close()
                processes.append(process)
                connections.append(receiver)

            _collect(result, processes, connections, deadline)
        finally:
            # Also when every rank is done: PyTorch can take many seconds to close DataLoader
            # workers, and nothing that happens after "done" changes the answer.
            _kill(processes)

        if result.timed_out:
            # A rank may have reported something in the last moment before it was stopped.
            for rank, connection in enumerate(connections):
                _read_messages(result, rank, connection)

    for rank in range(world_size):
        for epoch in range(epochs):
            result.epochs[epoch][rank].count = counts[rank * epochs + epoch]
    return result


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _collect(result, processes, connections, deadline):
    """Read messages until every rank is done, one rank fails, or time is up."""
    running = set(range(len(processes)))
    while running:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            result.timed_out = True
            return
        sentinels = [processes[rank].sentinel for rank in running]
        ready = wait([connections[rank] for rank in running] + sentinels, remaining)

        for rank in sorted(running):
            process = processes[rank]
            if connections[rank] not in ready and process.sentinel not in ready:
                continue
            exited = process.sentinel in ready
            state = _read_messages(result, rank, connections[rank])
            if result.error:
                return
            if state == "done":
                running.remove(rank)
            elif exited or state == "closed":
                process.join(1)
                result.error = RankError(
                    rank, "died", result.stages[rank], _describe_exit(process.exitcode)
                )
                return


def _read_messages(result, rank, connection):
    """Handle all waiting messages. Return "done", "closed" or "open"."""
    try:
        while connection.poll():
            kind, *values = connection.recv()
            if kind == "stage":
                result.stages[rank] = values[0]
            elif kind == "method":
                result.methods.add(values[0])
            elif kind == "info":
                result.infos[rank] = values[0]
            elif kind == "evidence":
                epoch, evidence = values
                for name, value in evidence.items():
                    setattr(result.epochs[epoch][rank], name, value)
            elif kind == "epoch":
                epoch, finished, size = values
                result.epochs[epoch][rank].finished = finished
                result.epochs[epoch][rank].last_batch_size = size
            elif kind == "error":
                result.error = result.error or RankError(rank, *values)
            elif kind == "done":
                return "done"
    except (EOFError, OSError):
        return "closed"
    return "open"


def _describe_exit(code):
    if code is not None and code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        hint = " The computer may have run out of memory." if name == "SIGKILL" else ""
        return f"The process was stopped by {name}.{hint}"
    return f"The process ended early with exit code {code} and gave no Python error."


def _kill(processes):
    """Stop every rank together with the DataLoader workers it started."""
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # The group is already gone, or the rank had no time to create it.
        process.kill()
    for process in processes:
        process.join()
