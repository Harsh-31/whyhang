"""Code that runs inside each simulated rank.

Rule: never call a collective (barrier, all_reduce, all_gather) here. If ranks waited for each
other, this tool could freeze because of the very bug it is looking for.

Only import torch inside functions. It must load after the rank's environment is set.
"""

import importlib
import inspect
import multiprocessing
import os
import signal
import socket
import sys
import threading
import traceback
import warnings


class UserMistake(Exception):
    """A problem we can explain in one message, without a traceback."""


def run_rank(rank, world_size, port, store_path, target, options, counts, connection):
    """Count the batches of one rank and send what happens to the parent.

    `counts` is memory shared with the parent, one slot per rank and epoch. It is updated on
    every batch, so the parent still knows how far a rank got if it has to kill it.
    """
    # A process group of our own lets the parent stop this rank and its DataLoader workers.
    os.setsid()
    threading.Thread(target=_stop_if_parent_dies, daemon=True).start()
    # Keep the report clean: anything user code prints goes to stderr.
    os.dup2(2, 1)

    module_name, function_name = target.split(":")
    stage = "start"

    def enter(new_stage):
        nonlocal stage
        stage = new_stage
        connection.send(("stage", stage))

    try:
        _set_environment(rank, world_size, port)
        _join_process_group(rank, world_size, store_path)

        enter("import")
        sys.path.insert(0, os.getcwd())
        sys.argv = [module_name]
        module = _import_module(module_name)

        enter("function")
        loader = _call_function(module, module_name, function_name)

        connection.send(("info", _describe_loader(loader)))

        enter("count")
        use_indices = not options["full"] and _can_use_fast_path(loader)
        connection.send(("method", "indices" if use_indices else "samples"))
        for epoch in range(options["epochs"]):
            _set_epoch(loader, epoch)
            slot = rank * options["epochs"] + epoch
            connection.send(("evidence", epoch, _epoch_evidence(loader, options["max_batches"])))
            batches = loader.batch_sampler if use_indices else loader
            finished, last_batch = _count(batches, counts, slot, options["max_batches"])
            size = _batch_size(loader, last_batch, use_indices) if finished else None
            connection.send(("epoch", epoch, finished, size))
        connection.send(("done",))
    except UserMistake as error:
        connection.send(("error", "mistake", stage, str(error)))
    except BaseException as error:  # user code may also raise SystemExit
        kind = "init_twice" if _came_from_init_process_group(error) else "crash"
        connection.send(("error", kind, stage, _user_traceback(error)))


def _stop_if_parent_dies():
    multiprocessing.parent_process().join()
    os.killpg(0, signal.SIGKILL)


def _set_environment(rank, world_size, port):
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        CUDA_VISIBLE_DEVICES="",
    )
    # Same default as torchrun. Without it, every rank tries to use every CPU core.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    # Talk only inside this computer: Gloo then opens no address outside it, and it does not look
    # up the computer's name, which on macOS asks about devices on the local network.
    os.environ["GLOO_SOCKET_IFNAME"] = loopback_interface()


def loopback_interface():
    """Name of the network interface that stays inside this computer."""
    name = {"darwin": "lo0", "linux": "lo"}.get(sys.platform)
    if name is None or name not in [found for _, found in socket.if_nameindex()]:
        raise UserMistake(
            f"cannot find the loopback network interface on this computer ({sys.platform}).\n"
            "whyhang needs it so that the simulated ranks only talk inside this computer.\n"
            "whyhang supports macOS and Linux."
        )
    return name


def _join_process_group(rank, world_size, store_path):
    with warnings.catch_warnings():
        # torch warns once per rank if NumPy is missing. That does not matter here.
        warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
        import torch.distributed as dist

    # The ranks find each other through a file, so no other program can take our port.
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)


def _import_module(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        # Only explain a missing target. A missing import inside the user's file is a crash.
        if error.name and (name == error.name or name.startswith(error.name + ".")):
            raise UserMistake(
                f'cannot find a Python module named "{error.name}".\n'
                f"Run whyhang from the folder that contains it. This run looked in:\n"
                f"  {os.getcwd()}"
            ) from None
        raise


def _call_function(module, module_name, name):
    if not hasattr(module, name):
        functions = [
            key
            for key, value in vars(module).items()
            if inspect.isfunction(value) and value.__module__ == module.__name__
        ]
        found = ", ".join(functions) if functions else "none"
        raise UserMistake(
            f'"{module_name}" has no function named "{name}".\n'
            f"Functions found there: {found}\n"
            f"Check the part after the colon in your command."
        )

    function = getattr(module, name)
    if not callable(function):
        raise UserMistake(
            f'"{module_name}:{name}" is a {type(function).__name__}, not a function.\n'
            f"Point whyhang at a function that returns your DataLoader."
        )
    try:
        inspect.signature(function).bind()
    except TypeError as error:
        raise UserMistake(
            f'"{module_name}:{name}" cannot be called without arguments ({error}).\n'
            f"Write a small function with no arguments that calls it and returns the DataLoader."
        ) from None
    except ValueError:
        pass  # Python cannot read this signature, so just try the call.

    loader = function()
    if not hasattr(loader, "__iter__"):
        raise UserMistake(
            f'"{module_name}:{name}" returned {type(loader).__name__}, '
            f"which cannot be looped over.\n"
            f"Make it return your DataLoader. Is a `return` missing?"
        )
    return loader


def _can_use_fast_path(loader):
    """True if looping over batches of indices gives the same count as the real loader."""
    from torch.utils.data import DataLoader, IterableDataset

    return (
        isinstance(loader, DataLoader)
        and type(loader).__iter__ is DataLoader.__iter__
        and type(loader)._get_iterator is DataLoader._get_iterator
        and not isinstance(loader.dataset, IterableDataset)
        and loader.batch_sampler is not None
    )


def _describe_loader(loader):
    """Which classes the loader is made of. The parent uses this to name a cause."""
    from torch.utils.data import DataLoader, IterableDataset

    info = {"loader": _describe(loader), "is_dataloader": isinstance(loader, DataLoader)}
    if info["is_dataloader"]:
        info["dataset"] = _describe(loader.dataset)
        info["iterable_dataset"] = isinstance(loader.dataset, IterableDataset)
        info["sampler"] = _describe(loader.sampler)
        info["batch_sampler"] = _describe(loader.batch_sampler)
        info["drop_last"] = bool(loader.drop_last)
    return info


def _describe(item):
    """Class name, where it is defined, and whether it comes from PyTorch."""
    if item is None:
        return None
    cls = type(item)
    module = cls.__module__ or ""
    description = {
        "name": cls.__qualname__,
        "module": module,
        "from_torch": module == "torch" or module.startswith("torch."),
        "file": None,
        "line": None,
    }
    try:
        path = inspect.getsourcefile(cls)
        description["line"] = inspect.getsourcelines(cls)[1]
    except (TypeError, OSError):
        return description
    if path:
        relative = os.path.relpath(path)
        description["file"] = path if relative.startswith("..") else relative
    return description


def _epoch_evidence(loader, max_batches):
    """Numbers that help explain a difference. Each is None when it cannot be known."""
    from torch.utils.data import BatchSampler, DataLoader, IterableDataset

    evidence = {"reported_length": _length(loader), "dataset_length": None, "samples": None}
    if not isinstance(loader, DataLoader) or isinstance(loader.dataset, IterableDataset):
        return evidence
    evidence["dataset_length"] = _length(loader.dataset)

    # Samples are counted from the sampler, before the DataLoader groups them into batches,
    # so that a difference hidden by drop_last=True is still visible. This loops over indices
    # only, which is fast. A sampler that never ends is cut off and gives no number.
    batch_sampler = loader.batch_sampler
    try:
        if batch_sampler is None or type(batch_sampler) is BatchSampler:
            batch_size = batch_sampler.batch_size if batch_sampler is not None else 1
            limit = max_batches * batch_size if max_batches else None
            evidence["samples"] = _count_up_to(loader.sampler, lambda index: 1, limit)
        else:
            evidence["samples"] = _count_up_to(batch_sampler, len, max_batches)
    except Exception:
        pass  # Only evidence: counting the batches themselves will show any real error.
    return evidence


def _length(item):
    try:
        return len(item)
    except Exception:
        return None


def _count_up_to(items, size, limit):
    total = 0
    for number, item in enumerate(items, start=1):
        total += size(item)
        if limit is not None and number >= limit:
            return None
    return total


def _set_epoch(loader, epoch):
    batch_sampler = getattr(loader, "batch_sampler", None)
    candidates = [
        getattr(loader, "sampler", None),
        batch_sampler,
        # BatchSampler(DistributedSampler(...)) keeps the real sampler one level down.
        getattr(batch_sampler, "sampler", None),
        getattr(loader, "dataset", None),
    ]
    already_set = []
    for item in candidates:
        if any(item is other for other in already_set):
            continue
        already_set.append(item)
        set_epoch = getattr(item, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)


def _count(batches, counts, slot, max_batches):
    """Return (did the data end by itself, the last batch)."""
    count = 0
    batch = None
    for batch in batches:
        count += 1
        counts[slot] = count
        if count == max_batches:
            return False, batch
    return True, batch


def _batch_size(loader, batch, is_indices):
    """Size of a batch, or None when we cannot be sure."""
    from torch.utils.data import DataLoader, default_collate

    if batch is None:
        return None
    if is_indices:
        return len(batch) if hasattr(batch, "__len__") else None
    # A custom collate function may put any dimension first, so only trust the default one.
    if (
        isinstance(loader, DataLoader)
        and loader.batch_sampler is not None
        and loader.collate_fn is default_collate
    ):
        return _first_dimension(batch)
    return None


def _first_dimension(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.shape[0] if value.ndim else None
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        sizes = (_first_dimension(item) for item in value)
        return next((size for size in sizes if size is not None), None)
    return None


def _came_from_init_process_group(error):
    """True if this error, or one that led to it, was raised by init_process_group()."""
    while error is not None:
        for frame, _ in traceback.walk_tb(error.__traceback__):
            in_torch = frame.f_globals.get("__name__", "").startswith("torch.distributed")
            if in_torch and frame.f_code.co_name == "init_process_group":
                return True
        error = error.__cause__ or error.__context__
    return False


def _user_traceback(error):
    """Format a traceback without the first lines, which are only about whyhang itself."""
    tb = error.__traceback__
    while tb and (
        tb.tb_frame.f_code.co_filename == __file__ or "importlib" in tb.tb_frame.f_code.co_filename
    ):
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(error), error, tb)).rstrip()
