"""Compare the ranks, find the likely cause, and explain it in plain words.

`build_report` gives both the text for people and the data for --json, so the two can never
disagree about the answer or the exit code.
"""

import textwrap
from dataclasses import dataclass, field

from whyhang.launcher import RankEpoch, RankError, RunResult

EXIT_OK = 0
EXIT_DIFFERENT = 1
EXIT_ERROR = 2
EXIT_NOT_SURE = 3

METHODS = {
    "indices": "counted batches of indices. The samples themselves were not loaded.",
    "samples": "loaded the real data.",
}

STAGES = ["start", "import", "function", "count"]
WIDTH = 78  # wrap explanations to fit a normal terminal


@dataclass
class Report:
    exit_code: int
    result: str  # "ok", "problem", "not_sure" or "error"
    text: str
    data: dict  # what --json prints, without the "report" and "exit_code" fields


@dataclass
class Cause:
    # "different_data", "custom_sampler", "custom_batch_sampler", "iterable_dataset" or "unknown"
    kind: str
    # Paragraphs of plain sentences; the report wraps them. For "unknown": what was seen.
    explanation: list[str]
    fix: list[str] = field(default_factory=list)
    culprit: dict | None = None  # the class, as the worker described it


def compare(ranks: list[RankEpoch]) -> str:
    """Return "same", "different" or "unknown" for one epoch.

    The count of an unfinished rank only means "at least this many", so it proves a difference
    only when it is already higher than the count of a rank that finished.
    """
    finished = [rank.count for rank in ranks if rank.finished]
    if finished and max(rank.count for rank in ranks) > min(finished):
        return "different"
    return "same" if len(finished) == len(ranks) else "unknown"


def build_report(result: RunResult, target: str, timeout: float) -> Report:
    if result.error:
        return _error_report(result, target)

    answers = [compare(ranks) for ranks in result.epochs]
    data = {
        "methods": sorted(result.methods),
        "epochs": [
            _epoch_data(epoch, ranks, answers[epoch]) for epoch, ranks in enumerate(result.epochs)
        ],
        "problem": None,
        "cause": None,
        "notes": [],
        "error": None,
    }
    if "different" in answers:
        return _problem_report(result, answers, data)
    if "unknown" in answers:
        return _not_sure_report(result, answers, target, timeout, data)
    return _ok_report(result, data)


# --- the four kinds of report ---


def _ok_report(result, data):
    world_size = len(result.epochs[0])
    totals = [ranks[0].count for ranks in result.epochs]
    checked = "1 epoch" if len(totals) == 1 else f"{len(totals)} epochs"
    if len(set(totals)) == 1:
        lines = [f"OK: all {world_size} ranks got {_batches(totals[0])} ({checked} checked)."]
    else:
        lines = [f"OK: all {world_size} ranks got the same count in each epoch ({checked} checked)"]
        lines += [f"  epoch {epoch}   {total}" for epoch, total in enumerate(totals)]
    lines.append("This checks batch counts only. It does not prove that training cannot freeze.")
    lines += _method_lines(result)

    notes = []
    if 0 in totals:
        notes.append(["0 batches means there was no data. Check that your dataset is found."])
    notes += [note for note in (_last_batch_note(result), _length_note(result)) if note]
    for note in notes:
        lines += ["", "Note: " + note[0], *note[1:]]
    data["notes"] = [" ".join(line.strip() for line in note) for note in notes]
    return Report(EXIT_OK, "ok", "\n".join(lines), data)


def _problem_report(result, answers, data):
    epoch = answers.index("different")
    ranks = result.epochs[epoch]
    shortest = min(rank.count for rank in ranks if rank.finished)
    ended = [i for i, rank in enumerate(ranks) if rank.finished and rank.count == shortest]
    longer = [i for i, rank in enumerate(ranks) if rank.count > shortest]
    # An unfinished rank with a lower count might still end even earlier.
    sure_who_is_first = all(rank.finished or rank.count >= shortest for rank in ranks)
    cause = find_cause(result, epoch, ended)

    lines = [f"PROBLEM: ranks do not get the same number of batches (epoch {epoch})", ""]
    lines += _rank_table(
        ranks,
        marked=ended,
        label="stops first" if sure_who_is_first else "ends here",
        show_samples=cause.kind in ("custom_sampler", "custom_batch_sampler"),
    )
    start = "starts" if len(longer) == 1 else "start"
    has = "has" if len(ended) == 1 else "have"
    lines += [
        "",
        "What can happen:",
        f"  {_rank_names(longer)} {start} batch {shortest + 1}, "
        f"but {_rank_names(ended, capital=False)} {has} no batch left.",
        "  Training will probably freeze there, unless your loop handles uneven data.",
        "",
    ]
    if cause.kind == "unknown":
        lines.append("Cause unknown. Here is what we saw:")
        for item in cause.explanation:
            lines += textwrap.wrap(item, WIDTH, initial_indent="  - ", subsequent_indent="    ")
    else:
        lines += ["Likely cause:", *_paragraphs(cause.explanation)]
        lines += ["", "How to fix it:", *_paragraphs(cause.fix)]

    length_note = _length_note(result, epoch)
    if length_note:
        lines += ["", "Also:", *[f"  {line}" for line in length_note]]
    others = [str(i) for i, answer in enumerate(answers) if answer == "different" and i != epoch]
    if others:
        lines += ["", f"Counts are also different in epoch {_join(others)}."]
    lines += _method_lines(result)

    data["problem"] = {"epoch": epoch, "stops_first": ended if sure_who_is_first else None}
    data["cause"] = {
        "kind": cause.kind,
        "explanation": " ".join(cause.explanation),
        "fix": " ".join(cause.fix) or None,
        "class": cause.culprit["name"] if cause.culprit else None,
        "file": cause.culprit["file"] if cause.culprit else None,
        "line": cause.culprit["line"] if cause.culprit else None,
    }
    if length_note:
        data["notes"].append(" ".join(length_note))
    return Report(EXIT_DIFFERENT, "problem", "\n".join(lines), data)


def _not_sure_report(result, answers, target, timeout, data):
    epoch = answers.index("unknown")
    lines = []
    if result.timed_out:
        lines.append(f"NOT SURE: the time limit of {timeout:g} seconds was reached.")
        lines += _time_limit_advice(result, target)
    else:
        lines += [
            "NOT SURE: the batch limit was reached before the data ended.",
            "Use a higher --max-batches, or leave it out if your data ends by itself.",
        ]
    if "count" in result.stages:
        lines += ["", f"What we saw (epoch {epoch}):", ""]
        lines += _rank_table(result.epochs[epoch])
    lines += _method_lines(result)
    data["timed_out"] = result.timed_out
    data["stages"] = result.stages
    return Report(EXIT_NOT_SURE, "not_sure", "\n".join(lines), data)


def _error_report(result, target):
    error: RankError = result.error
    module, function = target.split(":")
    where = {
        "start": "while whyhang was starting its simulated ranks",
        "import": f"while importing {module}",
        "function": f"inside {function}()",
        "count": "while counting batches",
    }[error.stage]

    details = []
    if error.kind == "mistake":
        lines = [f"ERROR: {error.text}"]
    elif error.kind == "init_twice":
        lines = [
            f"ERROR: your code called init_process_group() {where} (rank {error.rank}).",
            "whyhang has already connected the ranks, and PyTorch allows that only once.",
            "",
            "How to fix it:",
            f"  Move the call out of the code that whyhang runs ({module} and {function}()),",
            "  or guard it like this:",
            "",
            "      if not dist.is_initialized():",
            "          dist.init_process_group(...)",
        ]
        details = error.text.splitlines()
    else:
        lines = [f"ERROR: rank {error.rank} failed {where}. The other ranks were stopped."]
        if error.stage == "import":
            lines += ["", *_import_advice(module)]
        elif error.stage == "start":
            lines.append("This is probably not caused by your code. Please report it as a bug.")
        else:
            lines.append("Fix the error below, then run whyhang again.")
        details = error.text.splitlines()
    if details:
        lines += ["", f"What rank {error.rank} reported:", ""]
        lines += [f"  {line}".rstrip() for line in details]

    data = error_data(
        kind=error.kind,
        message=lines[0].removeprefix("ERROR: ").split("\n")[0],
        rank=error.rank,
        stage=error.stage,
        traceback=error.text if details else None,
    )
    return Report(EXIT_ERROR, "error", "\n".join(lines), data)


def error_data(kind, message, rank=None, stage=None, traceback=None):
    """--json data for an error. The command line also uses it for its own errors."""
    error = {"kind": kind, "message": message, "rank": rank, "stage": stage}
    error["traceback"] = traceback
    return {
        "methods": [],
        "epochs": [],
        "problem": None,
        "cause": None,
        "notes": [],
        "error": error,
    }


# --- finding the cause ---


def find_cause(result: RunResult, epoch: int, ended: list[int]) -> Cause:
    """Name a cause only when the evidence shows it. Otherwise list what was seen."""
    ranks = result.epochs[epoch]
    # Describe the loader of a rank that ended first: its classes made the shorter list.
    info = (result.infos[ended[0]] if ended[0] < len(result.infos) else None) or {}
    seen = _what_we_saw(info, ranks)

    if not info.get("is_dataloader"):
        return Cause("unknown", seen)

    dataset_lengths = [rank.dataset_length for rank in ranks]
    if None not in dataset_lengths and len(set(dataset_lengths)) > 1:
        # The data itself differs, so do not blame the sampler: it may only split what it got.
        dataset = info["dataset"]
        return Cause(
            "different_data",
            [
                "Each rank loads a different amount of data. "
                f'Dataset "{dataset["name"]}"{_where(dataset)} has '
                f"{_by_value(dataset_lengths, ' samples')}."
            ],
            [
                "Make every rank load the same amount of data, for example by splitting it "
                "into equal parts. Or load the same full dataset on every rank and let "
                "DistributedSampler split it."
            ],
            dataset,
        )

    who = _rank_names(ended, capital=False)
    if info["iterable_dataset"]:
        dataset = info["dataset"]
        return Cause(
            "iterable_dataset",
            [
                f'Dataset "{dataset["name"]}"{_where(dataset)} is an IterableDataset: a stream '
                f"of data that decides itself when to stop. The stream ended earlier on {who}."
            ],
            [
                "Make the stream give every rank the same number of batches, for example by "
                "splitting the data into equal parts per rank. Or stop every rank after the "
                "same fixed number of steps."
            ],
            dataset,
        )

    batch_sampler = info["batch_sampler"]
    if batch_sampler and not batch_sampler["from_torch"]:
        # In a map-style DataLoader, every batch comes straight from the batch sampler.
        return Cause(
            "custom_batch_sampler",
            [
                f'Custom batch sampler "{batch_sampler["name"]}"{_where(batch_sampler)} gave '
                f"{who} fewer batches than the other ranks."
            ],
            [
                "Make the batch sampler give every rank the same number of batches: drop the "
                "extra batches, or pad by repeating a few."
            ],
            batch_sampler,
        )

    sampler = info["sampler"]
    samples = [rank.samples for rank in ranks]
    if not sampler["from_torch"] and None not in samples and len(set(samples)) > 1:
        explanation = [
            f'Custom sampler "{sampler["name"]}"{_where(sampler)} gave {who} fewer samples '
            "than the other ranks."
        ]
        if info["drop_last"]:
            explanation.append(
                "drop_last=True on the DataLoader does not fix this. It drops the last, "
                "incomplete batch on each rank separately. It does not make the ranks equal."
            )
        return Cause(
            "custom_sampler",
            explanation,
            [
                "Make the sampler give every rank the same number of samples: drop the extra "
                "samples, or pad by repeating a few. PyTorch's DistributedSampler does this."
            ],
            sampler,
        )

    return Cause("unknown", seen)


def _what_we_saw(info, ranks):
    if not info:
        return ["The rank that ended first did not describe its loader."]
    if not info["is_dataloader"]:
        loader = info["loader"]
        return [
            f'Your function returned "{loader["name"]}"{_where(loader)}, not a PyTorch '
            "DataLoader, so whyhang cannot see how it splits the data."
        ]

    parts = [f'dataset "{info["dataset"]["name"]}"{_where(info["dataset"])}']
    for role in ("sampler", "batch_sampler"):
        item = info[role]
        if item:
            origin = "from PyTorch" if item["from_torch"] else _where(item).strip() or "custom"
            parts.append(f'{role.replace("_", " ")} "{item["name"]}" ({origin.strip("()")})')
    seen = [f"A DataLoader with {_join(parts)}."]

    dataset_lengths = [rank.dataset_length for rank in ranks]
    if None not in dataset_lengths:
        if len(set(dataset_lengths)) > 1:
            seen.append(
                f"The dataset has a different length on each rank: {_by_value(dataset_lengths)}."
            )
        else:
            seen.append(f"The dataset has the same length on every rank: {dataset_lengths[0]}.")
    samples = [rank.samples for rank in ranks]
    if None not in samples:
        if len(set(samples)) > 1:
            seen.append(
                f"The sampler gave the ranks different numbers of samples: {_by_value(samples)}."
            )
        else:
            seen.append(f"The sampler gave every rank {samples[0]} samples.")
    return seen


def _paragraphs(paragraphs):
    lines = []
    for paragraph in paragraphs:
        if lines:
            lines.append("")
        lines += textwrap.wrap(paragraph, WIDTH, initial_indent="  ", subsequent_indent="  ")
    return lines


def _where(item):
    if item and item.get("file"):
        return f" ({item['file']}:{item['line']})"
    return ""


# --- notes and smaller parts ---


def _length_note(result, epoch=None):
    """Lines saying where len(loader) is not the real count, or None."""
    epochs = [epoch] if epoch is not None else range(len(result.epochs))
    for number in epochs:
        wrong = [
            (i, rank)
            for i, rank in enumerate(result.epochs[number])
            if rank.finished
            and rank.reported_length is not None
            and rank.reported_length != rank.count
        ]
        if wrong:
            lines = [f"len(loader) is not the real number of batches (epoch {number}):"]
            lines += [
                f"  rank {i} says {rank.reported_length}, but gave {rank.count}"
                for i, rank in wrong[:4]
            ]
            if len(wrong) > 4:
                lines.append(f"  and {len(wrong) - 4} more ranks")
            lines.append(
                "Anything that uses len(loader), like a learning rate schedule, will be off."
            )
            return lines
    return None


def _last_batch_note(result):
    for epoch, ranks in enumerate(result.epochs):
        sizes = [rank.last_batch_size for rank in ranks]
        if None not in sizes and len(set(sizes)) > 1:
            return [
                f"the last batch does not have the same size on every rank (epoch {epoch}):",
                *[f"  rank {i}   {size}" for i, size in enumerate(sizes)],
                "Normal DDP training is fine with this. Code that gathers outputs from all ranks",
                "may not be.",
            ]
    return None


def _time_limit_advice(result, target):
    module, function = target.split(":")
    # Advise on the rank that got least far: that is where the time went.
    stage = min(result.stages, key=STAGES.index)
    stuck = [rank for rank, value in enumerate(result.stages) if value == stage]
    who = _rank_names(stuck)
    was = "was" if len(stuck) == 1 else "were"
    if stage == "start":
        return ["The simulated ranks were still starting. Use a higher --timeout."]
    if stage == "import":
        return [f"{who} {was} still importing {module}.", "", *_import_advice(module)]
    if stage == "function":
        return [
            f"{who} {was} still inside {function}(), which had not returned.",
            "Check that it does not train, or wait for something that never comes.",
            "If it is only slow, use a higher --timeout.",
        ]
    return [
        "The ranks were still counting.",
        "Use a higher --timeout, or add --max-batches if your data never ends.",
    ]


def _import_advice(module):
    return [
        "How to fix it:",
        f"  Importing {module} runs all of its top-level code. If that code starts training,",
        "  put it under this line, so that it only runs when you start the file yourself:",
        "",
        '      if __name__ == "__main__":',
    ]


def _epoch_data(epoch, ranks, answer):
    return {
        "epoch": epoch,
        "answer": answer,
        "ranks": [
            {
                "rank": i,
                "batches": rank.count,
                "finished": rank.finished,
                "last_batch_size": rank.last_batch_size,
                "samples": rank.samples,
                "reported_length": rank.reported_length,
                "dataset_length": rank.dataset_length,
            }
            for i, rank in enumerate(ranks)
        ],
    }


def _rank_table(ranks, marked=(), label="", show_samples=False):
    columns = [["batches", *[str(r.count) if r.finished else f"{r.count}+" for r in ranks]]]
    if show_samples:
        columns.append(["samples", *[str(r.samples) for r in ranks]])
    if not show_samples:
        columns[0][0] = ""  # One number per rank needs no heading.
    widths = [max(len(text) for text in column) for column in columns]
    number_width = len(str(len(ranks) - 1))

    lines = []
    if show_samples:
        heading = "   ".join(
            f"{column[0]:>{width}}" for column, width in zip(columns, widths, strict=True)
        )
        lines.append(f"  {'':{number_width + 5}}   {heading}")
    for i in range(len(ranks)):
        cells = "   ".join(
            f"{column[i + 1]:>{width}}" if show_samples else f"{column[i + 1]:<{width}}"
            for column, width in zip(columns, widths, strict=True)
        )
        mark = f"   <- {label}" if i in marked else ""
        lines.append(f"  rank {i:>{number_width}}   {cells}{mark}".rstrip())
    if not all(rank.finished for rank in ranks):
        lines += ["", '  "+" means the rank was stopped before its data ended.']
    return lines


def _method_lines(result):
    return [""] + [f"Method: {METHODS[method]}" for method in sorted(result.methods)]


def _by_value(values, unit=""):
    """Group ranks by value: "100 on ranks 0, 1 and 3; 98 on rank 2"."""
    groups = {}
    for rank, value in enumerate(values):
        groups.setdefault(value, []).append(rank)
    return "; ".join(
        f"{value}{unit} on {_rank_names(ranks, capital=False)}" for value, ranks in groups.items()
    )


def _batches(count):
    return "1 batch" if count == 1 else f"{count} batches"


def _rank_names(ranks, capital=True):
    word = "rank" if len(ranks) == 1 else "ranks"
    return f"{word.capitalize() if capital else word} {_join([str(rank) for rank in ranks])}"


def _join(items):
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"
