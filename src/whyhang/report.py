"""Compare the ranks and explain the result in plain words."""

from whyhang.launcher import RankEpoch, RankError, RunResult

EXIT_OK = 0
EXIT_DIFFERENT = 1
EXIT_ERROR = 2
EXIT_NOT_SURE = 3

METHODS = {
    "indices": "counted batches of indices. The samples themselves were not loaded.",
    "samples": "loaded the real data.",
}


def compare(ranks: list[RankEpoch]) -> str:
    """Return "same", "different" or "unknown" for one epoch.

    The count of an unfinished rank only means "at least this many", so it proves a difference
    only when it is already higher than the count of a rank that finished.
    """
    finished = [rank.count for rank in ranks if rank.finished]
    if finished and max(rank.count for rank in ranks) > min(finished):
        return "different"
    return "same" if len(finished) == len(ranks) else "unknown"


def build_report(result: RunResult, target: str, timeout: float) -> tuple[int, str]:
    """Return the exit code and the text to print."""
    if result.error:
        return EXIT_ERROR, _error_report(result.error, target)

    answers = [compare(ranks) for ranks in result.epochs]
    if "different" in answers:
        return EXIT_DIFFERENT, _problem_report(result, answers)
    if "unknown" in answers:
        return EXIT_NOT_SURE, _not_sure_report(result, answers, target, timeout)
    return EXIT_OK, _ok_report(result)


def _ok_report(result):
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
    if 0 in totals:
        lines += ["", "Note: 0 batches means there was no data. Check that your dataset is found."]
    lines += _last_batch_note(result)
    return "\n".join(lines)


def _problem_report(result, answers):
    epoch = answers.index("different")
    ranks = result.epochs[epoch]
    shortest = min(rank.count for rank in ranks if rank.finished)
    # An unfinished rank with a lower count might still end even earlier.
    sure_who_is_first = all(rank.finished or rank.count >= shortest for rank in ranks)
    label = "stops first" if sure_who_is_first else "ends here"

    lines = [f"PROBLEM: ranks do not get the same number of batches (epoch {epoch})", ""]
    lines += _rank_lines(ranks, lambda r: r.finished and r.count == shortest, label)

    ended = [i for i, rank in enumerate(ranks) if rank.finished and rank.count == shortest]
    longer = [i for i, rank in enumerate(ranks) if rank.count > shortest]
    start = "starts" if len(longer) == 1 else "start"
    has = "has" if len(ended) == 1 else "have"
    lines += [
        "",
        "What can happen:",
        f"  {_rank_names(longer)} {start} batch {shortest + 1}, "
        f"but {_rank_names(ended, capital=False)} {has} no batch left.",
        "  Training will probably freeze there, unless your loop handles uneven data.",
    ]
    others = [str(i) for i, answer in enumerate(answers) if answer == "different" and i != epoch]
    if others:
        lines += ["", f"Counts are also different in epoch {_join(others)}."]
    return "\n".join(lines + _method_lines(result))


def _not_sure_report(result, answers, target, timeout):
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
        lines += _rank_lines(result.epochs[epoch])
    return "\n".join(lines + _method_lines(result))


def _time_limit_advice(result, target):
    module, function = target.split(":")
    # Advise on the rank that got least far: that is where the time went.
    stage = min(result.stages, key=["start", "import", "function", "count"].index)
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


def _error_report(error: RankError, target):
    module, function = target.split(":")
    if error.kind == "mistake":
        return f"ERROR: {error.text}"

    where = {
        "start": "while whyhang was starting its simulated ranks",
        "import": f"while importing {module}",
        "function": f"inside {function}()",
        "count": "while counting batches",
    }[error.stage]

    if error.kind == "init_twice":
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
    else:
        lines = [f"ERROR: rank {error.rank} failed {where}. The other ranks were stopped."]
        if error.stage == "import":
            lines += ["", *_import_advice(module)]
        elif error.stage == "start":
            lines.append("This is probably not caused by your code. Please report it as a bug.")
        else:
            lines.append("Fix the error below, then run whyhang again.")
    lines += ["", f"What rank {error.rank} reported:", ""]
    lines += [f"  {line}".rstrip() for line in error.text.splitlines()]
    return "\n".join(lines)


def _rank_lines(ranks, is_marked=lambda rank: False, label=""):
    texts = [str(rank.count) if rank.finished else f"{rank.count}+" for rank in ranks]
    width = max(len(text) for text in texts)
    number_width = len(str(len(ranks) - 1))
    lines = []
    for i, (rank, text) in enumerate(zip(ranks, texts, strict=True)):
        mark = f"   <- {label}" if is_marked(rank) else ""
        lines.append(f"  rank {i:>{number_width}}   {text:<{width}}{mark}".rstrip())
    if not all(rank.finished for rank in ranks):
        lines += ["", '  "+" means the rank was stopped before its data ended.']
    return lines


def _method_lines(result):
    return [""] + [f"Method: {METHODS[method]}" for method in sorted(result.methods)]


def _last_batch_note(result):
    for epoch, ranks in enumerate(result.epochs):
        sizes = [rank.last_batch_size for rank in ranks]
        if None not in sizes and len(set(sizes)) > 1:
            return [
                "",
                f"Note: the last batch does not have the same size on every rank (epoch {epoch}):",
                *[f"  rank {i}   {size}" for i, size in enumerate(sizes)],
                "Normal DDP training is fine with this. Code that gathers outputs from all ranks",
                "may not be.",
            ]
    return []


def _batches(count):
    return "1 batch" if count == 1 else f"{count} batches"


def _rank_names(ranks, capital=True):
    word = "rank" if len(ranks) == 1 else "ranks"
    return f"{word.capitalize() if capital else word} {_join([str(rank) for rank in ranks])}"


def _join(items):
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"
