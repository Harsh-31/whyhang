"""Compare whyhang's batch counts with what each rank really did in the benchmark runs.

The benchmark's training loop (cases/common.py) prints "rank R: epoch 0 done after N steps"
when a rank runs out of batches, one step per batch. This script reads those lines from the
normal (no debug mode) PyTorch runs and compares N with the number of batches whyhang counted
for the same rank, on the same data, before training.

A rank that froze while waiting for the others never prints that line, so its real count is
not known. Such a rank is reported as not observed, together with whether whyhang said it has
more batches than the shortest rank (which is why it would be left waiting).

    python benchmarks/check_counts.py            # every results-* folder
    python benchmarks/check_counts.py benchmarks/results-modal-full-L4x4-20261221-184102
    python benchmarks/check_counts.py --write    # also save count_check.md in each folder
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DONE = re.compile(r"rank (\d+): epoch 0 done after (\d+) steps")
# The scale test logs only every 50th step, so its exact count per rank is not in the logs.
SKIP = {"scale_transformer"}


def whyhang_counts(case_dir):
    """Batches per rank in epoch 0, from whyhang's JSON: {rank: (batches, finished)}."""
    path = case_dir / "whyhang" / "stdout.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    epochs = data.get("epochs") or []
    if not epochs:
        return None
    return {r["rank"]: (r["batches"], r.get("finished", True)) for r in epochs[0]["ranks"]}


def real_counts(case_dir):
    """Steps per rank from the normal run's logs: {rank: steps}, only for ranks that got there."""
    found = {}
    for log in sorted((case_dir / "normal").glob("rank*.log")):
        for match in DONE.finditer(log.read_text(errors="replace")):
            found[int(match.group(1))] = int(match.group(2))
    return found


def check_folder(folder):
    rows, exact, matched, unobserved = [], 0, 0, []
    for case_dir in sorted(p for p in (folder / "logs").iterdir() if p.is_dir()):
        if case_dir.name in SKIP or not (case_dir / "normal").is_dir():
            continue
        predicted = whyhang_counts(case_dir)
        if predicted is None:
            continue
        real = real_counts(case_dir)
        shortest = min(b for b, _ in predicted.values())
        for rank in sorted(predicted):
            batches, finished = predicted[rank]
            shown = f"{batches}" if finished else f">= {batches}"
            if rank in real:
                ok = real[rank] == batches if finished else real[rank] >= batches
                exact += 1
                matched += ok
                match = "yes" if ok else "**NO**"
                rows.append((case_dir.name, rank, shown, str(real[rank]), match))
            else:
                more = batches > shortest
                note = "not observed: froze while waiting" + (
                    "; whyhang: more batches than the shortest rank" if more else ""
                )
                unobserved.append(more)
                rows.append((case_dir.name, rank, shown, "-", note))
    return rows, exact, matched, unobserved


def report(folder):
    rows, exact, matched, unobserved = check_folder(folder)
    if not exact:
        return None, None
    lines = [
        f"# whyhang's batch counts vs. the real runs: {folder.name}",
        "",
        "Real steps: from `rank R: epoch 0 done after N steps` in the normal PyTorch run",
        "(one step per batch).",
        "",
        "| Case | Rank | whyhang batches | Real steps | Match |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {c} | {r} | {w} | {s} | {m} |" for c, r, w, s, m in rows]
    explained = sum(unobserved)
    summary = (
        f"Matched {matched} of {exact} ranks whose real count is in the logs. "
        f"{len(unobserved)} ranks froze before reaching the end of their data, "
        "so their real count is not known; "
        f"whyhang had said {explained} of them have more batches than the shortest rank."
    )
    lines += ["", summary, ""]
    return "\n".join(lines), matched == exact


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "folders", nargs="*", type=Path, help="results folders (default: benchmarks/results-*)"
    )
    parser.add_argument(
        "--write", action="store_true", help="also save count_check.md in each folder"
    )
    args = parser.parse_args()
    folders = args.folders or sorted(p for p in HERE.glob("results-*") if (p / "logs").is_dir())
    all_ok, any_rows = True, False
    for folder in folders:
        text, ok = report(folder)
        if text is None:
            print(f"{folder.name}: no rank reached the end of its data; nothing to compare.\n")
            continue
        any_rows = True
        all_ok &= ok
        print(text)
        if args.write:
            (folder / "count_check.md").write_text(text)
    sys.exit(0 if all_ok and any_rows else 1)


if __name__ == "__main__":
    main()
