"""The `evenranks` command line."""

import argparse
import sys

EXIT_CODES_HELP = """\
exit codes:
  0  all ranks got the same count
  1  counts are different
  2  error in your code, the command or the tool
  3  not sure (time limit or batch limit reached before an answer)
"""


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"use a whole number of 1 or more, not {text!r}")
    return value


def positive_seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"use a number of seconds above 0, not {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evenranks",
        description="Find uneven batch counts in multi-GPU PyTorch training. No GPU needed.",
        epilog=EXIT_CODES_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    count = commands.add_parser(
        "count",
        help="count the batches each rank gets and compare them",
        description="Count the batches each rank gets and compare them.",
        epilog="example:\n  evenranks count train:build_dataloader --world-size 4\n\n"
        + EXIT_CODES_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    count.add_argument(
        "target",
        metavar="MODULE:FUNCTION",
        help="function that returns your DataLoader, for example train:build_dataloader",
    )
    count.add_argument(
        "--world-size",
        type=positive_int,
        required=True,
        metavar="N",
        help="number of ranks to simulate (required)",
    )
    count.add_argument(
        "--epochs", type=positive_int, default=1, metavar="N", help="epochs to check (default: 1)"
    )
    count.add_argument(
        "--max-batches",
        type=positive_int,
        metavar="N",
        help="stop each rank after N batches per epoch (default: no limit)",
    )
    count.add_argument(
        "--timeout",
        type=positive_seconds,
        default=300.0,
        metavar="SECONDS",
        help="time limit for the whole run (default: 300)",
    )
    count.add_argument(
        "--full",
        action="store_true",
        help="always load the real data, never use the fast path",
    )
    count.add_argument("--json", action="store_true", help="print machine-readable output")
    return parser


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    # Milestone 2 replaces this. Exit code 2 so nobody mistakes it for a passed check.
    print("evenranks: counting is not built yet, so nothing was checked.", file=sys.stderr)
    return 2
