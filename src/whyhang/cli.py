"""The `whyhang` command line."""

import argparse
import sys
import traceback

from whyhang.launcher import run_ranks
from whyhang.report import EXIT_ERROR, EXIT_NOT_SURE, build_report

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


def world_size(text: str) -> int:
    value = positive_int(text)
    if value < 2:
        raise argparse.ArgumentTypeError("use 2 or more, because one rank has nothing to compare")
    return value


def target(text: str) -> str:
    module, colon, function = text.partition(":")
    if not colon or not module or not function or ":" in function:
        raise argparse.ArgumentTypeError(
            f"write it as MODULE:FUNCTION, for example train:build_dataloader, not {text!r}"
        )
    if module.endswith(".py") or "/" in module:
        name = module.removesuffix(".py").strip("./").replace("/", ".")
        raise argparse.ArgumentTypeError(
            f"use the module name, not the file name. Try {name}:{function}"
        )
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whyhang",
        description="Find uneven batch counts in multi-GPU PyTorch training. No GPU needed.",
        epilog=EXIT_CODES_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    count = commands.add_parser(
        "count",
        help="count the batches each rank gets and compare them",
        description="Count the batches each rank gets and compare them.",
        epilog="example:\n  whyhang count train:build_dataloader --world-size 4\n\n"
        + EXIT_CODES_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    count.add_argument(
        "target",
        type=target,
        metavar="MODULE:FUNCTION",
        help="function that returns your DataLoader, for example train:build_dataloader",
    )
    count.add_argument(
        "--world-size",
        type=world_size,
        required=True,
        metavar="N",
        help="number of ranks to simulate, 2 or more (required)",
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
    args = build_parser().parse_args(argv)
    if args.json:
        # Milestone 3 adds this.
        print("ERROR: --json is not built yet. Run the command without it.", file=sys.stderr)
        return EXIT_ERROR
    try:
        result = run_ranks(
            target=args.target,
            world_size=args.world_size,
            epochs=args.epochs,
            max_batches=args.max_batches,
            timeout=args.timeout,
            full=args.full,
        )
        exit_code, text = build_report(result, args.target, args.timeout)
    except KeyboardInterrupt:
        print("Stopped before there was an answer.", file=sys.stderr)
        return EXIT_NOT_SURE
    except Exception:
        # Python would exit with 1 here, which means "counts are different" for this tool.
        traceback.print_exc()
        print("ERROR: whyhang itself failed. Please report this as a bug.", file=sys.stderr)
        return EXIT_ERROR
    print(text, file=sys.stderr if exit_code == EXIT_ERROR else sys.stdout)
    return exit_code
