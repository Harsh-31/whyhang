"""The `whyhang` command line."""

import argparse
import importlib.metadata
import json
import sys
import traceback

from whyhang.launcher import run_ranks
from whyhang.report import EXIT_ERROR, EXIT_NOT_SURE, build_report, error_data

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
    parser = Parser(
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


class Parser(argparse.ArgumentParser):
    """Like argparse, but with --json a mistake in the command is reported as JSON too."""

    json_errors = False

    def error(self, message):
        if not self.json_errors:
            super().error(message)
        text = f"{self.prog}: error: {message}\nRun '{self.prog} --help' to see how to use it."
        print_json(EXIT_ERROR, "error", text, error_data("command", message), None)
        sys.exit(EXIT_ERROR)


def print_json(exit_code, result, text, data, args):
    output = {
        "tool": "whyhang",
        "version": _version(),
        "result": result,
        "exit_code": exit_code,
        "target": args.target if args else None,
        "world_size": args.world_size if args else None,
        **data,
        "report": text,
    }
    print(json.dumps(output, indent=2))


def _version():
    try:
        return importlib.metadata.version("whyhang")
    except importlib.metadata.PackageNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    Parser.json_errors = "--json" in argv
    args = build_parser().parse_args(argv)
    try:
        result = run_ranks(
            target=args.target,
            world_size=args.world_size,
            epochs=args.epochs,
            max_batches=args.max_batches,
            timeout=args.timeout,
            full=args.full,
        )
        report = build_report(result, args.target, args.timeout)
        exit_code, outcome, text, data = report.exit_code, report.result, report.text, report.data
    except KeyboardInterrupt:
        exit_code, outcome = EXIT_NOT_SURE, "not_sure"
        text = "NOT SURE: stopped before there was an answer."
        data = error_data("stopped", "stopped before there was an answer")
    except Exception:
        # Python would exit with 1 here, which means "counts are different" for this tool.
        details = traceback.format_exc().rstrip()
        exit_code, outcome = EXIT_ERROR, "error"
        text = f"ERROR: whyhang itself failed. Please report this as a bug.\n\n{details}"
        data = error_data("tool", "whyhang itself failed", traceback=details)

    if args.json:
        # Only JSON goes to stdout. Prints from user code already go to stderr.
        print_json(exit_code, outcome, text, data, args)
    else:
        print(text, file=sys.stderr if exit_code == EXIT_ERROR else sys.stdout)
    return exit_code
