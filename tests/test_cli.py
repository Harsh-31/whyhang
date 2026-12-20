import subprocess
import sys
from pathlib import Path

import pytest

from evenranks.cli import build_parser, main


def test_installed_command_prints_help():
    command = Path(sys.executable).parent / "evenranks"
    result = subprocess.run([command, "--help"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0
    assert "count" in result.stdout
    assert "exit codes:" in result.stdout


def test_count_defaults_match_the_spec():
    args = build_parser().parse_args(["count", "train:build_dataloader", "--world-size", "4"])
    assert args.target == "train:build_dataloader"
    assert args.world_size == 4
    assert args.epochs == 1
    assert args.max_batches is None
    assert args.timeout == 300
    assert args.full is False
    assert args.json is False


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["count", "train:f"],
        ["count", "train:f", "--world-size", "0"],
        ["count", "train:f", "--world-size", "four"],
        ["count", "train:f", "--world-size", "2", "--timeout", "0"],
        ["count", "train:f", "--world-size", "2", "--timeout", "nan"],
    ],
)
def test_bad_commands_exit_with_2(arguments):
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2


def test_unfinished_count_does_not_look_like_success(capsys):
    assert main(["count", "train:f", "--world-size", "2"]) == 2
    assert "nothing was checked" in capsys.readouterr().err
