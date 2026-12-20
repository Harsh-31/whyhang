import pytest

from whyhang.launcher import RankEpoch, RunResult
from whyhang.report import build_report, compare


def ended(count):
    return RankEpoch(count, finished=True)


def stopped(count):
    return RankEpoch(count, finished=False)


@pytest.mark.parametrize(
    ("ranks", "answer"),
    [
        ([ended(80), ended(80)], "same"),
        ([ended(80), ended(81)], "different"),
        ([ended(0), ended(1)], "different"),
        ([ended(80), stopped(81)], "different"),
        # These ranks might still end at exactly 80.
        ([ended(80), stopped(80)], "unknown"),
        ([ended(80), stopped(3)], "unknown"),
        ([stopped(5), stopped(9)], "unknown"),
        # Two finished ranks already prove it, whatever the third one does.
        ([ended(80), ended(90), stopped(3)], "different"),
    ],
)
def test_compare_only_reports_what_is_certain(ranks, answer):
    assert compare(ranks) == answer


def test_does_not_claim_who_is_first_while_another_rank_may_end_earlier():
    result = RunResult(epochs=[[ended(80), ended(90), stopped(3)]], stages=["count"] * 3)
    code, text = build_report(result, "train:f", 300)
    assert code == 1
    assert "stops first" not in text
    assert "<- ends here" in text


def test_finds_a_difference_in_a_later_epoch():
    result = RunResult(epochs=[[ended(5), ended(5)], [ended(5), ended(4)]], stages=["count"] * 2)
    code, text = build_report(result, "train:f", 300)
    assert code == 1
    assert "(epoch 1)" in text
