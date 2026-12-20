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
    report = build_report(result, "train:f", 300)
    assert report.exit_code == 1
    assert "stops first" not in report.text
    assert "<- ends here" in report.text


def test_finds_a_difference_in_a_later_epoch():
    result = RunResult(epochs=[[ended(5), ended(5)], [ended(5), ended(4)]], stages=["count"] * 2)
    report = build_report(result, "train:f", 300)
    assert report.exit_code == 1
    assert "(epoch 1)" in report.text


def test_custom_sampler_without_evidence_is_not_blamed():
    sampler = {"name": "Mine", "module": "train", "from_torch": False, "file": "t.py", "line": 3}
    torch_class = {"name": "X", "module": "torch.utils.data", "from_torch": True}
    info = {
        "is_dataloader": True,
        "iterable_dataset": False,
        "dataset": torch_class,
        "sampler": sampler,
        "batch_sampler": torch_class,
        "drop_last": False,
    }
    for samples, kind in [((8, 7), "custom_sampler"), ((8, 8), "unknown"), ((8, None), "unknown")]:
        ranks = [RankEpoch(2, True, samples=samples[0]), RankEpoch(1, True, samples=samples[1])]
        result = RunResult(epochs=[ranks], stages=["count"] * 2, infos=[info, info])
        report = build_report(result, "train:f", 300)
        assert report.exit_code == 1
        assert report.data["cause"]["kind"] == kind
