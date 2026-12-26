"""The tables in benchmark/ against the scores they come from."""

import json
import re

import pandas as pd
import pytest

from ridespeech.adapt.recipe import CHOICES
from ridespeech.judging import design, report


@pytest.fixture(scope="module")
def recomputed():
    return report.all_tables()


def test_recomputed_tables_are_the_same(recomputed):
    assert report.disagreements(recomputed) == []


def test_a_changed_number_is_noticed(recomputed):
    changed = recomputed["wrong_speed.csv"].copy()
    changed.loc[0, "pesq"] += 1e-6
    (found,) = report.disagreements({"wrong_speed.csv": changed})
    assert found.startswith("wrong_speed.csv")


def test_every_score_is_there():
    scores = report.load_scores()
    trained = {name: list(choice.seeds) for name, choice in CHOICES.items()}
    main = scores[(scores.level == design.MAIN_LEVEL) & scores.told_speed.isna()]
    for system, rows in main.groupby("system", observed=True):
        seeds = trained.get(system, [0])
        assert sorted(rows.seed.unique()) == seeds
        assert len(rows) == 824 * 6 * len(seeds)
    assert main.system.nunique() == 14
    assert not scores[list(design.METRICS)].isna().any().any()


def test_blocks_are_shared_by_all_systems():
    scores = report.load_scores()
    keys = ["level", "split", "speed", "utterance"]
    assert (scores.groupby(keys, observed=True).block.nunique() == 1).all()


def test_only_one_comparison_was_tested():
    table = pd.read_csv(report.BENCHMARK / "differences.csv")
    tested = table[table.status == "tested"]
    assert set(zip(tested.system, tested.minus, strict=True)) == {design.TESTED}
    assert sorted(tested.metric) == ["estoi", "pesq"]
    assert set(tested.level) == {"10dB"} and set(tested.speed) == {"all"}
    # Nothing outside the plan may look planned.
    assert (table[table.minus == "deepfilternet3"].status == "added later").all()
    assert (table[table.split != "both"].status == "added later").all()


def test_verdict_follows_from_its_parts():
    verdict = json.loads((report.BENCHMARK / "verdict.json").read_text("utf-8"))
    parts = verdict["test"]
    assert parts["pesq"]["counts"] and not parts["estoi"]["counts"]
    assert verdict["holds"] is False
    for metric, found in parts.items():
        assert found["margin"] == design.MARGINS[metric]


def test_names_are_the_ones_in_the_guide():
    guide = (report.BENCHMARK.parent / "docs/data.md").read_text("utf-8")
    known = set(re.findall(r"`([^`]+)`", guide))
    scores = report.load_scores()
    assert set(scores.system.cat.categories) <= known
    assert set(scores.level.cat.categories) - {"same-snr-5dB", "same-snr-10dB"} <= known
    files = {p.name for p in report.BENCHMARK.iterdir()}
    assert files <= known
