"""The numbers in the documents against the tables and settings they come from.

Tables are compared cell by cell. In running text every number has to be one that a source
gives, and every source has to be used; two numbers that trade places would slip through.
Numbers written as words are not checked.
"""

import functools
import json
import re

import numpy as np
import pandas as pd
import pytest

from ridespeech.adapt import recipe, sampling
from ridespeech.enhancers.registry import WEIGHTS
from ridespeech.judging import design, measures
from ridespeech.judging.report import BENCHMARK, load_scores
from ridespeech.sound import loudness
from ridespeech.sound.wavio import RATE

HOME = BENCHMARK.parent
TESTED = design.TESTED
LEAD = ("tuned-helmet", "deepfilternet3")
VERDICT = json.loads((BENCHMARK / "verdict.json").read_text("utf-8"))
NUMBER = re.compile(r"(?<![\w.])(?:\d{4}-\d\d-\d\d|-?\d+(?:,\d{3})*(?:\.\d+)?)")


@functools.cache
def kept(name: str) -> pd.DataFrame:
    return pd.read_csv(BENCHMARK / name)


def pick(name: str, value: str, **where):
    rows = kept(name)
    for column, wanted in where.items():
        rows = rows[rows[column].astype(str) == str(wanted)]
    assert len(rows) == 1, (name, where)
    return rows.iloc[0][value]


def difference(pair, metric, value="difference", **where):
    where = {"level": "10dB", "speed": "all", "split": "both", "speaker": "both"} | where
    return pick("differences.csv", value, system=pair[0], minus=pair[1], metric=metric, **where)


def spelled(metric, digits, **where) -> str:
    middle, low, high = (
        f"{difference(TESTED, metric, value, **where):.{digits}f}"
        for value in ("difference", "low", "high")
    )
    return f"{middle} [{low}, {high}]"


def document(name: str) -> str:
    return (HOME / name).read_text("utf-8")


def rows_of(name: str) -> list[list[str]]:
    """All table rows of a document, header and rule included."""
    lines = document(name).splitlines()
    return [[c.strip() for c in x.strip("|").split("|")] for x in lines if x.startswith("|")]


@functools.cache
def loud_start_snr() -> tuple[str, str]:
    """Mean SNR in the 30 s left out, and of the same speech on the rest of that recording."""
    rows = pd.read_csv(
        BENCHMARK / "per_utterance.csv.xz",
        usecols=["system", "level", "split", "speed", "utterance", "snr_db"],
    ).query("system == 'unprocessed' and split == 2 and speed == 40")
    start = rows[rows.level == "10dB-loud-start"]
    rest = rows[(rows.level == "10dB") & rows.utterance.isin(start.utterance)]
    assert len(start) == len(rest) == 412
    return f"{start.snr_db.mean():.1f}", f"{rest.snr_db.mean():.1f}"


def running_text(name: str) -> str:
    text = re.sub(r"```.*?```", "", document(name), flags=re.S)
    text = re.sub(r"\]\([^)]*\)|`[^`]*`|10283/2791|\b1e-9\b", " ", text)
    return "\n".join(x for x in text.splitlines() if not x.startswith(("|", "#")))


def compare_numbers(name: str, sourced: dict[str, list[str]]) -> None:
    found = set(NUMBER.findall(running_text(name)))
    known = {number for numbers in sourced.values() for number in numbers}
    assert found - known == set(), "numbers without a source"
    assert {k: set(v) - found for k, v in sourced.items() if set(v) - found} == {}, "unused"


def test_readme_table_of_the_test():
    rows = {row[0]: row[1:] for row in rows_of("README.md") if len(row) == 3}
    for label, speed in {"All speeds, tested": "all", "40 km/h": 40, "60 km/h": 60, "80 km/h": 80}.items():  # fmt: skip  # noqa: E501
        expected = [spelled("pesq", 3, speed=speed), spelled("estoi", 4, speed=speed)]
        assert rows[label] == expected
    outcomes = [VERDICT["test"][metric]["outcome"] for metric in ("pesq", "estoi")]
    assert outcomes == ["better by the margin", "no meaningful difference"]
    assert rows["Outcome"] == ["better by the margin", "less than the margin"]


def test_readme_table_of_all_systems():
    rows = {re.findall("`(.+?)`", row[0])[0]: row[1:] for row in rows_of("README.md")
            if len(row) == 7 and "`" in row[0]}  # fmt: skip
    assert set(rows) == set(kept("by_speed.csv").system) and len(rows) == 14
    for system, cells in rows.items():
        assert cells == [
            f"{pick('by_speed.csv', 'mean', level='10dB', system=system, metric=m, speed=v):.3f}"
            for m in ("pesq", "estoi")
            for v in design.SPEEDS
        ], system


def test_readme_table_of_levels():
    rows = [row for row in rows_of("README.md") if len(row) == 5 and row[0][0].isdigit()]
    for row, level in zip(rows, ["5dB", "10dB", "15dB", "10dB-rise1.5", "10dB-rise2"], strict=True):
        assert row[1:] == [
            f"{difference(pair, metric, level=level):.{digits}f}"
            for pair in (TESTED, LEAD)
            for metric, digits in (("pesq", 3), ("estoi", 4))
        ], level
        assert row[0].startswith(f"{design.LEVELS[level][0]} dB")


def test_readme_text():
    def floor(speed):
        share = pick("near_floor.csv", "share", level="10dB", speed=speed, split="both",
                     system="unprocessed")  # fmt: skip
        return f"{100 * share:.1f}"

    pesq = VERDICT["test"]["pesq"]
    low, high = pesq["interval"]
    start = ("tuned-public-wind", "gtcrn-dns3")
    told = ("tuned-helmet-with-speed", "tuned-helmet")
    hours = pd.read_csv(WEIGHTS / "index.csv").query("steps == 2000").training_seconds / 3600
    size = kept("model_size.csv").set_index("system").parameters
    settings = {
        "speeds": ["40", "60", "80"],
        "margins": ["0.10", "0.02"],
        "bottom of PESQ": ["1.10", "30", floor(60), floor(80)],
        "level": ["10", "824", "412"],
        "models": [str(len(list(WEIGHTS.glob("*.pt"))))],
        "wind": ["18", f"{sampling.AIRFLOW[80]}"],
        "training": [f"{recipe.Recipe.steps:,}", f"{hours.mean():.1f}"],
        "interval": ["95"],
        "first trial": [str(kept("pilot.csv.xz").utterance.nunique())],
        "from my own records": ["2017", "4.0", "2024", "1.3", "0.7", "12"],
        "output of enhance": [f"{RATE // 1000}"],
    }
    assert (f"{design.MARGINS['pesq']:.2f}", f"{design.MARGINS['estoi']:.2f}") == ("0.10", "0.02")
    assert (design.NEAR_FLOOR, design.TOO_MANY_NEAR_FLOOR) == (1.1, 0.3)
    compare_numbers(
        "README.md",
        settings
        | {
            "deepfilternet3": [
                f"{-difference(LEAD, 'pesq'):.3f}",
                f"{-difference(LEAD, 'estoi'):.4f}",
                f"{-difference(LEAD, 'estoi', speed=80):.3f}",
                f"{difference(LEAD, 'pesq', speed=40):.3f}",
                f"{-difference(LEAD, 'pesq', speaker='p232'):.3f}",
                f"{difference(LEAD, 'pesq', speaker='p257'):.3f}",
            ],
            "sizes": [f"{size['deepfilternet3']:,}", f"{size['gtcrn-dns3']:,}"],
            "public wind": [f"{-difference(start, 'pesq'):.3f}",
                            f"{difference(start, 'estoi'):.4f}"],
            "speed input": [f"{difference(told, 'pesq'):.3f}", f"{difference(told, 'estoi'):.4f}"],
            "splits": [f"{pesq['by_split'][s]:.3f}" for s in "12"],
            "half-width": [f"{(high - low) / 2:.3f}"],
            "speakers": [f"{difference(TESTED, 'pesq', speaker=s):.3f}" for s in design.SPEAKERS],
        },
    )  # fmt: skip
    # Level in ESTOI at 40 km/h: the interval has 0 in it.
    assert difference(LEAD, "estoi", "low", speed=40) < 0 < difference(LEAD, "estoi", "high", speed=40)  # fmt: skip  # noqa: E501
    assert f"{len(load_scores()):,} scored outputs" in document("README.md")


def test_reasons_for_the_margins():
    """What the first trial had shown when I chose them."""
    trial = kept("pilot.csv.xz")
    rows = [row for row in rows_of("docs/protocol.md") if len(row) == 3 and "gain" in row[2]]
    for row, metric, digits in zip(rows, ("pesq", "estoi"), (2, 3), strict=True):
        means = trial.groupby("system")[metric].mean()
        gain = (means - means["unprocessed"]).max()
        cells = trial.groupby(["system", "speed", "snr_db", "split"])[metric].mean().unstack()
        gap = (cells[1] - cells[2]).abs().max()
        assert row[1] == f"{design.MARGINS[metric]:.2f}"
        assert re.findall(r"\(([\d.]+)\)", row[2]) == [f"{gain:.{digits}f}", f"{gap:.3f}"]


def test_protocol_table_of_the_test():
    rows = {row[0]: row[1:] for row in rows_of("docs/protocol.md") if len(row) == 3}
    pesq, estoi = (VERDICT["test"][metric] for metric in ("pesq", "estoi"))
    assert rows["Difference"] == [spelled("pesq", 4), spelled("estoi", 4)]
    assert rows["p, corrected"] == [f"{pesq['p_holm']:.4f}", f"{estoi['p_holm']:.1f}"]
    assert rows["Outcome"] == [pesq["outcome"], estoi["outcome"]]
    for label, key in {"Split 1, split 2": "by_split", "Seeds 1, 2, 3": "by_seed"}.items():
        assert rows[label] == [
            ", ".join(f"{x:.{digits}f}" for x in found[key].values())
            for found, digits in ((pesq, 3), (estoi, 4))
        ]


def test_protocol_text():
    checks = VERDICT["test"]
    neighbours = [
        f"{end(checks[m]['correlation_of_neighbouring_blocks'].values()):.2f}"
        for m in ("pesq", "estoi")
        for end in (min, max)
    ]
    again = VERDICT["redrawing_three_neighbours_at_once"]
    assert [again[m]["outcome"] for m in checks] == [checks[m]["outcome"] for m in checks]
    assert VERDICT["speeds_with_pesq_near_its_floor"] == [60, 80]
    alone = VERDICT["pesq_without_those_speeds"]

    loud = kept("loud_start.csv").pivot(index="metric", columns="system")
    ahead = [
        f"{loud[part].loc[metric, TESTED[0]] - loud[part].loc[metric, TESTED[1]]:.{digits}f}"
        for part in ("first_30_s", "rest")
        for metric, digits in (("pesq", 3), ("estoi", 4))
    ]
    scored = loud.loc[["pesq", "estoi"]]
    assert (scored["first_30_s"] < scored["rest"]).all().all()
    lead = {part: scored[part][LEAD[0]] - scored[part][LEAD[1]] for part in ("first_30_s", "rest")}
    assert (lead["first_30_s"] < 0).all() and (lead["rest"] > 0).all()

    wrong = kept("wrong_speed.csv")
    biggest = [wrong[m].iloc[int(np.argmax(wrong[m].abs()))] for m in ("pesq", "estoi")]
    assert max(biggest) < 0
    compare_numbers(
        "docs/protocol.md",
        {
            "speeds": ["40", "60", "80"],
            "dates": ["2026-12-01", "2026-12-04"],
            "settings": [
                f"{loudness.SPEECH_LEVEL:.0f}",
                f"{design.LEVELS['10dB'][0]}",
                f"{recipe.Recipe.steps:,}",
                f"{recipe.CHOICES['tuned-helmet-per-speed'].steps}",
                f"{design.DRAWS:,}",
                f"{design.ALPHA}",
                f"{design.NEAR_FLOOR:.2f}",
                f"{100 * design.TOO_MANY_NEAR_FLOOR:.0f}",
                f"{measures.WORST['si_sdr_db']:.0f}",
                f"{recipe.Recipe.batch}",
            ],
            "scored outputs": [f"{len(load_scores()):,}"],
            "systems and models": ["14", "32"],
            "margins": [f"{x:.2f}" for x in design.MARGINS.values()],
            "trial": [str(kept("pilot.csv.xz").utterance.nunique()), "0", "5"],
            "alone": [f"{x:.3f}" for x in (alone["difference"], *alone["interval"])],
            "neighbours": neighbours,
            "loud start": [*ahead, *loud_start_snr()],
            "wrong speed": [f"{-x:.3f}" for x in biggest],
            "from my own records": ["250", "427", "308", "882", "12", "3", "4", "1", "2", "20"],
        },
    )


def test_guide_to_the_data():
    text, rows = document("docs/data.md"), rows_of("docs/data.md")
    for level in [*design.LEVELS, "same"]:
        same = ", ".join(f"`{x}`" for x in design.SAME_SNR)
        (row,) = [r for r in rows if r[0] == (same if level == "same" else f"`{level}`")]
        if level != "same":
            snrs = [loudness.SPEECH_LEVEL - design.noise_gain_db(level, v) - loudness.WIND_LEVEL[v]
                    for v in design.SPEEDS]  # fmt: skip
            assert row[1] == ", ".join(f"{x:.1f}" for x in snrs)
        count = load_scores().query("level == @level").utterance.nunique()
        assert row[2] == ("412" if level == "same" else str(count))
    (loud,) = [row for row in rows if row[0] == "`10dB-loud-start`"]
    assert loud[1:3] == [f"{loud_start_snr()[0]} on average, 40 km/h only", "412"]
    levels = next(row for row in rows if row[0] == "Mean level, dBFS")
    assert levels[1:] == [f"{x:.2f}" for x in loudness.WIND_LEVEL.values()]
    main = load_scores().query("level == '10dB'")
    counts = main.groupby(["speed", "split"]).block.max().unstack() + 1
    blocks = next(row for row in rows if row[0].startswith("Test blocks"))
    assert blocks[1:] == [f"{counts.loc[v, 1]}, {counts.loc[v, 2]}" for v in design.SPEEDS]
    for speed in (60, 80):
        assert f"{loudness.WIND_LEVEL[speed] - loudness.WIND_LEVEL[40]:.2f}" in text
    assert f"{len(load_scores()):,} in all" in text


@pytest.mark.parametrize("name", ["README.md", "docs/protocol.md", "docs/data.md"])
def test_links_lead_somewhere(name):
    for target in re.findall(r"\]\(([^)#]+)[^)]*\)", document(name)):
        if not target.startswith("http"):
            assert ((HOME / name).parent / target).exists(), target


def test_readme_fits_on_a_page_or_two():
    assert len(document("README.md").splitlines()) <= 110
