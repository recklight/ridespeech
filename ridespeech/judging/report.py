"""Every table in benchmark/ from the score of every utterance.

    python -m ridespeech.judging.report                  compare with the tables in benchmark/
    python -m ridespeech.judging.report --write FOLDER   write them somewhere else

model_size.csv and training_curves.csv are records and not calculations, so they are left out.
"""

import argparse
import functools
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import design, intervals
from .design import MAIN_LEVEL, METRICS, SPEAKERS, SPEEDS, SPLITS, TESTED

BENCHMARK = Path(__file__).resolve().parents[2] / "benchmark"
ONE_SCORE = ["system", "level", "split", "speed", "utterance", "block"]
SCORED = list(design.MARGINS)


def load_scores() -> pd.DataFrame:
    """One row per output. ``told_speed`` is only filled where a model got a wrong speed."""
    names = ["system", "level", "utterance"]
    return pd.read_csv(
        BENCHMARK / "per_utterance.csv.xz",
        usecols=[*ONE_SCORE, "seed", "told_speed", *METRICS],
        dtype=dict.fromkeys(names, "category") | {"told_speed": "Int64"},
    )


def over_seeds(scores: pd.DataFrame) -> pd.DataFrame:
    """Scores are averaged over the training seeds, utterance by utterance. Outputs are not."""
    right = scores[scores.told_speed.isna()]
    means = right.groupby(ONE_SCORE, observed=True)[list(METRICS)].mean().reset_index()
    return means.astype(dict.fromkeys(["system", "level", "utterance"], str))


class Results:
    """Mean scores with their redraws, for any system, level, speed, split or speaker."""

    def __init__(self, means: pd.DataFrame, how=intervals.redraw):
        main = means[means.level == MAIN_LEVEL]
        self.blocks = {
            (split, speed): int(main[(main.split == split) & (main.speed == speed)].block.max()) + 1
            for split in SPLITS
            for speed in SPEEDS
        }
        self.redrawn = how(self.blocks)
        means = means.assign(speaker=means.utterance.str[:4], count=1.0)
        keys = ["system", "level", "split", "speed", "speaker", "block"]
        self.sums = means.groupby(keys)[[*METRICS, "count"]].sum()
        self.recording = functools.cache(self._one_recording)

    def per_block(self, system, level, split, speed, metric, speaker=None) -> np.ndarray:
        """Sum of the scores and number of utterances in every block."""
        rows = self.sums.loc[(system, level, split, speed), [metric, "count"]]
        rows = rows.loc[speaker] if speaker else rows.groupby(level="block").sum()
        blocks = range(self.blocks[split, speed])
        return rows.reindex(blocks, fill_value=0.0).to_numpy().T

    def _one_recording(self, *what, speaker=None) -> intervals.Estimate:
        """Arguments as in per_block."""
        total, count = self.per_block(*what, speaker=speaker)
        times = self.redrawn[what[2], what[3]]
        return intervals.Estimate(total.sum() / count.sum(), (times @ total) / (times @ count))

    def mean(self, system, metric, level=MAIN_LEVEL, speeds=SPEEDS, splits=SPLITS, speaker=None):
        """Mean of the recordings of a speed, then of the speeds."""
        return intervals.average(
            [
                intervals.average(
                    [
                        self.recording(system, level, split, speed, metric, speaker=speaker)
                        for split in splits
                    ]
                )
                for speed in speeds
            ]
        )

    def difference(self, pair, metric, **where) -> intervals.Estimate:
        return self.mean(pair[0], metric, **where) - self.mean(pair[1], metric, **where)

    def how_many(self, level=MAIN_LEVEL, speaker=None) -> int:
        rows = self.sums.loc[("unprocessed", level, 1, 40), "count"]
        return int((rows.loc[speaker] if speaker else rows).sum())


def by_speed(results: Results) -> pd.DataFrame:
    rows = []
    for level in [*design.LEVELS, *design.SAME_SNR]:
        for system in results.sums.index.unique("system"):
            for metric in METRICS:
                for speed in SPEEDS:
                    e = results.mean(system, metric, level, [speed])
                    rows.append([level, system, metric, speed, e.value, *e.bounds()])
    return pd.DataFrame(rows, columns=["level", "system", "metric", "speed", "mean", "low", "high"])


def speed_change(results: Results) -> pd.DataFrame:
    rows = []
    for system in results.sums.index.unique("system"):
        for metric in METRICS:
            slow = results.mean(system, metric, speeds=[40])
            for speed in (60, 80):
                e = results.mean(system, metric, speeds=[speed]) - slow
                rows.append([system, metric, 40, speed, e.value, *e.bounds()])
    names = ["system", "metric", "from_speed", "to_speed", "change", "low", "high"]
    return pd.DataFrame(rows, columns=names)


def differences(results: Results) -> pd.DataFrame:
    """Every "this minus that". Rows without an interval were only worked out as means."""
    rows = []

    def add(pair, metric, status, level=MAIN_LEVEL, speeds=SPEEDS, split=None, speaker=None,
            interval=True):  # fmt: skip
        splits = [split] if split else SPLITS
        e = results.difference(
            pair, metric, level=level, speeds=speeds, splits=splits, speaker=speaker
        )
        rows.append(
            {
                "system": pair[0],
                "minus": pair[1],
                "metric": metric,
                "level": level,
                "speed": "all" if speeds == SPEEDS else "+".join(map(str, speeds)),
                "split": split or "both",
                "speaker": speaker or "both",
                "utterances": results.how_many(level, speaker),
                "difference": e.value,
                "low": e.bounds()[0] if interval else None,
                "high": e.bounds()[1] if interval else None,
                "status": status,
            }
        )

    each_and_all = [*((s,) for s in SPEEDS), SPEEDS]
    for pair, status in design.COMPARISONS.items():
        for metric in METRICS:
            for speeds in each_and_all:
                # The test is on the two scores with a margin, over all speeds together.
                tested = status != "tested" or (metric in SCORED and speeds == SPEEDS)
                add(pair, metric, status if tested else "planned estimate", speeds=speeds)
            if pair[0] == "tuned-generated-wind":
                add(pair, metric, status, speeds=(40, 60))
    other_levels = [level for level in design.LEVELS if level != MAIN_LEVEL]
    for metric in METRICS:
        for level in other_levels:
            add(TESTED, metric, "planned estimate", level)
        for speaker in SPEAKERS:
            add(TESTED, metric, "planned estimate", speaker=speaker)
    recordings = [(split, (speed,)) for split in SPLITS for speed in SPEEDS]
    for pair in list(design.COMPARISONS)[:3]:
        for split, speeds in recordings:
            for metric in SCORED:
                add(pair, metric, "added later", speeds=speeds, split=split)
    lead = ("tuned-helmet", "deepfilternet3")
    for metric in SCORED:
        for speeds in each_and_all:
            for speaker in SPEAKERS:
                add(lead, metric, "added later", speeds=speeds, speaker=speaker, interval=False)
            for level in other_levels:
                add(lead, metric, "added later", level, speeds, interval=False)
    return pd.DataFrame(rows)


def near_floor(means: pd.DataFrame) -> pd.DataFrame:
    """Share of utterances with a PESQ below 1.10."""
    means = means[means.level.isin([*design.LEVELS, *design.SAME_SNR])]
    low = means.assign(share=means.pesq < design.NEAR_FLOOR)
    both = low.groupby(["level", "speed", "system"], as_index=False).share.mean()
    some = low[(low.level == MAIN_LEVEL) & low.system.isin(["unprocessed", *TESTED])]
    each = some.groupby(["level", "speed", "system", "split"], as_index=False).share.mean()
    table = pd.concat([both.assign(split="both"), each.astype({"split": str})])
    return table[["level", "speed", "split", "system", "share"]].reset_index(drop=True)


def seed_range(scores: pd.DataFrame) -> pd.DataFrame:
    """Lowest and highest mean over the training seeds of one kind of model."""
    rows = scores[(scores.level == MAIN_LEVEL) & scores.told_speed.isna() & (scores.seed > 0)]
    # As text, because the order of the categories depends on the pandas version.
    rows = rows.astype({"system": str})
    cells = rows.groupby(["system", "seed", "split", "speed"], observed=True)[list(METRICS)].mean()
    seeds = cells.groupby(level=["system", "seed"], observed=True).mean()
    by_system = seeds.rename_axis(columns="metric").groupby(level="system", observed=True)
    table = pd.DataFrame({"lowest": by_system.min().stack(), "highest": by_system.max().stack()})
    return table.assign(range=table.highest - table.lowest).reset_index()


def wrong_speed(scores: pd.DataFrame) -> pd.DataFrame:
    """The model that is told the speed, told a wrong one, minus the same model told right."""
    rows = scores[(scores.system == "tuned-helmet-with-speed") & (scores.level == MAIN_LEVEL)]
    keys = ["split", "speed", "utterance"]
    right = rows[rows.told_speed.isna()].groupby(keys, observed=True)[list(METRICS)].mean()
    parts = []
    for told, some in rows.dropna(subset="told_speed").groupby("told_speed"):
        wrong = some.groupby(keys, observed=True)[list(METRICS)].mean()
        change = (wrong - right.loc[wrong.index]).groupby(level="speed").mean()
        parts.append(change.reset_index().assign(told_speed=int(told)))
    return pd.concat(parts, ignore_index=True)[["told_speed", "speed", *METRICS]]


def loud_start(means: pd.DataFrame) -> pd.DataFrame:
    """The first 30 s of one recording, which the study left out, against the rest of it."""
    start = means[means.level == "10dB-loud-start"]
    rest = means[
        (means.level == MAIN_LEVEL)
        & (means.split == 2)
        & (means.speed == 40)
        & means.utterance.isin(start.utterance.unique())
    ]
    long = [
        part.groupby("system")[list(METRICS)].mean().rename_axis(columns="metric").stack()
        for part in (start, rest)
    ]
    table = pd.DataFrame({"first_30_s": long[0], "rest": long[1]}).reset_index()
    table.loc[~table.metric.isin(SCORED), "rest"] = None
    return table


def neighbours(results: Results, metric: str) -> dict[str, float]:
    """Correlation of the tested difference between one block and the next, per recording."""
    out = {}
    for split, speed in results.blocks:
        a, b = (
            np.divide(*results.per_block(system, MAIN_LEVEL, split, speed, metric))
            for system in TESTED
        )
        out[f"split {split}, {speed} km/h"] = float(np.corrcoef((a - b)[:-1], (a - b)[1:])[0, 1])
    return out


def run_test(results: Results) -> dict:
    """The test on both scores: are both differences above their margins?"""
    pooled = {metric: results.difference(TESTED, metric) for metric in SCORED}
    p = {m: intervals.chance_below(e, design.MARGINS[m]) for m, e in pooled.items()}
    out = {}
    for metric, (adjusted, level) in intervals.holm_correct(p).items():
        e = pooled[metric]
        out[metric] = {
            "difference": e.value,
            "interval": e.bounds(),
            "margin": design.MARGINS[metric],
            "p": p[metric],
            "p_holm": adjusted,
            "holm_level": level,
            "lower_bound": float(np.percentile(e.draws, 100 * level)),
            "outcome": intervals.judge(adjusted, *e.bounds(), design.MARGINS[metric]),
        }
    return out


def verdict(scores: pd.DataFrame, means: pd.DataFrame, results: Results) -> dict:
    test = run_test(results)
    seeds = {
        seed: Results(over_seeds(scores[(scores.seed == seed) & (scores.level == MAIN_LEVEL)]))
        for seed in sorted(scores[scores.system.isin(TESTED)].seed.unique())
    }
    for metric, found in test.items():
        found["by_split"] = {
            str(s): results.difference(TESTED, metric, splits=[s]).value for s in SPLITS
        }
        found["by_seed"] = {
            str(s): r.difference(TESTED, metric).value for s, r in seeds.items()
        }  # fmt: skip
        signs = [*found["by_split"].values(), *found["by_seed"].values()]
        found["counts"] = found["outcome"] == "better by the margin" and min(signs) > 0
        found["correlation_of_neighbouring_blocks"] = neighbours(results, metric)
    share = near_floor(means).query("level == @MAIN_LEVEL and system == 'unprocessed'")
    share = share[share.split == "both"].set_index("speed").share
    kept = tuple(s for s in SPEEDS if share[s] <= design.TOO_MANY_NEAR_FLOOR)
    without = results.difference(TESTED, "pesq", speeds=kept)
    return {
        "question": "tuned-helmet beats tuned-public-wind by more than the margin on both scores",
        "holds": all(found["counts"] for found in test.values()),
        "draws": design.DRAWS,
        "test": test,
        "speeds_with_pesq_near_its_floor": [s for s in SPEEDS if s not in kept],
        "pesq_without_those_speeds": {"difference": without.value, "interval": without.bounds()},
        "redrawing_three_neighbours_at_once": run_test(Results(means, intervals.redraw_runs)),
    }


def pilot_means() -> pd.DataFrame:
    pilot = pd.read_csv(BENCHMARK / "pilot.csv.xz")
    means = pilot.groupby(["system", "speed", "snr_db"], as_index=False)[list(METRICS)].mean()
    return means


def all_tables() -> dict[str, pd.DataFrame | dict]:
    scores = load_scores()
    means = over_seeds(scores)
    results = Results(means)
    return {
        "by_speed.csv": by_speed(results),
        "speed_change.csv": speed_change(results),
        "differences.csv": differences(results),
        "near_floor.csv": near_floor(means),
        "seed_range.csv": seed_range(scores),
        "wrong_speed.csv": wrong_speed(scores),
        "loud_start.csv": loud_start(means),
        "pilot_means.csv": pilot_means(),
        "verdict.json": verdict(scores, means, results),
    }


def save_tables(folder: Path, tables: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name.endswith(".json"):
            text = json.dumps(table, indent=1) + "\n"
        else:
            text = table.to_csv(index=False, lineterminator="\n")
        (folder / name).write_bytes(text.encode())


def disagreements(tables: dict, folder: Path = BENCHMARK, tolerance: float = 1e-9) -> list[str]:
    """Tables that differ from the ones in ``folder``. The last digits depend on the BLAS."""
    out = []
    for name, table in tables.items():
        if name.endswith(".json"):
            table = pd.json_normalize(json.loads(json.dumps(table)))
            kept = pd.json_normalize(json.loads((folder / name).read_text("utf-8")))
        else:
            table = pd.read_csv(io.StringIO(table.to_csv(index=False)))
            kept = pd.read_csv(folder / name)
        try:
            pd.testing.assert_frame_equal(table, kept, check_exact=False, rtol=0, atol=tolerance)
        except AssertionError as difference:
            out.append(f"{name}: {difference}")
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ask.add_argument("--write", type=Path, metavar="FOLDER")
    folder = ask.parse_args().write
    tables = all_tables()
    if folder:
        save_tables(folder, tables)
    elif wrong := disagreements(tables):
        raise SystemExit("\n\n".join(wrong))
    else:
        print(f"{len(tables)} tables recomputed, all the same as in benchmark/")


if __name__ == "__main__":
    main()
