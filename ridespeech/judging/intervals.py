"""Intervals from redrawing 10 s blocks of noise, and the test built on them.

All utterances mixed with one block share its gusts, so the block is what gets redrawn, within
each test recording. The draws are the same for every system, which keeps differences paired.
They say nothing about another ride or another helmet: there are two recordings per speed.
"""

from dataclasses import dataclass

import numpy as np

from .design import ALPHA, DRAW_SEED, DRAWS, RUN_LENGTH, RUN_SEED


@dataclass(frozen=True)
class Estimate:
    value: float
    draws: np.ndarray

    def __sub__(self, other: "Estimate") -> "Estimate":
        return Estimate(self.value - other.value, self.draws - other.draws)

    def bounds(self) -> tuple[float, float]:
        low, high = np.percentile(self.draws, [2.5, 97.5])
        return float(low), float(high)


def average(estimates: list[Estimate]) -> Estimate:
    return Estimate(
        float(np.mean([e.value for e in estimates])), np.mean([e.draws for e in estimates], axis=0)
    )


def _tally(drawn: np.ndarray, count: int) -> np.ndarray:
    """How often each block came up, one row per draw."""
    return np.array([np.bincount(row, minlength=count) for row in drawn], dtype=float)


def redraw(blocks: dict, seed: int = DRAW_SEED) -> dict:
    """``blocks`` gives the number of blocks of every test recording, in a fixed order."""
    stream = np.random.default_rng(seed)
    return {k: _tally(stream.integers(0, n, (DRAWS, n)), n) for k, n in blocks.items()}


def redraw_runs(blocks: dict, seed: int = RUN_SEED, length: int = RUN_LENGTH) -> dict:
    """Runs of neighbouring blocks instead of single ones, wrapping around at the end."""
    stream = np.random.default_rng(seed)
    out = {}
    for key, n in blocks.items():
        first = stream.integers(0, n, (DRAWS, -(-n // length)))
        runs = first[:, :, None] + np.arange(length)
        out[key] = _tally(runs.reshape(DRAWS, -1)[:, :n] % n, n)
    return out


def chance_below(estimate: Estimate, margin: float) -> float:
    """p-value for "better by more than the margin": the share of draws that are not."""
    return float((1 + np.sum(estimate.draws <= margin)) / (1 + estimate.draws.size))


def holm_correct(p: dict) -> dict:
    """Holm's correction: for each key the adjusted p and the level its own p was held to."""
    out, so_far = {}, 0.0
    for rank, key in enumerate(sorted(p, key=p.get)):
        left = len(p) - rank
        so_far = max(so_far, min(1.0, left * p[key]))
        out[key] = (so_far, ALPHA / left)
    return out


def judge(adjusted_p: float, low: float, high: float, margin: float) -> str:
    """In this order. Only the first outcome is a test, the others describe the interval."""
    if adjusted_p < ALPHA:
        return "better by the margin"
    if high < -margin:
        return "worse by the margin"
    if -margin < low and high < margin:
        return "no meaningful difference"
    return "inconclusive"
