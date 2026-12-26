"""The four scores of an enhanced signal against its clean original, all at 16 kHz."""

import math

import numpy as np

from ..sound.wavio import RATE

# What a signal gets that cannot be scored: the bottom of each scale, not a gap in the table.
WORST = {"pesq": 1.04, "stoi": 0.0, "estoi": 0.0, "si_sdr_db": -50.0}


def scale_invariant_sdr(clean: np.ndarray, output: np.ndarray) -> float:
    """SI-SDR in dB (Le Roux et al., 2019), means removed."""
    clean, output = clean - clean.mean(), output - output.mean()
    target = np.dot(output, clean) / np.dot(clean, clean) * clean
    rest = output - target
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(10 * np.log10(np.dot(target, target) / np.dot(rest, rest)))


def grade(clean: np.ndarray, output: np.ndarray) -> tuple[dict[str, float], list[str]]:
    """The scores, and the names of those that failed and got the worst value instead.

    PESQ is wide-band (ITU-T P.862.2), ESTOI the extended STOI. PESQ is not symmetric and does
    not complain when the two signals are swapped, so the clean one always goes first.
    """
    from pesq import pesq
    from pystoi import stoi

    clean, output = (np.asarray(x, dtype=np.float64) for x in (clean, output))
    if clean.ndim != 1 or clean.shape != output.shape:
        raise ValueError(f"need two signals of equal length, got {clean.shape}, {output.shape}")
    how = {
        "pesq": lambda: pesq(RATE, clean, output, "wb"),
        "stoi": lambda: stoi(clean, output, RATE),
        "estoi": lambda: stoi(clean, output, RATE, extended=True),
        "si_sdr_db": lambda: scale_invariant_sdr(clean, output),
    }
    scores, failed = {}, []
    for name, measure in how.items():
        try:
            scores[name] = float(measure())
        except Exception:  # pesq raises its own classes, for instance when it finds no speech
            scores[name] = math.nan
        if not math.isfinite(scores[name]):
            scores[name] = WORST[name]
            failed.append(name)
    return scores, failed
