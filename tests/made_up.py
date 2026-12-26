"""Signals for the tests: something with the rhythm and pitch of speech, and a low rumble."""

import numpy as np
from scipy.signal import lfilter

RATE = 16000


def babble(seconds: float, pitch: float = 140, seed: int = 0) -> np.ndarray:
    """A buzz with 24 harmonics, on for 0.3 s and off for 0.2 s, silent for the first 0.2 s."""
    t = np.arange(round(seconds * RATE)) / RATE
    turns = np.cumsum(pitch * (1 + 0.1 * np.sin(4.4 * t))) / RATE
    starts = np.random.default_rng(seed).random(24)
    buzz = sum(np.sin(2 * np.pi * (n * turns + starts[n - 1])) / n for n in range(1, 25))
    on = (t % 0.5 < 0.3) & (t >= 0.2)
    return 0.1 * buzz * np.convolve(on, np.hanning(321) / 160, mode="same")


def rumble(seconds: float, seed: int = 1) -> np.ndarray:
    """Noise that falls off above about 900 Hz and swells slowly."""
    white = np.random.default_rng(seed).normal(size=round(seconds * RATE))
    low = lfilter([0.09], [1, -1.4, 0.49], white)
    return low * (1 + 0.2 * np.sin(1.9 * np.arange(low.size) / RATE))


def hiss(count: int, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=count)
