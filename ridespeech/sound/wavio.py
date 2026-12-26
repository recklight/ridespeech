"""Audio files in and out."""

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000


def change_rate(signal: np.ndarray, old: int, new: int) -> np.ndarray:
    common = math.gcd(old, new)
    return resample_poly(np.asarray(signal, dtype=np.float64), new // common, old // common)


def load_mono(path: str | Path) -> np.ndarray:
    """The first channel at 16 kHz.

    I take one channel instead of averaging: both channels of my recordings carry the same
    signal, and with two microphones an average would filter the wind.
    """
    channels, rate = sf.read(str(path), dtype="float64", always_2d=True)
    return change_rate(channels[:, 0], rate, RATE)


def write_mono(path: str | Path, signal: np.ndarray) -> None:
    """32-bit float, so an output above full scale is not clipped."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(signal, dtype=np.float32), RATE, subtype="FLOAT")


def find_audio(folder: str | Path) -> list[Path]:
    found = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in {".wav", ".flac"})
    if not found:
        raise FileNotFoundError(f"no .wav or .flac files under {folder}")
    return found
