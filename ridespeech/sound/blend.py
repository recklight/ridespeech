"""Speech plus noise. Nothing is normalised or clipped afterwards."""

import numpy as np


def excerpt(noise: np.ndarray, begin: int, length: int) -> np.ndarray:
    """``length`` samples from ``begin``, never looped: a loop would repeat the same gust."""
    if begin < 0 or begin + length > noise.size:
        raise ValueError(f"samples {begin} to {begin + length} of a noise with {noise.size}")
    return noise[begin : begin + length]


def factor_for_snr(speech: np.ndarray, noise: np.ndarray, snr: float) -> float:
    """What to multiply ``noise`` by. The tiny floor keeps digital silence from dividing by 0."""
    speech_power, noise_power = (max(np.mean(x**2), 1e-24) for x in (speech, noise))
    return float(np.sqrt(speech_power / (noise_power * 10 ** (snr / 10))))


def blend_at_snr(speech: np.ndarray, noise: np.ndarray, snr: float) -> np.ndarray:
    if speech.shape != noise.shape:
        raise ValueError(f"speech has shape {speech.shape}, noise {noise.shape}")
    if not (np.any(speech) and np.any(noise)):
        raise ValueError("speech or noise is silent, there is no SNR to set")
    return speech + noise * factor_for_snr(speech, noise, snr)


def blend_at_gain(speech: np.ndarray, noise: np.ndarray, gain: float) -> np.ndarray:
    """One gain in dB for a whole recording keeps its gusts as they were."""
    return speech + noise * 10 ** (gain / 20)
