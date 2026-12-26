"""Levels in dB: of a signal, of speech against noise, and of the wind at each riding speed."""

import numpy as np

SPEECH_LEVEL = -25.0  # dBFS, RMS over the whole utterance with its pauses

# Mean power of my two recordings per speed (km/h), in dBFS at 16 kHz.
WIND_LEVEL = {40: -19.09872428635321, 60: -14.999146071339275, 80: -11.409845434280609}


def set_level(signal: np.ndarray, dbfs: float) -> np.ndarray:
    rms = np.sqrt(np.mean(np.square(signal)))
    if not rms > 0:
        raise ValueError("the signal is silent, it has no level to set")
    return signal * (10 ** (dbfs / 20) / rms)


def measured_snr(speech: np.ndarray, noise: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(speech**2) / np.mean(noise**2)))


def snr_while_talking(speech: np.ndarray, noise: np.ndarray) -> float:
    """SNR over the 20 ms frames in which the speech is within 40 dB of its loudest frame."""
    count = speech.size // 320
    speech, noise = (x[: count * 320].reshape(count, 320) for x in (speech, noise))
    energy = np.sum(speech**2, axis=1)
    talking = energy >= energy.max() * 10 ** (-40 / 10)
    return float(10 * np.log10(np.sum(speech[talking] ** 2) / np.sum(noise[talking] ** 2)))


def wind_gain(speed: int, snr_at_40: float, rise: float = 1.0) -> float:
    """Gain in dB for a recording, from an assumed SNR at 40 km/h.

    Speech stays at SPEECH_LEVEL and the wind grows with speed as it did in the recordings, so
    with ``rise`` 1 every speed gets the same gain. A larger ``rise`` stretches the growth: the
    recorder clipped at 80 km/h and may have had an automatic gain, so the true growth may be
    larger than what I measured.
    """
    growth = WIND_LEVEL[speed] - WIND_LEVEL[40]
    return gain_to_snr(speed, snr_at_40 - rise * growth)


def gain_to_snr(speed: int, snr: float) -> float:
    """Gain in dB that puts the average recording of a speed at ``snr`` against the speech."""
    return SPEECH_LEVEL - snr - WIND_LEVEL[speed]
