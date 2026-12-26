"""Three classic enhancers without any training.

They share the noise tracker of Gerkmann and Hendriks (IEEE TASLP 20(4), 2012) and differ in
how much of each frequency they keep. Every frame depends only on itself and on earlier ones,
so the delay is the 32 ms frame.
"""

import numpy as np
from scipy.special import exp1

from ..sound import stft

TINY = 1e-20
SMOOTHING = 0.98  # weight of the previous frame in the speech-to-noise estimate
LOWEST_GAIN = 10 ** (-25 / 20)
LOWEST_SNR = 10 ** (-25 / 10)
SPEECH_SNR = 10 ** (15 / 10)  # what the tracker assumes where there is speech


class NoiseTracker:
    """Noise power per frequency, updated by how unlikely speech is in the new frame.

    It starts from the mean of the first five frames. Speech that is already there in those
    first 96 ms gets mistaken for noise.
    """

    def __init__(self, power: np.ndarray):
        self.noise = power[:5].mean(axis=0)
        self.usual_speech = np.full(power.shape[1], 0.5)

    def update(self, power: np.ndarray) -> np.ndarray:
        ratio = power / np.maximum(self.noise, TINY)
        evidence = np.exp(-ratio * SPEECH_SNR / (1 + SPEECH_SNR))
        speech = 1 / (1 + (1 + SPEECH_SNR) * evidence)
        self.usual_speech = 0.9 * self.usual_speech + (1 - 0.9) * speech
        # Without this cap a long loud stretch would freeze the estimate for good.
        speech = np.where(self.usual_speech > 0.99, np.minimum(speech, 0.99), speech)
        self.noise = 0.8 * self.noise + (1 - 0.8) * ((1 - speech) * power + speech * self.noise)
        return self.noise


class SmoothedGain:
    """A gain curve fed with the decision-directed SNR (Ephraim and Malah, 1984)."""

    def __init__(self, curve):
        self.curve = curve
        self.last_speech = 0.0

    def __call__(self, power: np.ndarray, noise: np.ndarray) -> np.ndarray:
        noise = np.maximum(noise, TINY)
        ratio = power / noise
        fresh = np.maximum(ratio - 1, 0)
        snr = SMOOTHING * self.last_speech / noise + (1 - SMOOTHING) * fresh
        gain = np.maximum(self.curve(np.maximum(snr, LOWEST_SNR), ratio), LOWEST_GAIN)
        self.last_speech = gain**2 * power
        return gain


def _process(signal: np.ndarray, gain) -> np.ndarray:
    spectra = stft.analyse(np.asarray(signal, dtype=np.float64))
    power = np.abs(spectra) ** 2
    tracker = NoiseTracker(power)
    for i, frame in enumerate(power):
        spectra[i] *= gain(frame, tracker.update(frame))
    return stft.resynthesise(spectra, len(signal))


def subtract_noise(signal: np.ndarray) -> np.ndarray:
    """Power subtraction, twice the noise with a floor (Berouti et al., ICASSP 1979)."""

    def subtract(power, noise):
        kept = np.maximum(power - 2.0 * noise, 0.02 * power)
        return np.sqrt(kept / np.maximum(power, TINY))

    return _process(signal, subtract)


def wiener(signal: np.ndarray) -> np.ndarray:
    """Wiener gain (Scalart and Vieira Filho, ICASSP 1996)."""
    return _process(signal, SmoothedGain(lambda snr, ratio: snr / (1 + snr)))


def log_amplitude(signal: np.ndarray) -> np.ndarray:
    """MMSE log-spectral amplitude, LSA (Ephraim and Malah, IEEE TASSP 33(2), 1985)."""

    def curve(snr, ratio):
        share = snr / (1 + snr)
        return share * np.exp(0.5 * exp1(np.clip(share * ratio, 1e-10, 500.0)))

    return _process(signal, SmoothedGain(curve))
