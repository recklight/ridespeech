"""Where a training batch comes from."""

import functools
from collections.abc import Sequence

import numpy as np
import torch

from ..sound.blend import factor_for_snr
from ..sound.loudness import set_level
from ..sound.wavio import RATE, change_rate, load_mono
from .recipe import STUDY_SEED, Recipe

# Riding speed as wind speed in m/s. The generator stops at 18, so 80 km/h gets its 18 m/s wind.
AIRFLOW = {40: 11.1, 60: 16.7, 80: 22.2}


class Recordings(Sequence):
    """Audio files that are only read when an example asks for one."""

    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        signal = load_mono(self.paths[i])
        if not np.any(signal):
            raise ValueError(f"{self.paths[i].name} is silent")
        return signal


def study_streams(split: int, seed: int, speed: int | None = None) -> list[np.random.Generator]:
    """The random streams of my models: one for speech, level and SNR, one for the noise.

    The speech stream does not depend on the kind of noise. So the in-helmet and the
    public-wind model with the same split and seed saw the same speech at the same levels and
    SNRs, and only the noise differed. The per-speed models have streams of their own.
    """
    key = [STUDY_SEED, split - 1, seed] + ([speed] if speed else [])
    return [np.random.default_rng(s) for s in np.random.SeedSequence(key).spawn(2)]


class Mixer:
    """Draws training examples: speech, its level, an SNR and a stretch of noise.

    ``noises`` are the recordings to cut from. Each is equally likely, whatever its length,
    unless ``shares`` says otherwise. ``labels`` go along with the noise for the model that is
    told the speed.
    """

    def __init__(self, speech, noises, streams, recipe: Recipe, shares=None, labels=None):
        self.speech, self.noises, self.recipe = speech, noises, recipe
        self.shares, self.labels = shares, labels or [0] * len(noises)
        self.for_speech, self.for_noise = streams
        self.length = round(recipe.seconds * RATE)

    def _stretch(self, signal, stream):
        if signal.size == self.length:
            return signal
        begin = int(stream.integers(0, signal.size - self.length + 1))
        return signal[begin : begin + self.length]

    def draw_speech(self) -> tuple[np.ndarray, float]:
        """Speech at a random level, and the SNR it should get.

        The level is that of the whole utterance, set before it is cut or padded.
        """
        stream = self.for_speech
        which = int(stream.integers(len(self.speech)))
        level = stream.uniform(*self.recipe.speech_dbfs)
        speech = set_level(np.asarray(self.speech[which], dtype=np.float64), level)
        if speech.size < self.length:
            speech = np.pad(speech, (0, self.length - speech.size))
        return self._stretch(speech, stream), stream.uniform(*self.recipe.snr)

    def draw_noise(self) -> tuple[np.ndarray, int]:
        stream, count = self.for_noise, len(self.noises)
        if self.shares is not None:
            which = int(stream.choice(count, p=self.shares))
        else:
            which = int(stream.integers(count)) if count > 1 else 0
        return self._stretch(self.noises[which], stream), self.labels[which]

    def draw_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Clean speech, the same with noise, and the label of each noise."""
        clean, noisy, labels = [], [], []
        for _ in range(self.recipe.batch):
            speech, snr = self.draw_speech()
            noise, label = self.draw_noise()
            clean.append(speech)
            noisy.append(speech + factor_for_snr(speech, noise, snr) * noise)
            labels.append(label)
        clean, noisy = (torch.tensor(np.array(x), dtype=torch.float32) for x in (clean, noisy))
        return clean, noisy, torch.tensor(labels)


@functools.cache
def generated_wind(speed: int, seconds: int = 300) -> np.ndarray:
    """Steady wind of one riding speed from the SC-Wind-Noise-Generator. Needs ``spectrum``."""
    from ..vendored.wind_generator import WindNoiseGenerator

    generator = WindNoiseGenerator(
        fs=48000,
        duration=seconds,
        generate=False,
        wind_profile=np.array([AIRFLOW[speed]]),
        gustiness=1,
        short_term_var=True,
        start_seed=STUDY_SEED + 21 + speed,
    )
    return change_rate(generator.generate_wind_noise()[0], 48000, RATE)
