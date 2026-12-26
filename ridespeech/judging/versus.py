"""Enhancers against each other on your own speech and noise."""

import numpy as np
import pandas as pd

from ..sound.blend import blend_at_snr, excerpt
from ..sound.loudness import SPEECH_LEVEL, set_level
from ..sound.wavio import RATE, find_audio, load_mono
from .measures import grade


def score_folders(speech, noise, enhancers: dict, snrs=(0, 5, 10), count=20, seed=1):
    """One row per utterance, SNR and enhancer.

    The SNR is set for every utterance on its own. The study gave a whole recording one gain
    instead, so these scores do not belong next to the ones in benchmark/.
    """
    stream = np.random.default_rng(seed)
    utterances, noises = find_audio(speech), find_audio(noise)
    if count < len(utterances):
        some = stream.choice(len(utterances), count, replace=False)
        utterances = [utterances[i] for i in sorted(some)]
    rows = []
    for path in utterances:
        try:
            clean = set_level(load_mono(path), SPEECH_LEVEL)
        except ValueError as problem:
            raise ValueError(f"{path.name}: {problem}") from problem
        wind_path = noises[int(stream.integers(len(noises)))]
        wind = load_mono(wind_path)
        # Short noise shortens the utterance.
        length = min(clean.size, wind.size)
        begin = int(stream.integers(0, wind.size - length + 1))
        clean, wind = clean[:length], excerpt(wind, begin, length)
        for snr in snrs:
            try:
                noisy = blend_at_snr(clean, wind, snr)
            except ValueError as problem:
                raise ValueError(f"{path.name} with {wind_path.name}: {problem}") from problem
            for name, enhance in enhancers.items():
                scores, failed = grade(clean, enhance(noisy))
                about = {"speech": path.name, "noise": wind_path.name, "seconds": length / RATE}
                rows.append(about | {"snr": snr, "system": name} | scores)
                rows[-1]["failed"] = " ".join(failed)
    return pd.DataFrame(rows)
