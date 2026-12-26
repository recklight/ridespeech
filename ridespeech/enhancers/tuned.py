"""GTCRN with any set of weights: the published ones, my 32, or your own."""

from pathlib import Path

import numpy as np
import torch

from ..adapt.speed_input import SPEEDS, SpeedAwareGTCRN
from ..sound import stft
from ..vendored.gtcrn import GTCRN


def restore(path: str | Path) -> torch.nn.Module:
    """The model for a weights file. Which of the two kinds it is shows in the tensor names."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in state:  # the authors' checkpoints also carry the optimiser
        state = state["model"]
    network = SpeedAwareGTCRN(GTCRN()) if "scale1" in state else GTCRN()
    network.load_state_dict(state)
    return network.eval()


def as_enhancer(network: torch.nn.Module, speed: int | None = None):
    """Wrap a model as an enhancer. The delay is its 32 ms window."""
    told = ()
    if isinstance(network, SpeedAwareGTCRN):
        if speed not in SPEEDS:
            raise ValueError(f"this model has to be told the speed, one of {SPEEDS} km/h")
        told = (torch.tensor([SPEEDS.index(speed)]),)

    def enhance(signal: np.ndarray) -> np.ndarray:
        batch = torch.tensor(np.asarray(signal)[None, :], dtype=torch.float32)
        with torch.no_grad():
            spectra = network(stft.analyse_batch(batch), *told)
        return stft.resynthesise_batch(spectra, len(signal))[0].numpy().astype(np.float64)

    return enhance
