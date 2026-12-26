"""The 32 ms / 16 ms short-time spectrum, once in NumPy and once in torch.

Both use a square-root Hann window of 512 samples and a hop of 256. They differ at the edges:
the NumPy one starts its first frame at sample 0 and never looks ahead, the torch one centres
its frames with reflected edges, which is how GTCRN was trained.
"""

import numpy as np
import torch

SIZE = 512
HOP = 256
_WINDOW = np.sqrt(np.hanning(SIZE + 1)[:-1])
_TORCH_WINDOW = torch.hann_window(SIZE).pow(0.5)


def analyse(signal: np.ndarray) -> np.ndarray:
    """Complex spectra, one row per frame. The end is padded with zeros to a full frame."""
    count = 1 + max(0, -(-(len(signal) - SIZE) // HOP))
    padded = np.zeros(SIZE + HOP * (count - 1))
    padded[: len(signal)] = signal
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE)[::HOP]
    return np.fft.rfft(frames * _WINDOW, axis=1)


def resynthesise(spectra: np.ndarray, length: int) -> np.ndarray:
    pieces = np.fft.irfft(spectra, n=SIZE, axis=1) * _WINDOW
    signal = np.zeros(SIZE + HOP * (len(pieces) - 1))
    for i, piece in enumerate(pieces):
        signal[i * HOP : i * HOP + SIZE] += piece
    return signal[:length]


def analyse_batch(signals: torch.Tensor) -> torch.Tensor:
    """(batch, samples) to (batch, bins, frames, 2), the layout GTCRN works in."""
    spectra = torch.stft(signals, SIZE, HOP, SIZE, _TORCH_WINDOW, return_complex=True)
    return torch.view_as_real(spectra)


def resynthesise_batch(spectra: torch.Tensor, length: int) -> torch.Tensor:
    spectra = torch.view_as_complex(spectra.contiguous())
    return torch.istft(spectra, SIZE, HOP, SIZE, _TORCH_WINDOW, length=length)
