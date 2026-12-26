"""Three systems by other people that are not a GTCRN. docs/data.md says where to get them."""

import ctypes
import warnings
from pathlib import Path

import numpy as np

from ..sound.wavio import RATE, change_rate

STUDIO_RATE = 48000  # what RNNoise and DeepFilterNet3 work at
LIBRARY_SUFFIXES = (".dll", ".so", ".dylib")


class DTLN:
    """DTLN from its two ONNX files, block by block as in the authors' own example.

    Blocks of 512 samples every 128. The output comes 384 samples (24 ms) late.
    """

    BLOCK, STEP = 512, 128

    def __init__(self, folder: Path):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.stages = [
            onnxruntime.InferenceSession(
                str(folder / name), options, providers=["CPUExecutionProvider"]
            )
            for name in ("model_1.onnx", "model_2.onnx")
        ]

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        late = self.BLOCK - self.STEP
        padded = np.zeros(len(signal) + late + self.BLOCK, np.float32)
        padded[: len(signal)] = signal
        heard, spoken = np.zeros((2, self.BLOCK), np.float32)
        result = np.zeros_like(padded)
        ports, memory = [], []
        for stage in self.stages:
            data, state = stage.get_inputs()
            ports.append((data.name, state.name))
            shape = [size if isinstance(size, int) else 1 for size in state.shape]
            memory.append(np.zeros(shape, np.float32))

        def infer(k, block):
            block = block.reshape(1, 1, -1).astype(np.float32)
            feed = dict(zip(ports[k], (block, memory[k]), strict=True))
            out, memory[k] = self.stages[k].run(None, feed)
            return out

        for begin in range(0, self.STEP * ((len(padded) - late) // self.STEP), self.STEP):
            heard = np.append(heard[self.STEP :], padded[begin : begin + self.STEP])
            spectrum = np.fft.rfft(heard)
            size = np.abs(spectrum).reshape(1, 1, -1).astype(np.float32)
            kept = size * infer(0, size) * np.exp(1j * np.angle(spectrum))
            spoken = np.append(spoken[self.STEP :], np.zeros(self.STEP, np.float32))
            spoken += np.squeeze(infer(1, np.fft.irfft(kept)))
            result[begin : begin + self.STEP] = spoken[: self.STEP]
        return result[late : late + len(signal)].astype(np.float64)


class DeepFilterAt48k:
    """DeepFilterNet3 through the authors' ``deepfilternet`` package, at 48 kHz.

    ``pad=True`` takes out the model's own delay.
    """

    def __init__(self, folder: Path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            from df.enhance import enhance, init_df
        self.run = enhance
        # Without log_file=None the package writes a log into the working directory.
        self.model, self.state, _ = init_df(str(folder), log_file=None, log_level="WARNING")
        self.model.eval()

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        import torch

        wide = change_rate(signal, RATE, STUDIO_RATE)
        batch = torch.from_numpy(wide.astype(np.float32))[None, :]
        with torch.no_grad():
            clean = self.run(self.model, self.state, batch, pad=True)[0].numpy()[: len(wide)]
        return change_rate(clean, STUDIO_RATE, RATE)[: len(signal)]


class CompiledRNNoise:
    """RNNoise as a compiled library, 10 ms frames at 48 kHz.

    The output lags by two frames less one sample: 959 is where the cross-correlation with
    clean voiced input peaks. A fresh state for every call keeps the calls independent.
    """

    LATE = 959
    FULL_SCALE = 32768.0  # the library expects samples on the 16-bit scale

    def __init__(self, folder: Path):
        library = next((p for p in sorted(folder.iterdir()) if p.suffix in LIBRARY_SUFFIXES), None)
        if library is None:
            raise FileNotFoundError(
                f"rnnoise needs a {', '.join(LIBRARY_SUFFIXES)} file in {folder}, see docs/data.md"
            )
        self.library = ctypes.CDLL(str(library.resolve()))
        floats = ctypes.POINTER(ctypes.c_float)
        self.library.rnnoise_create.restype = ctypes.c_void_p
        self.library.rnnoise_create.argtypes = [ctypes.c_void_p]
        self.library.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        self.library.rnnoise_process_frame.restype = ctypes.c_float
        self.library.rnnoise_process_frame.argtypes = [ctypes.c_void_p, floats, floats]
        self.frame = self.library.rnnoise_get_frame_size()

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        wide = change_rate(signal, RATE, STUDIO_RATE)
        count = -(-(len(wide) + self.LATE) // self.frame)
        frames = np.zeros((count, self.frame), np.float32)
        frames.reshape(-1)[: len(wide)] = wide.astype(np.float32) * self.FULL_SCALE
        clean = np.empty_like(frames)
        floats = ctypes.POINTER(ctypes.c_float)
        state = self.library.rnnoise_create(None)
        try:
            for source, target in zip(frames, clean, strict=True):
                self.library.rnnoise_process_frame(
                    state, target.ctypes.data_as(floats), source.ctypes.data_as(floats)
                )
        finally:
            self.library.rnnoise_destroy(state)
        clean = clean.reshape(-1).astype(np.float64) / self.FULL_SCALE
        aligned = clean[self.LATE : self.LATE + len(wide)]
        return change_rate(aligned, STUDIO_RATE, RATE)[: len(signal)]
