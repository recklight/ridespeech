"""Every enhancer by name."""

from pathlib import Path

import numpy as np

from . import rule_based

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
DOWNLOADED = WEIGHTS / "published"  # other people's weights go here, see docs/data.md

RULES = {
    "unprocessed": lambda signal: np.asarray(signal, dtype=np.float64),
    "spectral-subtraction": rule_based.subtract_noise,
    "wiener": rule_based.wiener,
    "mmse-lsa": rule_based.log_amplitude,
}
# name: what has to be there before the system can start
NEEDS = {
    "gtcrn-dns3": "gtcrn/model_trained_on_dns3.tar",
    "gtcrn-vctk": "gtcrn/model_trained_on_vctk.tar",
    "dtln": "dtln/model_1.onnx",
    "deepfilternet3": "deepfilternet3/config.ini",
    "rnnoise": "rnnoise",
}


def downloaded(name: str) -> Path:
    place = DOWNLOADED / NEEDS[name]
    if not place.exists():
        raise FileNotFoundError(f"{name} needs {place}, docs/data.md says where to get it")
    return place


def open_enhancer(name: str, speed: int | None = None):
    """The enhancer called ``name``, which may also be the path of a .pt file.

    ``speed`` in km/h only matters to the models that have to be told it.
    """
    if name in RULES:
        return RULES[name]
    from . import published as others
    from . import tuned

    if name in ("gtcrn-dns3", "gtcrn-vctk"):
        return tuned.as_enhancer(tuned.restore(downloaded(name)))
    if name == "dtln":
        return others.DTLN(downloaded(name).parent)
    if name == "deepfilternet3":
        return others.DeepFilterAt48k(downloaded(name).parent)
    if name == "rnnoise":
        return others.CompiledRNNoise(downloaded(name))
    file = Path(name) if name.endswith(".pt") else WEIGHTS / f"{name}.pt"
    if not file.is_file():
        raise FileNotFoundError(
            f"no enhancer called {name}. There are {', '.join([*RULES, *NEEDS])}, "
            f"the models in {WEIGHTS} and any .pt file written by adapt"
        )
    return tuned.as_enhancer(tuned.restore(file), speed)
