import hashlib

import numpy as np
import pandas as pd
import pytest
import torch
from made_up import babble

from ridespeech.adapt.recipe import CHOICES
from ridespeech.adapt.speed_input import SPEEDS, SpeedAwareGTCRN
from ridespeech.enhancers import registry, tuned

INDEX = pd.read_csv(registry.WEIGHTS / "index.csv", dtype=str, keep_default_na=False)


def test_index_lists_exactly_the_files_that_are_there():
    assert set(INDEX.file) == {p.name for p in registry.WEIGHTS.glob("*.pt")}
    for row in INDEX.itertuples():
        content = (registry.WEIGHTS / row.file).read_bytes()
        assert hashlib.sha256(content).hexdigest() == row.sha256, row.file


def test_names_say_what_the_index_says():
    expected = []
    for system, choice in CHOICES.items():
        for split in (1, 2):
            for seed in choice.seeds:
                stem = f"{system}_split{split}_seed{seed}"
                each = system == "tuned-helmet-per-speed"
                ends = [f"_{speed}kmh" for speed in SPEEDS] if each else [""]
                expected += [(f"{stem}{end}.pt", str(choice.steps)) for end in ends]
    assert sorted(zip(INDEX.file, INDEX.steps, strict=True)) == sorted(expected)
    assert INDEX.started_from.str.contains("GTCRN, DNS3 weights").all()


@pytest.mark.parametrize("name", INDEX.file.str.removesuffix(".pt"))
def test_every_model_runs(name):
    network = tuned.restore(registry.WEIGHTS / f"{name}.pt")
    told = isinstance(network, SpeedAwareGTCRN)
    assert told == name.startswith("tuned-helmet-with-speed")
    signal = babble(0.5)
    output = registry.open_enhancer(name, 60 if told else None)(signal)
    assert output.shape == signal.shape and np.isfinite(output).all()


def test_the_speed_makes_a_difference():
    name = "tuned-helmet-with-speed_split1_seed1"
    slow, fast = (registry.open_enhancer(name, speed)(babble(1)) for speed in (40, 80))
    assert not np.allclose(slow, fast)
    with pytest.raises(ValueError, match="told the speed"):
        registry.open_enhancer(name)


def test_tuned_models_do_not_look_ahead():
    enhance = registry.open_enhancer("tuned-helmet_split1_seed1")
    torch.manual_seed(5)
    first = (torch.randn(32000) / 10).double().numpy()
    second = np.append(first[:16000], first[:16000])
    results = [enhance(x)[: 16000 - 512] for x in (first, second)]
    np.testing.assert_allclose(*results, atol=1e-6)
