import numpy as np
import pytest
from made_up import babble, hiss, rumble
from scipy.signal import correlate

from ridespeech.enhancers import registry, rule_based
from ridespeech.judging.measures import scale_invariant_sdr
from ridespeech.sound.blend import blend_at_snr

RULES = [name for name in registry.RULES if name != "unprocessed"]


def gained(name: str, noise: np.ndarray, snr: float) -> float:
    speech = babble(noise.size / 16000)
    noisy = blend_at_snr(speech, noise, snr)
    output = registry.open_enhancer(name)(noisy)
    assert output.shape == noisy.shape
    return scale_invariant_sdr(speech, output) - scale_invariant_sdr(speech, noisy)


@pytest.fixture(params=registry.NEEDS)
def other(request):
    """Systems by other people, each skipped when its weights or its package are not there."""
    try:
        return registry.open_enhancer(request.param)
    except (FileNotFoundError, ModuleNotFoundError) as missing:
        pytest.skip(str(missing))


@pytest.mark.parametrize("name", RULES)
def test_rules_against_hiss_and_rumble(name):
    assert gained(name, hiss(64000), 0) > 4
    # The rumble lies on top of the lowest harmonics, so there is little to win.
    assert gained(name, rumble(4), 0) > 0.5


@pytest.mark.parametrize("name", RULES)
def test_rules_do_not_look_ahead(name):
    enhance = registry.RULES[name]
    noisy = blend_at_snr(babble(3), rumble(3), 5)
    other_end = np.append(noisy[:30000], hiss(noisy.size - 30000))
    first, second = enhance(noisy), enhance(other_end)
    np.testing.assert_array_equal(first[: 30000 - 512], second[: 30000 - 512])
    assert not np.array_equal(first[30000:], second[30000:])


def test_tracker_catches_up_with_louder_noise():
    power = hiss(3200, seed=1).reshape(400, 8) ** 2
    power[200:] *= 10
    tracker = rule_based.NoiseTracker(power)
    levels = np.array([tracker.update(frame).mean() for frame in power])
    step = 10 * np.log10(levels[350:].mean() / levels[150:200].mean())
    assert step == pytest.approx(10, abs=2)


def test_unprocessed_changes_nothing():
    signal = hiss(1000)
    np.testing.assert_array_equal(registry.open_enhancer("unprocessed")(signal), signal)


def test_other_systems_line_up_with_the_input(other):
    speech = babble(3, pitch=100, seed=100)
    output = other(speech + 1e-4 * hiss(speech.size))
    assert output.shape == speech.shape
    match = correlate(output, speech, "full", method="fft")
    # One sample at 16 kHz is left for the systems that run at 48.
    assert abs(int(np.argmax(match)) - (speech.size - 1)) <= 1


def test_other_systems_remove_hiss_and_keep_no_memory(other):
    speech = babble(3)
    noisy = blend_at_snr(speech, hiss(speech.size, seed=12), 5)
    output = other(noisy)
    assert scale_invariant_sdr(speech, output) > scale_invariant_sdr(speech, noisy) + 2
    np.testing.assert_array_equal(other(noisy), output)


def test_rnnoise_works_in_10_ms_frames():
    try:
        assert registry.open_enhancer("rnnoise").frame == 480
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


def test_rnnoise_folder_without_the_library(monkeypatch, tmp_path):
    (tmp_path / "rnnoise").mkdir()
    monkeypatch.setattr(registry, "DOWNLOADED", tmp_path)
    with pytest.raises(FileNotFoundError, match=r"needs a \.dll.*docs/data\.md"):
        registry.open_enhancer("rnnoise")


def test_a_name_nobody_knows():
    with pytest.raises(FileNotFoundError, match=r"no enhancer called wienr.*mmse-lsa"):
        registry.open_enhancer("wienr")


def test_missing_weights_say_where_they_belong(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "DOWNLOADED", tmp_path)
    with pytest.raises(FileNotFoundError, match=r"dtln needs .*docs/data\.md"):
        registry.open_enhancer("dtln")
