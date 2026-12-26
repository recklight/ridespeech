import numpy as np
import pytest
import torch
from made_up import babble, hiss, rumble

from ridespeech.adapt import recipe, sampling, training
from ridespeech.adapt.speed_input import SpeedAwareGTCRN
from ridespeech.sound.stft import analyse_batch
from ridespeech.vendored.gtcrn import GTCRN

SMALL = recipe.Recipe(steps=2, batch=2)
SPEECH = [babble(seconds, seed=i) for i, seconds in enumerate((2, 3, 5))]


def fresh(kind=GTCRN) -> torch.nn.Module:
    torch.manual_seed(0)
    return kind().eval() if kind is GTCRN else kind(GTCRN()).eval()


def test_speed_input_starts_without_effect():
    plain, told = fresh(), fresh(SpeedAwareGTCRN)
    spectra = analyse_batch(torch.tensor(hiss(32000).reshape(2, -1) / 10, dtype=torch.float32))
    with torch.no_grad():
        torch.testing.assert_close(plain(spectra), told(spectra, torch.tensor([0, 2])))
        told.scale1[1] += 0.5
        slow, fast = (told(spectra, torch.tensor([i, i])) for i in (0, 1))
    assert not torch.allclose(slow, fast)
    count = [sum(p.numel() for p in net.parameters()) for net in (plain, told)]
    assert count[1] - count[0] == 6336


def test_batch_keeps_to_the_recipe():
    asked = recipe.Recipe(batch=8)
    mixer = sampling.Mixer(SPEECH, [rumble(6)], sampling.study_streams(1, 1), asked)
    clean, noisy, labels = mixer.draw_batch()
    assert clean.shape == noisy.shape == (8, 48000) and labels.tolist() == [0] * 8
    power = [(x.double() ** 2).mean(1) for x in (clean, noisy - clean)]
    snr = 10 * torch.log10(power[0] / power[1])
    assert snr.min() > -5.1 and snr.max() < 15.1 and snr.std() > 1


def test_same_split_and_seed_means_same_speech():
    """Only the noise may differ between tuned-helmet and tuned-public-wind."""

    def draw(noises, *key):
        return sampling.Mixer(SPEECH, noises, sampling.study_streams(*key), SMALL).draw_batch()

    helmet, public = draw([rumble(6, 1), rumble(6, 2)], 1, 1), draw([hiss(48000)], 1, 1)
    torch.testing.assert_close(helmet[0], public[0], rtol=0, atol=0)
    assert not torch.allclose(helmet[1], public[1])
    torch.testing.assert_close(draw([rumble(6, 1), rumble(6, 2)], 1, 1)[1], helmet[1])
    for key in [(2, 1), (1, 2), (1, 1, 60)]:
        assert not torch.allclose(draw([hiss(48000)], *key)[0], public[0])


def test_labels_and_shares_follow_the_noise():
    flat = [np.full(48000, 0.1), np.full(48000, -0.1)]
    streams = sampling.study_streams(1, 1)
    mixer = sampling.Mixer(SPEECH, flat, streams, SMALL, shares=[0, 1], labels=[0, 2])
    clean, noisy, labels = mixer.draw_batch()
    assert labels.tolist() == [2, 2]
    assert ((noisy - clean).mean(1) < 0).all()


@pytest.mark.parametrize("kind", [GTCRN, SpeedAwareGTCRN])
def test_training_moves_every_kind_of_model(kind):
    network, losses = fresh(kind), []
    before = {k: v.clone() for k, v in network.state_dict().items()}
    mixer = sampling.Mixer(SPEECH, [rumble(6)], sampling.study_streams(1, 1), SMALL)
    training.tune(network, mixer, SMALL, lambda step, loss: losses.append(loss))
    assert len(losses) == 2 and np.isfinite(losses).all()
    after = network.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    if kind is SpeedAwareGTCRN:
        assert not torch.equal(after["scale1"][0], before["scale1"][0])
        torch.testing.assert_close(after["scale1"][1:], before["scale1"][1:])  # never drawn


def test_training_stops_at_a_broken_loss():
    broken = sampling.Mixer(SPEECH, [np.full(48000, np.nan)], sampling.study_streams(1, 1), SMALL)
    with pytest.raises(FloatingPointError, match="step 1"):
        training.tune(fresh(), broken, SMALL)


def test_generated_wind():
    pytest.importorskip("spectrum")
    slow, fast = (sampling.generated_wind(speed, seconds=5) for speed in (40, 80))
    assert slow.size == fast.size == 80000
    assert not np.array_equal(slow, fast)
