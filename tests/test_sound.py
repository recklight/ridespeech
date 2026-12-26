import numpy as np
import pytest
import soundfile as sf
import torch
from made_up import RATE, babble, hiss, rumble

from ridespeech.sound import blend, loudness, stft, wavio


def test_there_and_back_through_the_spectrum():
    signal = hiss(8000)
    inner = slice(stft.HOP, -stft.HOP)  # at the very edges only one window overlaps
    back = stft.resynthesise(stft.analyse(signal), signal.size)
    np.testing.assert_allclose(back[inner], signal[inner], atol=1e-10)
    batch = torch.tensor(signal[None], dtype=torch.float32)
    back = stft.resynthesise_batch(stft.analyse_batch(batch), signal.size)
    assert back.shape == batch.shape
    torch.testing.assert_close(back[:, inner], batch[:, inner], atol=1e-5, rtol=0)


def test_reading_takes_the_left_channel_and_16_khz(tmp_path):
    left = 0.1 * np.repeat(rumble(2), 3)
    sf.write(tmp_path / "field.wav", np.column_stack([left, 0 * left]), 48000, subtype="FLOAT")
    signal = wavio.load_mono(tmp_path / "field.wav")
    assert signal.size == 2 * RATE
    assert np.corrcoef(signal, rumble(2))[0, 1] > 0.99


def test_writing_does_not_clip(tmp_path):
    wavio.write_mono(tmp_path / "new folder" / "loud.wav", np.array([0.5, -1.75]))
    np.testing.assert_array_equal(wavio.load_mono(tmp_path / "new folder/loud.wav"), [0.5, -1.75])


def test_a_folder_without_audio(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing to hear", "utf-8")
    with pytest.raises(FileNotFoundError, match=r"no \.wav or \.flac"):
        wavio.find_audio(tmp_path)


@pytest.mark.parametrize("snr", [-5.0, 0.0, 12.5])
def test_mixture_has_the_snr_asked_for(snr):
    speech, noise = babble(2), rumble(2)
    rest = blend.blend_at_snr(speech, noise, snr) - speech
    assert loudness.measured_snr(speech, rest) == pytest.approx(snr)
    assert np.corrcoef(rest, noise)[0, 1] == pytest.approx(1)


def test_mixtures_that_make_no_sense():
    with pytest.raises(ValueError, match="shape"):
        blend.blend_at_snr(babble(1), rumble(2), 0)
    with pytest.raises(ValueError, match="silent"):
        blend.blend_at_snr(babble(1), np.zeros(RATE), 0)


def test_noise_is_never_looped():
    noise = np.arange(100.0)
    np.testing.assert_array_equal(blend.excerpt(noise, 90, 10), noise[90:])
    for begin in (-1, 91):
        with pytest.raises(ValueError, match="noise with 100"):
            blend.excerpt(noise, begin, 10)


def test_levels():
    speech = loudness.set_level(babble(2), -25)
    assert 10 * np.log10(np.mean(speech**2)) == pytest.approx(-25)
    # Leaving out the pauses can only raise the SNR.
    noise = 0.01 * hiss(speech.size)
    assert loudness.snr_while_talking(speech, noise) > loudness.measured_snr(speech, noise) + 1


def test_silence_has_no_level():
    with pytest.raises(ValueError, match="silent"):
        loudness.set_level(np.zeros(RATE), -25)


def test_the_wind_gets_louder_with_speed_as_recorded():
    # One gain for all speeds, unless the rise is stretched.
    assert loudness.wind_gain(80, 10) == pytest.approx(loudness.wind_gain(40, 10))
    rise = loudness.WIND_LEVEL[80] - loudness.WIND_LEVEL[40]
    more = loudness.wind_gain(80, 10, rise=2) - loudness.wind_gain(80, 10)
    assert more == pytest.approx(rise)
    assert loudness.gain_to_snr(60, 5) + loudness.WIND_LEVEL[60] == pytest.approx(-30)
