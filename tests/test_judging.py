import numpy as np
import pesq
import pytest
import soundfile as sf
from made_up import babble, hiss, rumble

from ridespeech.judging import design, intervals, measures, versus
from ridespeech.sound.blend import blend_at_snr


def test_clean_beats_noisy_on_every_score():
    speech = babble(3)
    good, failed = measures.grade(speech, speech + 1e-5 * hiss(speech.size))
    bad, _ = measures.grade(speech, blend_at_snr(speech, rumble(3), 0))
    assert failed == [] and all(good[name] > bad[name] for name in good)
    assert good["pesq"] > 4 and good["stoi"] > 0.99


def test_pesq_gets_the_clean_signal_first(monkeypatch):
    calls = []
    monkeypatch.setattr(pesq, "pesq", lambda *given: calls.append(given) or 1.0)
    speech = babble(1)
    measures.grade(speech, speech / 2)
    ((rate, first, second, band),) = calls
    assert (rate, band) == (16000, "wb")
    np.testing.assert_array_equal(first, 2 * second)


def test_si_sdr():
    clean, rest = hiss(16000, 0), hiss(16000, 1)
    clean, rest = clean - clean.mean(), rest - rest.mean()
    rest -= clean * np.dot(rest, clean) / np.dot(clean, clean)
    output = clean + 0.1 * rest
    expected = 20 + 10 * np.log10(np.mean(clean**2) / np.mean(rest**2))
    assert measures.scale_invariant_sdr(clean, output) == pytest.approx(expected)
    assert measures.scale_invariant_sdr(clean, 3 * output) == pytest.approx(expected)


def test_silence_gets_the_worst_scores():
    speech = babble(1)
    scores, failed = measures.grade(speech, np.zeros(speech.size))
    assert scores["pesq"] == 1.04 and scores["si_sdr_db"] == -50
    assert {"pesq", "si_sdr_db"} <= set(failed)


def test_lengths_have_to_agree():
    with pytest.raises(ValueError, match="equal length"):
        measures.grade(np.ones(10), np.ones(11))


def test_redraws_keep_the_number_of_blocks():
    blocks = {"a": 11, "b": 4}
    for draw in (intervals.redraw, intervals.redraw_runs):
        for key, times in draw(blocks).items():
            assert times.shape == (design.DRAWS, blocks[key])
            assert (times.sum(axis=1) == blocks[key]).all()
            assert times.mean(axis=0) == pytest.approx(1, abs=0.05)


def test_runs_are_made_of_neighbours():
    times = intervals.redraw_runs({"a": 30})["a"]
    neighbours, apart = (np.corrcoef(times[:, 0], times[:, i])[0, 1] for i in (1, 15))
    # Two of the three runs that contain a block also contain its neighbour.
    assert neighbours == pytest.approx(2 / 3, abs=0.05) and apart < 0


def test_p_value_counts_draws_up_to_the_margin():
    estimate = intervals.Estimate(0.2, np.arange(1, 100) / 100)
    assert intervals.chance_below(estimate, 0.095) == 0.1
    assert intervals.chance_below(estimate, 0) == 0.01


def test_holm_by_hand():
    out = intervals.holm_correct({"a": 0.04, "b": 0.01, "c": 0.03})
    assert out["b"] == (pytest.approx(0.03), pytest.approx(0.05 / 3))
    assert out["c"] == (pytest.approx(0.06), 0.025)
    assert out["a"] == (pytest.approx(0.06), 0.05)  # never below the one before


@pytest.mark.parametrize(
    ("p", "low", "high", "outcome"),
    [
        (0.01, 0.11, 0.2, "better by the margin"),
        (1.0, -0.3, -0.11, "worse by the margin"),
        (1.0, 0.02, 0.09, "no meaningful difference"),
        (0.2, 0.05, 0.2, "inconclusive"),
        (1.0, -0.2, 0.05, "inconclusive"),
    ],
)
def test_outcomes(p, low, high, outcome):
    assert intervals.judge(p, low, high, 0.1) == outcome


def test_your_own_folders(tmp_path):
    for name, signal in {
        "speech/one.wav": babble(2),
        "speech/two.wav": babble(3, seed=1),
        "noise/long.wav": 0.1 * rumble(6),
        "noise/short.flac": 0.1 * rumble(1.5, seed=2),
    }.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        sf.write(tmp_path / name, signal, 16000)
    given = {"same": lambda x: x, "silent": lambda x: 0 * x}
    table = versus.score_folders(tmp_path / "speech", tmp_path / "noise", given, seed=1)
    assert len(table) == 2 * 3 * 2
    same = table[table.system == "same"]
    assert same.si_sdr_db.to_numpy() == pytest.approx(same.snr.to_numpy(), abs=0.7)
    assert (same.failed == "").all()
    assert table[table.system == "silent"].failed.str.contains("pesq").all()
    # Both noises were drawn, and the short one cut the utterance.
    assert table.groupby("noise").seconds.max().to_dict()["short.flac"] == 1.5
    assert set(table.noise) == {"long.wav", "short.flac"}
