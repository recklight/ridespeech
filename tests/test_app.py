import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from made_up import babble, rumble

from ridespeech import app
from ridespeech.adapt import training
from ridespeech.vendored.gtcrn import GTCRN


@pytest.fixture
def two_folders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("speech", "noise"):
        (tmp_path / name).mkdir()
    for i in range(3):
        sf.write(f"speech/{i}.wav", babble(2 + i, seed=i), 16000)
    sf.write("noise/ride.wav", 0.1 * rumble(6), 16000)
    sf.write("noise/click.wav", 0.1 * rumble(1), 16000)  # too short to train on
    return ["--speech", "speech", "--noise", "noise"]


def test_enhance_one_file(two_folders):
    noisy = babble(2) + 0.1 * rumble(2)
    sf.write("in.wav", noisy, 16000, subtype="FLOAT")
    app.main(["enhance", "in.wav", "deep/er/out.wav"])
    output, rate = sf.read("deep/er/out.wav")
    assert rate == 16000 and output.size == noisy.size
    assert np.mean(output**2) < np.mean(noisy**2)
    with pytest.raises(SystemExit, match="overwrite"):
        app.main(["enhance", "in.wav", "in.wav"])


def test_enhance_a_file_it_cannot_read(tmp_path):
    (tmp_path / "text.wav").write_text("not a recording", "utf-8")
    for name in ("missing.wav", "text.wav"):
        with pytest.raises(SystemExit, match=name):
            app.main(["enhance", str(tmp_path / name), str(tmp_path / "out.wav")])


def test_silent_speech_is_named(two_folders, monkeypatch):
    for i in range(3):
        sf.write(f"speech/{i}.wav", np.zeros(64000), 16000)
    with pytest.raises(SystemExit, match=r"0\.wav.*silent"):
        app.main(["compare", *two_folders, "--systems", "unprocessed"])
    monkeypatch.setattr(training, "restore", lambda path: GTCRN())
    monkeypatch.setattr(training, "downloaded", lambda name: name)
    with pytest.raises(SystemExit, match=r"[012]\.wav is silent"):
        app.main(["adapt", *two_folders, "--out", "mine.pt", "--steps", "1", "--batch", "1"])


def test_adapt_and_then_compare(two_folders, monkeypatch, capsys):
    torch.manual_seed(0)
    start = GTCRN()
    before = {k: v.clone() for k, v in start.state_dict().items()}
    monkeypatch.setattr(training, "restore", lambda path: start)
    monkeypatch.setattr(training, "downloaded", lambda name: name)
    app.main(["adapt", *two_folders, "--out", "new/mine.pt", "--steps", "2", "--batch", "2"])
    assert "1 files, 1 too short" in capsys.readouterr().out
    after = torch.load("new/mine.pt", weights_only=True)
    assert any(not torch.equal(before[k], after[k]) for k in before)

    systems = ["unprocessed", "wiener", "new/mine.pt"]
    options = ["--systems", *systems, "--snr", "5", "--csv", "out/scores.csv"]
    app.main(["compare", *two_folders, *options])
    table = pd.read_csv("out/scores.csv")
    assert set(table.system) == {"unprocessed", "wiener", "mine"} and len(table) == 9
    assert "wiener" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("words", "complaint"),
    [
        (["--systems", "a/mine.pt", "b/mine.pt"], "same name"),
        (["--systems", "tuned-helmet-with-speed_split1_seed1"], "told the speed"),
        (["--systems", "nonsense"], "no enhancer called nonsense"),
    ],
)
def test_mistakes_end_in_a_sentence(two_folders, words, complaint):
    with pytest.raises(SystemExit, match=complaint):
        app.main(["compare", *two_folders, *words])


def test_noise_that_is_too_short_to_train_on(two_folders):
    sf.write("noise/ride.wav", 0.1 * rumble(2), 16000)
    with pytest.raises(SystemExit, match="shorter than 3 s"):
        app.main(["adapt", *two_folders, "--out", "mine.pt"])
