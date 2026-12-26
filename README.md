# ridespeech

How far does small causal speech enhancement get in the wind noise inside a motorcycle helmet, and is it worth fine-tuning a network on noise recorded there? I mixed clean speech with in-helmet recordings made at 40, 60 and 80 km/h, scored eight published or textbook enhancers on it, and fine-tuned the smallest network, GTCRN, on in-helmet noise and on public wind recordings. The 32 fine-tuned models, every score, and the code for the models, the scoring and the statistics are here. One command cleans up a recording, another compares enhancers on your noise, a third fine-tunes on it.

## What came out

The question I fixed before fine-tuning anything, but after a first trial with the untrained systems: does in-helmet training noise beat public wind noise by more than 0.10 in PESQ (quality, wide-band) **and** by more than 0.02 in ESTOI (intelligibility)? **No.** Quality cleared its margin, intelligibility did not.

| `tuned-helmet` minus `tuned-public-wind` | PESQ | ESTOI |
|---|---|---|
| All speeds, tested | 0.151 [0.146, 0.157] | 0.0176 [0.0168, 0.0184] |
| Outcome | better by the margin | less than the margin |
| 40 km/h | 0.212 [0.204, 0.221] | 0.0096 [0.0087, 0.0105] |
| 60 km/h | 0.160 [0.148, 0.172] | 0.0210 [0.0197, 0.0223] |
| 80 km/h | 0.082 [0.076, 0.088] | 0.0222 [0.0205, 0.0239] |

The 95 % intervals in brackets cover variation within a recording. They say nothing about another ride or another helmet.

Mean scores by speed in km/h, higher is better. The first two `tuned` rows are averages over three training seeds, the others over two.

| System | PESQ 40 | 60 | 80 | ESTOI 40 | 60 | 80 |
|---|---|---|---|---|---|---|
| `unprocessed` | 1.342 | 1.161 | 1.112 | 0.666 | 0.533 | 0.441 |
| `spectral-subtraction` | 1.791 | 1.390 | 1.235 | 0.712 | 0.587 | 0.493 |
| `wiener` | 1.874 | 1.564 | 1.412 | 0.690 | 0.564 | 0.473 |
| `mmse-lsa` (log-spectral amplitude) | 1.925 | 1.593 | 1.412 | 0.685 | 0.557 | 0.468 |
| `rnnoise` | 1.857 | 1.547 | 1.398 | 0.765 | 0.689 | 0.623 |
| `dtln` | 2.090 | 1.806 | 1.637 | 0.776 | 0.700 | 0.637 |
| `gtcrn-dns3`, where my models start | 2.075 | 1.763 | 1.574 | 0.765 | 0.684 | 0.614 |
| `gtcrn-vctk` | 2.258 | 1.841 | 1.635 | 0.778 | 0.696 | 0.632 |
| `deepfilternet3` | 2.241 | 1.932 | 1.762 | 0.786 | 0.718 | 0.671 |
| `tuned-helmet` | 2.277 | 1.899 | 1.656 | 0.786 | 0.709 | 0.641 |
| `tuned-public-wind` | 2.064 | 1.739 | 1.574 | 0.776 | 0.688 | 0.619 |
| `tuned-helmet-with-speed` | 2.275 | 1.907 | 1.656 | 0.788 | 0.709 | 0.644 |
| `tuned-helmet-per-speed` | 2.201 | 1.807 | 1.595 | 0.784 | 0.702 | 0.638 |
| `tuned-generated-wind` | 1.575 | 1.403 | 1.304 | 0.730 | 0.652 | 0.585 |

- **DeepFilterNet3 is better on average than my fine-tuned model**, by 0.035 in PESQ and 0.0132 in ESTOI. I had not planned this comparison. The lead is widest at 80 km/h (0.030 in ESTOI); at 40 km/h my model is 0.035 ahead in PESQ and level in ESTOI. The two test speakers point in opposite directions in PESQ: 0.118 for DeepFilterNet3 on one, 0.042 against it on the other. It has 2,135,484 parameters, GTCRN 48,245.
- At 60 and 80 km/h, 33.8 % and 52.1 % of the unprocessed utterances have a PESQ below 1.10, close to the bottom of the scale. My limit was 30 %, so I describe the PESQ differences at those speeds and do not interpret them.
- Fine-tuning on public wind left PESQ 0.012 below the weights it started from and raised ESTOI by 0.0066. Telling the network the speed changed almost nothing (0.002 and 0.0018).
- The fine-tuned models and `gtcrn-vctk` have heard other speakers of the corpus the test speech is from. On real riding speech I expect a smaller lead over `gtcrn-dns3`. Whether the data behind `gtcrn-dns3` and `deepfilternet3` contains the two test speakers I could not find out.
- `tuned-generated-wind` is exploratory. The generator stops at a wind of 18 m/s, and 80 km/h is 22.2 m/s.

I never measured how loud speech is at this microphone. I assumed it 10 dB above the noise at 40 km/h, and from there the noise rises as in the recordings. Other assumptions change which margin is met. The table shows `tuned-helmet` minus one of two other systems. Only the 10 dB row against `tuned-public-wind` was tested, and the comparison with `deepfilternet3` was not in the plan. The 10 dB row has 824 utterances, the others have 412.

| Speech above the noise at 40 km/h | minus `tuned-public-wind`, PESQ | ESTOI | minus `deepfilternet3`, PESQ | ESTOI |
|---|---|---|---|---|
| 5 dB | 0.082 | 0.0260 | -0.074 | -0.0237 |
| 10 dB | 0.151 | 0.0176 | -0.035 | -0.0132 |
| 15 dB | 0.208 | 0.0095 | 0.030 | 0.0002 |
| 10 dB, noise rising 1.5 times as much in dB | 0.124 | 0.0209 | -0.042 | -0.0178 |
| 10 dB, noise rising twice as much in dB | 0.106 | 0.0227 | -0.036 | -0.0159 |

## Try it

```bash
# Linux without a GPU: pip install torch --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/recklight/ridespeech && cd ridespeech
pip install -e ".[dev]"                 # -e because weights/ is read from here; pesq needs a C compiler
ridespeech enhance ride.wav clean.wav   # tuned-helmet_split1_seed1 unless you give --system
ridespeech compare --speech my-speech --noise my-noise --systems unprocessed wiener tuned-helmet_split1_seed1
python -m ridespeech.judging.report     # every table again from 485,748 scored outputs
pytest -q                               # skips what needs other people's weights
```

`enhance` reads only the first channel and writes 16 kHz mono. Speech and noise are folders of `.wav` or `.flac` files. Fine-tuning starts from the published GTCRN weights:

```bash
mkdir -p weights/published/gtcrn
curl -L -o weights/published/gtcrn/model_trained_on_dns3.tar https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/checkpoints/model_trained_on_dns3.tar
sha256sum weights/published/gtcrn/*.tar   # a630d992cf792daf4ce2bb5bcf9c4d389f740a8f09c6e0971184697fe6371b79
ridespeech adapt --speech my-speech --noise my-noise --out mine.pt   # --steps 50 for a quick look, --batch 4 for less memory
ridespeech compare --speech other-speech --noise other-noise --systems gtcrn-dns3 mine.pt
```

Keep whole recordings apart between the last two commands, not just clips. The 2,000 steps took me about 2.2 hours per model on one CPU thread, with six running side by side. On Windows `adapt` takes about 1.3 GB of memory, or 0.7 GB with `--batch 4`, on top of the noise recordings, which it keeps in memory. `compare` sets the SNR of every utterance on its own and the tables above do not, so do not put the two next to each other. [docs/data.md](docs/data.md) has the other downloads.

## Limits

- One helmet, one microphone position, one rider as far as my notes say, two recordings per speed, so a difference between speeds may be one between recordings. Swapping training and test recordings moves the PESQ difference from 0.166 to 0.137, much more than the half-width of its interval, 0.005.
- Two test speakers. That difference is 0.195 for one and 0.111 for the other.
- The noise clipped when it was recorded, and I cannot rule out an automatic gain control, so the wind may really get louder with speed than I measured. The speech did not clip, and I did not imitate that.
- Speech and noise were added on a computer: no helmet acoustics, nobody raising their voice against the wind. There was no listening test, and only one public set of wind recordings to compare with.
- Before I wrote the plan I had scored the untrained systems on 100 of the test utterances with noise from all six recordings, and a timing run of 12 training steps had read part of a test recording. The question itself, both margins and the 10 dB were chosen after that first trial, before any fine-tuned model existed. Until all the scoring was done the plan was only on my own computer and registered nowhere, so no third party can vouch for its date. [docs/protocol.md](docs/protocol.md) has the rules and what changed.

## In this repository

The recordings are from measurements in a university laboratory in 2017, with a microphone in the chin bar of a full-face helmet on a motorcycle. The recordings are not in this repository. Without them the scores cannot be reproduced; the tables can, from the scores. `weights/index.csv` lists my models, `benchmark/` has the scores and tables, [docs/data.md](docs/data.md) explains their names and gives the sources and licences of everything I used: VoiceBank speech and TUM wind noise (both CC BY 4.0), GTCRN, DTLN, DeepFilterNet3, RNNoise and the SC-Wind-Noise-Generator.

My code and models are MIT. `ridespeech/vendored/` keeps the MIT licences of its authors, and since all my models start from the DNS3 weights of GTCRN (MIT, Copyright 2024 Rong Xiaobin), the licence in `vendored/gtcrn.py` goes with them. To cite this work, use [CITATION.cff](CITATION.cff).
