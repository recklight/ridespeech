# Data, names and sources

## In-helmet noise

Measurements in a university laboratory in 2017: a microphone in the chin bar of a full-face helmet, on a motorcycle ridden at 40 to 80 km/h. The recordings are not in this repository.

I used six recordings, two each at 40, 60 and 80 km/h, between 117 and 226 s long, taking the first channel at 16 kHz. They clip: 1.5 to 1.7 % of the samples at 80 km/h. So the 7.7 dB by which 80 km/h is louder than 40 is probably too little.

| | 40 km/h | 60 km/h | 80 km/h |
|---|---|---|---|
| Mean level, dBFS | -19.10 | -15.00 | -11.41 |
| Training noise in split 1, 2 | 165.9 s, 98.4 s | 147.3 s, 101.7 s | 113.9 s, 107.7 s |
| Test blocks of 10 s in split 1, 2 | 11, 19 | 12, 17 | 12, 13 |

Split 1 trains on the first recording of every speed and is tested on the second, split 2 the other way round. The last 15 % of a training recording were kept for the training curves, after a gap of 1 s. A test recording is a run of 10 s blocks. Every test utterance has its block and its place in it, the same for every system and level.

The code that cut the recordings and drew the mixtures is not here, because it does nothing without them. Its results are: each row of the score table has the block and the SNR of its mixture.

## Level assumptions

`level` in the tables is the assumed SNR **at 40 km/h**. From there the noise rises as in the recordings, by 4.10 dB to 60 and 7.69 dB to 80 km/h. `rise1.5` and `rise2` multiply that rise, for the part that the clipping, or an automatic gain control I cannot rule out, may have hidden.

| `level` | SNR in dB at 40, 60, 80 km/h | Test utterances | |
|---|---|---|---|
| `10dB` | 10.0, 5.9, 2.3 | 824 | the one the test uses |
| `5dB` | 5.0, 0.9, -2.7 | 412 | |
| `15dB` | 15.0, 10.9, 7.3 | 412 | |
| `10dB-rise1.5` | 10.0, 3.9, -1.5 | 412 | |
| `10dB-rise2` | 10.0, 1.8, -5.4 | 412 | -5.4 dB is below the SNRs in training |
| `same-snr-0dB`, `same-snr-5dB`, `same-snr-10dB` | the same at every speed | 412 | what the sound of the wind does without its level |
| `10dB-loud-start` | 8.1 on average, 40 km/h only | 412 | the gain of `10dB` on the louder 30 s left out of one recording, split 2 only |

Apart from the last row these are averages over the two recordings of a speed. A single one is off by up to 0.5 dB, and the utterances vary: `snr_db` is the SNR over the whole utterance, `talking_snr_db` the one over its 20 ms frames with speech.

## Systems

| Name | What it is | Delay |
|---|---|---|
| `unprocessed` | the mixture itself | |
| `spectral-subtraction`, `wiener`, `mmse-lsa` | textbook methods, `ridespeech/enhancers/rule_based.py` names the papers | 32 ms |
| `rnnoise` | RNNoise, recurrent network with hand-made features | 20 ms |
| `dtln` | DTLN, the authors' DNS Challenge weights | 32 ms |
| `gtcrn-dns3`, `gtcrn-vctk` | GTCRN with the authors' two sets of weights | 32 ms |
| `deepfilternet3` | DeepFilterNet3 | 40 ms |
| `tuned-helmet` | GTCRN fine-tuned on in-helmet noise of all speeds, seeds 1 to 3 | 32 ms |
| `tuned-public-wind` | on the wind recordings from TUM, seeds 1 to 3 | 32 ms |
| `tuned-helmet-with-speed` | like `tuned-helmet`, and told the speed (`--speed`), seeds 1 and 2 | 32 ms |
| `tuned-helmet-per-speed` | one model for each speed, 667 steps each, seeds 1 and 2 | 32 ms |
| `tuned-generated-wind` | on 300 s of generated wind per speed, seeds 1 and 2 | 32 ms |

A model file is called `<system>_split<1 or 2>_seed<n>.pt`, with `_40kmh`, `_60kmh` or `_80kmh` at the end when it is for one speed. For public and generated wind the split only decides the random draws. `weights/index.csv` lists each file with its training noise, the weights it started from and its SHA-256.

## Files in `benchmark/`

| File | One row is |
|---|---|
| `per_utterance.csv.xz` | one output of one system, 485,748 in all. `told_speed` is filled only where `tuned-helmet-with-speed` was told a wrong speed. |
| `by_speed.csv` | mean score of a system at a speed and level |
| `speed_change.csv` | how a mean score changes from 40 to 60 or 80 km/h |
| `differences.csv` | one system minus another. `split` and `speaker` say `both` unless the row is for one of them, `speed` says `all` for the mean of the three. No interval where I only worked out the mean. |
| `verdict.json` | the test, with its splits, seeds and checks |
| `near_floor.csv` | share of the utterances with a PESQ below 1.10 |
| `seed_range.csv` | lowest and highest mean over the training seeds |
| `wrong_speed.csv` | `tuned-helmet-with-speed` told a wrong speed, minus the same told the right one |
| `loud_start.csv` | the 30 s left out of one 40 km/h recording, next to the rest of it |
| `pilot.csv.xz`, `pilot_means.csv` | the first trial with the untrained systems |
| `training_curves.csv` | SI-SDR on validation mixtures during training |
| `model_size.csv` | number of parameters |

`low` and `high` are the ends of a 95 % interval. `status` is `tested`, `planned estimate`, `exploratory` or `added later`; [protocol.md](protocol.md) explains them.

## Public data

| What | Source | Licence | File, bytes, SHA-256 |
|---|---|---|---|
| Clean speech | [VoiceBank](https://doi.org/10.7488/ds/2117), Edinburgh DataShare item 10283/2791, clean files only | CC BY 4.0 | `clean_trainset_28spk_wav.zip`, 2,486,057,279, `dbb13b9ffe752c58764d75de272706a2b467744f33455cec6deb2b12ca01df66` |
| | | | `clean_testset_wav.zip`, 154,332,064, `b60bfc2b9df38466d8eb45057c087c6e5dee196c67a0ed7bca628ae2a8611c4e` |
| Wind, phone recordings | [TUM Wind Noise Dataset](https://doi.org/10.5281/zenodo.6687982), Zenodo 6687982 | CC BY 4.0 | `wind_noise_dataset.zip`, 137,141,772, `84c3382343c9f41aae55e60c52dba66d454f0b8a3ab9008e99ac2f201d084320` |

Training speech is that of 26 of the 28 training speakers; p254 and p270 are for validation. The test speech is all 824 test utterances of p232 and p257.

Of the wind recordings I used the 378 phone clips of 3 s, not the artificial part. I take the first three digits of a file name to mark a recording session, though the dataset does not say so, and kept whole sessions apart: 294 clips (882 s) from 26 sessions for training, 84 from 6 for validation.

## Code and weights by other people

| What | Source | Licence | Here |
|---|---|---|---|
| GTCRN, network and loss | [Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn), commit `502ebfab` | MIT | code in `vendored/`, without the demos at the end; the network is also reformatted |
| Wind generator | [audiolabs/SC-Wind-Noise-Generator](https://github.com/audiolabs/SC-Wind-Noise-Generator), commit `ff9e74c4`, method of Mirabilii et al., IWAENC 2022 | MIT | code in `vendored/`, without plotting, playback and saving |
| DTLN | [breizhn/DTLN](https://github.com/breizhn/DTLN), commit `1de1f15a` | MIT | no |
| DeepFilterNet3 | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), package 0.5.6 | MIT or Apache-2.0 | no |
| RNNoise | [xiph/rnnoise](https://gitlab.xiph.org/xiph/rnnoise), commit `70f1d256` with model `0a8755f8` | BSD-3-Clause | no |

All of my models start from the GTCRN weights trained on DNS3, so the MIT licence of GTCRN (Copyright 2024 Rong Xiaobin, full text in `ridespeech/vendored/gtcrn.py`) covers them as well.

Weights by other people go into `weights/published/`, which git ignores:

```bash
mkdir -p weights/published/gtcrn weights/published/dtln && cd weights/published
GTCRN=https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/checkpoints
curl -L -o gtcrn/model_trained_on_dns3.tar $GTCRN/model_trained_on_dns3.tar
curl -L -o gtcrn/model_trained_on_vctk.tar $GTCRN/model_trained_on_vctk.tar
DTLN=https://raw.githubusercontent.com/breizhn/DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model
curl -L -o dtln/model_1.onnx $DTLN/model_1.onnx
curl -L -o dtln/model_2.onnx $DTLN/model_2.onnx
curl -L -O https://raw.githubusercontent.com/Rikorose/DeepFilterNet/v0.5.6/models/DeepFilterNet3.zip
unzip DeepFilterNet3.zip && mv DeepFilterNet3 deepfilternet3
sha256sum gtcrn/* dtln/* DeepFilterNet3.zip && cd ../..
# a630d992cf792daf4ce2bb5bcf9c4d389f740a8f09c6e0971184697fe6371b79  gtcrn/model_trained_on_dns3.tar
# a0f0e04421d9fc1efe734d44191f5dc4b973ce59d6546af8d64ad9167e2a9944  gtcrn/model_trained_on_vctk.tar
# 22b91cae3855e5a0620e66a917ca6c82c58db0e842c770f58d86751c5e8d4ae3  dtln/model_1.onnx
# e20c92f9233fccf29cddf86970d0d0161a03aebccc26d6f4d5639c4d5ec2e639  dtln/model_2.onnx
# 49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2  DeepFilterNet3.zip
```

`pip install -e ".[dtln]"` and `pip install -e ".[deepfilternet3]"` bring what those two need; the second only works up to Python 3.11. RNNoise is a library you compile from its source and put into `weights/published/rnnoise/` as a `.dll`, `.so` or `.dylib`.
