# How the comparison was set up

I wrote the plan on 2026-12-01, before any model was fine-tuned. Until all the scoring was done it was only on my own computer, and I did not register it anywhere, so no third party can vouch for that date. This page is a summary of the plan. The full text is not in this repository.

The scores in the tables are from my original run, and the code here was reorganised afterwards; [the last section](#the-code-here) says what I checked it against.

## The question

Does GTCRN fine-tuned on in-helmet noise (`tuned-helmet`) beat the same network fine-tuned on public wind recordings (`tuned-public-wind`), averaged over 40, 60 and 80 km/h, by more than a margin I would care about?

| Score | Margin | Why this size |
|---|---|---|
| PESQ, wide-band | 0.10 | about a seventh of what the best untrained system gained in a first trial (0.73), and above the largest gap between two recordings of one speed there (0.067) |
| ESTOI | 0.02 | about a ninth of the gain there (0.185), and above the same gap (0.016) |

The margins are working limits. They do not claim that a listener would hear the difference. For SI-SDR I noted 1 dB, only to describe differences with.

The answer is yes only if both scores are better by their margin. Everything else in the tables is an estimate without a test, or exploratory. The `status` column in `benchmark/differences.csv` says which.

## Rules set on 2026-12-01

Speech is at -25 dBFS RMS, 10 dB above the noise at 40 km/h. A whole recording gets one gain, so its gusts stay as they were, and that gain is the same at every speed, so the noise gets louder with speed as it did in the recordings. Nothing is clipped or normalised afterwards. On a random half of the utterances I also mix with four other assumptions about the level, and with the same SNR at every speed; [data.md](data.md) lists them.

There are two recordings per speed. In split 1 the first one of each speed is for training and the second for testing, in split 2 the other way round. A speed's score is the mean of both.

All models start from the published DNS3 weights and are trained with the settings in `ridespeech/adapt/recipe.py`. They get 2,000 steps, except for the twelve `tuned-helmet-per-speed` models: those get 667 each, so the three for one split and seed have about as many together as one of the others. With the same split and seed, `tuned-helmet` and `tuned-public-wind` see the same speech at the same levels and SNRs. The amount of noise is not the same: 427 s of helmet noise in split 1 and 308 s in split 2, 882 s of public wind. The weights after the last step count. A validation score was logged every 250 steps and chose nothing.

I score PESQ, ESTOI, STOI and SI-SDR at 16 kHz and average them over the training seeds, utterance by utterance. An output that cannot be scored gets the worst value of the scale. There was none among the 485,748.

For the intervals, blocks of 10 s of noise are redrawn within each test recording, 10,000 times, with the same draws for every system. The p-value is the share of draws in which the difference is not above the margin, with Holm's correction for two scores at 0.05. The outcomes are, in this order: better by the margin (the test), worse by the margin, no meaningful difference (the interval lies within the margins), inconclusive.

A win only counts if the difference is above zero in both splits and for each of the three seeds.

Where more than 30 % of the unprocessed utterances of a speed are below 1.10, PESQ differences are described and not interpreted.

The first 30 s of one 40 km/h recording are left out. They are 3 to 4 dB louder than the rest, probably from accelerating. After scoring, nothing more could be excluded.

## What I had seen by then

- The first trial: the nine untrained systems (`unprocessed` is one of them) on 100 of the test utterances, with noise from all six recordings, at 0, 5 and 10 dB. Its scores are in `benchmark/pilot.csv.xz`. I chose the two margins, the 10 dB and the question itself after it. That a network which knows the speed would not gain much could be seen there too, which is why I only estimated it.
- Fourteen of the noise excerpts in that trial came from the 30 s I then left out. I decided that from the levels, and never looked at their scores separately.
- A timing run of 12 training steps had read part of an 80 km/h recording that is a test recording in split 2. I kept no model from it and scored nothing.

## How the test came out

| | PESQ | ESTOI |
|---|---|---|
| Difference | 0.1515 [0.1462, 0.1569] | 0.0176 [0.0168, 0.0184] |
| p, corrected | 0.0002 | 1.0 |
| Outcome | better by the margin | no meaningful difference |
| Split 1, split 2 | 0.166, 0.137 | 0.0196, 0.0156 |
| Seeds 1, 2, 3 | 0.155, 0.144, 0.156 | 0.0188, 0.0168, 0.0172 |

So the answer is no. "No meaningful difference" is the name of the category: the ESTOI difference is above zero but smaller than 0.02.

PESQ is near its bottom at 60 and 80 km/h by the rule above, which leaves 40 km/h, where the difference is 0.212 [0.204, 0.221]. Neighbouring blocks could be alike because a gust lasts longer than 10 s. Redrawing three neighbours at a time gives the same two outcomes. The correlation between neighbouring blocks is in `benchmark/verdict.json`; it goes from -0.37 to 0.46 in PESQ and from -0.35 to 0.44 in ESTOI.

## What changed after the plan was written

- SI-SDR has no value for a silent output. I set it to -50 dB, before scoring anything. It never happened.
- The wind generator draws from NumPy's old global random state and not from the generator the plan names. I left other people's code alone; the seeds are as planned. Its setting for gustiness has no effect at a constant wind speed.
- What to do if a training run failed in only one split was unclear in the plan. I decided it before training, and no run failed.
- The plan did not say if the validation speech is scaled before or after padding. I scale after padding. It only affects the training curves.
- On 2026-12-04 I meant to do the scoring on a second computer. I dropped that the same day and everything ran on one.

Every output was produced twice on that computer, and scored only when both passes had the same hash. All of them did.

## Added later

None of this had a part in the test.

| Added | What | Known by then |
|---|---|---|
| 2026-12-01 | `tuned-helmet` minus `deepfilternet3`; `tuned-generated-wind` at 40 and 60 km/h without 80 | no scores of fine-tuned models |
| 2026-12-05 | differences for each of the six test recordings; model sizes | all scores |
| 2026-12-23 | `tuned-helmet` minus `deepfilternet3` for each speaker and level assumption; the first 30 s next to the rest of that recording | all scores |

In the 30 s I had left out the wind is louder: with the same gain the SNR averages 8.1 dB, against 10.9 dB on the rest of the recording. Every system scores lower there in PESQ and ESTOI. `tuned-helmet` is 0.069 above `tuned-public-wind` in PESQ, which is less than the margin of 0.10, against 0.184 on the rest. In ESTOI it is 0.0017 above, against 0.0066. It falls behind `deepfilternet3` in both, which it does not on the rest.

Telling `tuned-helmet-with-speed` a wrong speed was planned as exploratory. The largest change is 0.072 in PESQ and 0.009 in ESTOI, both downwards.

## Not done

The plan also had an analysis at 100 km/h. I had to listen to its ten segments first to make sure nobody speaks in them, and I had not done that. So there are no scores at 100 km/h.

## The code here

`python -m ridespeech.judging.report` works out every table from the score of every utterance and gets the values of my original run, to within 1e-9.

The scores themselves I checked on 20 utterances only, with a separate comparison program. The mixtures and the outputs of all 14 systems, one seed of each kind of model, are the same sample for sample, and the scores agree to within 1e-9.

I did not fine-tune the 32 models again. For each of the five kinds I ran three training steps with batches of 4 instead of 16, and the losses and the weights came out identical to those of the code I had used. The files in `weights/` are the original ones under new names.
