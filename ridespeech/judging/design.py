"""What was compared, and the limits that were set in advance. docs/protocol.md has the reasons."""

from ..sound.loudness import gain_to_snr, wind_gain

SPEEDS = (40, 60, 80)
METRICS = ("pesq", "estoi", "stoi", "si_sdr_db")
SPEAKERS = ("p232", "p257")

# Split 1 trains on the first recording of every speed and is tested on the second, split 2 the
# other way round. The untrained systems are scored on the same test recordings.
SPLITS = (1, 2)

# Assumed loudness of the speech: SNR in dB at 40 km/h, and the factor on the measured rise of
# the wind from there. 10dB is the tested one.
MAIN_LEVEL = "10dB"
LEVELS = {
    "10dB": (10, 1.0),
    "5dB": (5, 1.0),
    "15dB": (15, 1.0),
    "10dB-rise1.5": (10, 1.5),
    "10dB-rise2": (10, 2.0),
}
# The same SNR at every speed, to see what the sound of the wind does apart from its level.
SAME_SNR = {"same-snr-0dB": 0, "same-snr-5dB": 5, "same-snr-10dB": 10}

MARGINS = {"pesq": 0.10, "estoi": 0.02}
ALPHA = 0.05

# PESQ hardly moves below this score, and at a speed where more than this share of the
# unprocessed speech is down there, PESQ differences are described but not interpreted.
NEAR_FLOOR = 1.10
TOO_MANY_NEAR_FLOOR = 0.30

DRAWS = 10_000
DRAW_SEED = 20261201
RUN_LENGTH = 3  # for the check that neighbouring 10 s blocks are not too much alike
RUN_SEED = 20261262

TESTED = ("tuned-helmet", "tuned-public-wind")
COMPARISONS = {
    TESTED: "tested",
    ("tuned-helmet", "gtcrn-dns3"): "planned estimate",
    ("tuned-public-wind", "gtcrn-dns3"): "planned estimate",
    ("tuned-helmet-with-speed", "tuned-helmet"): "planned estimate",
    ("tuned-helmet-per-speed", "tuned-helmet"): "planned estimate",
    ("tuned-generated-wind", "tuned-helmet"): "exploratory",
    ("tuned-generated-wind", "tuned-public-wind"): "exploratory",
    ("tuned-helmet", "deepfilternet3"): "added later",
}


def noise_gain_db(level: str, speed: int) -> float:
    """The one gain in dB that a recording gets under a level assumption."""
    if level in SAME_SNR:
        return gain_to_snr(speed, SAME_SNR[level])
    return wind_gain(speed, *LEVELS[level])
