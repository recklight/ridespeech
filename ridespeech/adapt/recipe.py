"""The training settings, one set for all of my models."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    steps: int = 2000
    batch: int = 16
    seconds: float = 3.0  # length of one example, which is the length of a TUM clip
    speech_dbfs: tuple[float, float] = (-35, -15)
    snr: tuple[float, float] = (-5, 15)
    learning_rate: float = 1e-4
    speed_input_rate: float = 1e-3  # the scales and shifts have only 2,000 steps to move
    longest_gradient: float = 5.0


@dataclass(frozen=True)
class NoiseChoice:
    """One of the five kinds of fine-tuned model."""

    noise: str
    seeds: tuple[int, ...]
    steps: int = 2000


STUDY_SEED = 20261201
CHOICES = {
    "tuned-helmet": NoiseChoice("in-helmet, all speeds", (1, 2, 3)),
    "tuned-public-wind": NoiseChoice("public wind (TUM)", (1, 2, 3)),
    "tuned-helmet-with-speed": NoiseChoice("in-helmet, all speeds, speed as input", (1, 2)),
    # three models of 667 steps each have together as many steps as one of the others
    "tuned-helmet-per-speed": NoiseChoice("in-helmet, one speed", (1, 2), 667),
    "tuned-generated-wind": NoiseChoice("generated wind", (1, 2)),
}
