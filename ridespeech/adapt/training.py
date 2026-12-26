"""The training loop, and the same thing on two folders of your own."""

import numpy as np
import torch

from ..enhancers.registry import downloaded
from ..enhancers.tuned import restore
from ..sound import stft
from ..sound.wavio import RATE, find_audio, load_mono
from ..vendored.hybrid_loss import HybridLoss
from .recipe import Recipe
from .sampling import Mixer, Recordings
from .speed_input import SpeedAwareGTCRN


def optimiser(network: torch.nn.Module, recipe: Recipe) -> torch.optim.Adam:
    if not isinstance(network, SpeedAwareGTCRN):
        return torch.optim.Adam(network.parameters(), lr=recipe.learning_rate)
    added = [network.scale1, network.shift1, network.scale2, network.shift2]
    return torch.optim.Adam(
        [
            {"params": network.base.parameters(), "lr": recipe.learning_rate},
            {"params": added, "lr": recipe.speed_input_rate},
        ]
    )


def tune(network: torch.nn.Module, mixer: Mixer, recipe: Recipe, on_step=None) -> None:
    """Train in place. The last step counts: no checkpoint is picked by a validation score."""
    network.train()
    updates, criterion = optimiser(network, recipe), HybridLoss()
    for step in range(1, recipe.steps + 1):
        clean, noisy, labels = mixer.draw_batch()
        told = (labels,) if isinstance(network, SpeedAwareGTCRN) else ()
        loss = criterion(network(stft.analyse_batch(noisy), *told), stft.analyse_batch(clean))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"the loss is {loss.item()} at step {step}")
        updates.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), recipe.longest_gradient)
        updates.step()
        if on_step:
            on_step(step, loss.item())
    network.eval()


def tune_on_folders(speech, noise, recipe: Recipe, seed: int = 1, start=None) -> dict:
    """Fine-tune from the published DNS3 weights and return the new ones."""
    shortest = round(recipe.seconds * RATE)
    signals = [load_mono(p) for p in find_audio(noise)]
    usable = [x for x in signals if x.size >= shortest]
    if not usable:
        raise ValueError(f"every noise file under {noise} is shorter than {recipe.seconds:g} s")
    print(f"noise: {len(usable)} files, {len(signals) - len(usable)} too short to use")
    # In proportion to the length, so that no second of noise comes up more often than another.
    sizes = np.array([x.size for x in usable], dtype=float)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    mixer = Mixer(
        Recordings(find_audio(speech)), usable, streams, recipe, shares=sizes / sizes.sum()
    )
    torch.manual_seed(seed)
    network = restore(start or downloaded("gtcrn-dns3"))

    def say_progress(step, loss):
        if step % 50 == 0 or step == recipe.steps:
            print(f"step {step} of {recipe.steps}, loss {loss:.3f}", flush=True)

    tune(network, mixer, recipe, say_progress)
    return network.state_dict()
