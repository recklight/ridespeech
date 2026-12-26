"""Command line: clean up a recording, compare enhancers on your noise, or adapt one to it."""

import argparse
from pathlib import Path

import soundfile as sf
import torch

from .adapt.recipe import Recipe
from .adapt.training import tune_on_folders
from .enhancers.registry import NEEDS, RULES, open_enhancer
from .judging.design import METRICS
from .judging.versus import score_folders
from .sound.wavio import load_mono, write_mono

MODEL = "tuned-helmet_split1_seed1"


def do_enhance(ask) -> None:
    if Path(ask.output).resolve() == Path(ask.input).resolve():
        raise ValueError("the output would overwrite the input")
    write_mono(ask.output, open_enhancer(ask.system, ask.speed)(load_mono(ask.input)))


def do_compare(ask) -> None:
    names = [Path(s).stem if s.endswith(".pt") else s for s in ask.systems]
    if len(set(names)) < len(names):
        raise ValueError(f"two systems have the same name: {', '.join(names)}")
    enhancers = {n: open_enhancer(s, ask.speed) for n, s in zip(names, ask.systems, strict=True)}
    table = score_folders(ask.speech, ask.noise, enhancers, ask.snr, ask.count, ask.seed)
    means = table.groupby(["snr", "system"], sort=False)[list(METRICS)].mean()
    print(means.round(3).to_string())
    if failures := int((table.failed != "").sum()):
        print(f"{failures} outputs could not be scored and got the worst value")
    if ask.csv:
        Path(ask.csv).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(ask.csv, index=False)


def do_adapt(ask) -> None:
    Path(ask.out).parent.mkdir(parents=True, exist_ok=True)  # now, not after hours of training
    recipe = Recipe(steps=ask.steps, batch=ask.batch)
    torch.save(tune_on_folders(ask.speech, ask.noise, recipe, ask.seed), ask.out)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="ridespeech", description=__doc__)
    commands = top.add_subparsers(required=True, metavar="{enhance,compare,adapt}")
    known = f"{', '.join([*RULES, *NEEDS])}, one of my models in weights/, or a .pt file"
    speed = {"type": int, "choices": (40, 60, 80), "help": "km/h, for the models told the speed"}

    one = commands.add_parser("enhance", help="clean up one audio file")
    one.add_argument("input")
    one.add_argument("output", help=".wav, 16 kHz, one channel")
    one.add_argument("--system", default=MODEL, metavar="NAME", help=f"{known} (default {MODEL})")
    one.add_argument("--speed", **speed)
    one.set_defaults(run=do_enhance)

    many = commands.add_parser("compare", help="mix speech with noise, enhance and score it")
    many.add_argument("--speech", required=True, help="folder of clean speech")
    many.add_argument("--noise", required=True, help="folder of noise recordings")
    many.add_argument("--systems", nargs="+", metavar="NAME", help=known,
                      default=[*RULES, MODEL])  # fmt: skip
    many.add_argument("--speed", **speed)
    many.add_argument("--snr", nargs="+", type=float, default=[0, 5, 10], help="dB")
    many.add_argument("--count", type=int, default=20, help="utterances to draw")
    many.add_argument("--seed", type=int, default=1)
    many.add_argument("--csv", help="file for the score of every output")
    many.set_defaults(run=do_compare)

    more = commands.add_parser("adapt", help="fine-tune GTCRN on a folder of noise")
    more.add_argument("--speech", required=True, help="folder of clean speech")
    more.add_argument("--noise", required=True, help="folder of noise recordings")
    more.add_argument("--out", required=True, help="the new weights, .pt")
    more.add_argument("--steps", type=int, default=Recipe.steps)
    more.add_argument("--batch", type=int, default=Recipe.batch, help="fewer need less memory")
    more.add_argument("--seed", type=int, default=1)
    more.set_defaults(run=do_adapt)
    return top


def main(words: list[str] | None = None) -> None:
    ask = parser().parse_args(words)
    try:
        ask.run(ask)
    except (FileNotFoundError, ValueError, FloatingPointError, sf.LibsndfileError) as problem:
        raise SystemExit(f"ridespeech: {problem}") from problem


if __name__ == "__main__":
    main()
