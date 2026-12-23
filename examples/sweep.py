"""A sweep over a knob that is not connected to anything. Run: uv run examples/sweep.py"""

import random
from typing import Annotated

import rich
import typer

import deadknobs


def train(cfg: deadknobs.Tracked) -> float:
    """Fit y = 3x by SGD and return the final loss."""
    rng = random.Random(cfg.seed)
    warmup_steps = cfg.optim.get("warmup_steps", 0)  # the config says "warmup_step"
    weight = 0.0
    for step in range(cfg.steps):
        lr = cfg.optim.lr * min(1.0, (step + 1) / (warmup_steps + 1))
        x = rng.uniform(-1, 1)
        weight -= lr * 2 * (weight - 3) * x * x
    return (weight - 3) ** 2


def main(
    lr: Annotated[float, typer.Option(help="Learning rate.")] = 0.05,
    steps: Annotated[int, typer.Option(help="Training steps per run.", min=1)] = 50,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Train with three values of warmup_step, then report the knobs that did nothing."""
    for warmup in (0, 10, 100):
        config = {
            "seed": seed,
            "steps": steps,
            "optim": {"lr": lr, "warmup_step": warmup, "grad_clip": 1.0},
        }
        cfg = deadknobs.track(config)
        print(f"warmup_step={warmup:<4} loss={train(cfg):.4f}")

    print()
    rich.print(deadknobs.report(cfg))


if __name__ == "__main__":
    typer.run(main)
