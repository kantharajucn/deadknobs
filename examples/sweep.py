"""A sweep over a knob that is not connected to anything. Run: python examples/sweep.py"""

import random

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


for warmup in (0, 10, 100):
    config = {
        "seed": 0,
        "steps": 50,
        "optim": {"lr": 0.05, "warmup_step": warmup, "grad_clip": 1.0},
    }
    cfg = deadknobs.track(config)
    print(f"warmup_step={warmup:<4} loss={train(cfg):.4f}")

print()
print(deadknobs.report(cfg))
