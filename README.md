# deadknobs

**Find the hyperparameters in your config that silently do nothing.**

[![License: MIT](https://img.shields.io/badge/license-MIT-1f3fa8)](https://github.com/kantharajucn/deadknobs/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-12312c)](https://github.com/kantharajucn/deadknobs/blob/main/pyproject.toml)

Your YAML says `warmup_step: 100`. Your code says `cfg.get("warmup_steps", 0)`.
Nothing crashes. You sweep warmup over three values, compare the runs, and
write down a conclusion about a knob that was never connected.

`deadknobs` wraps your config dict, watches what gets read, and tells you.
Pure Python, no required dependencies.

**[Try the demo in your browser](https://kantharajucn.github.io/deadknobs/)**

## See it

`uv run examples/sweep.py`, from a clone of this repo (path shortened):

```
warmup_step=0    loss=0.3415
warmup_step=10   loss=0.3415
warmup_step=100  loss=0.3415

deadknobs report
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Finding  ┃ Knob               ┃ What happened                                                  ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ DEAD     │ optim.warmup_step  │ set in config, never read                                      │
│ DEAD     │ optim.grad_clip    │ set in config, never read                                      │
│ FALLBACK │ optim.warmup_steps │ used 0, did you mean optim.warmup_step? (examples/sweep.py:15) │
└──────────┴────────────────────┴────────────────────────────────────────────────────────────────┘
```

## Install

Needs Python 3.10 or newer. Install it from GitHub:

```
pip install git+https://github.com/kantharajucn/deadknobs
```

or, with uv:

```
uv add git+https://github.com/kantharajucn/deadknobs
```

For the coloured table shown above, add the `rich` extra, which installs
[Rich](https://github.com/Textualize/rich):

```
pip install "deadknobs[rich] @ git+https://github.com/kantharajucn/deadknobs"
```

## Quick start

Say this is `config.yaml`:

```yaml
optim:
  lr: 0.05
  warmup_step: 100
eval:
  every: 500
```

Wrap the config where you load it, and leave the rest of your code alone:

```python
import deadknobs
import yaml

cfg = deadknobs.track(yaml.safe_load(open("config.yaml")), at_exit=True)

lr = cfg["optim"]["lr"]
warmup = cfg["optim"].get("warmup_steps", 0)
```

When the run ends, this prints to stderr:

```
deadknobs report
DEAD: set in config, never read (2)
  optim.warmup_step
  eval
FALLBACK: not in config, code used a default (1)
  optim.warmup_steps -> 0  (train.py:7)  <- did you mean 'optim.warmup_step'?
```

`cfg` is still a `dict`, with attribute access (`cfg.optim.lr`) added. The report
is skipped if the run crashed, because most knobs would be unread for that reason alone.

If Rich is installed and stderr is a terminal, you get the coloured table instead. Logs and
pipes always get the plain text, so you can still `grep DEAD train.log`.

## How to use it

### Stop a bad run early

To avoid finding out after 12 hours of training, check after the first step:

```python
if step == 0:
    deadknobs.check(cfg, allow=("eval",))  # raises DeadKnobError; "eval" is read later
```

`allow` takes keys (`"optim.grad_clip"`) or whole sections (`"eval"`).

### Check it in your tests

Run one step of training on your real config, so a renamed key fails the build:

```python
def test_every_knob_is_connected():
    cfg = deadknobs.track(load_config("config.yaml"))
    train(cfg, max_steps=1)
    deadknobs.check(cfg, allow=("eval",))
```

### Log and save configs

Pass a plain copy to loggers, checkpoints and `yaml.safe_dump`. Otherwise saving the
config can count as reading it, which hides dead knobs:

```python
wandb.init(config=deadknobs.untrack(cfg))
```

### Use Typer, argparse, dataclasses, Hydra or OmegaConf

`track` needs a dict. Typer already has one, `ctx.params`, with every option in it:

```python
def main(ctx: typer.Context, lr: float = 0.1, warmup_step: int = 100):
    cfg = deadknobs.track(ctx.params, at_exit=True)
    train(lr=cfg.lr, warmup=cfg.warmup_step)  # read from cfg, not from lr and warmup_step


typer.run(main)
```

For the others, convert first:

```python
cfg = deadknobs.track(vars(parser.parse_args()))  # argparse
cfg = deadknobs.track(dataclasses.asdict(config))  # dataclasses
cfg = deadknobs.track(OmegaConf.to_container(config, resolve=True))  # Hydra / OmegaConf
```

In every case, read from the `cfg` that `track` returns. Reads from the original are not seen.

### Use the report in code

```python
summary = deadknobs.report(cfg)
summary.dead  # ('optim.warmup_step', 'eval')
summary.fallbacks[0].key  # 'optim.warmup_steps'
summary.fallbacks[0].did_you_mean  # 'optim.warmup_step'
print(summary)  # plain text
rich.print(summary)  # coloured table
```

## What the report means

| Heading | What happened | What to do |
| --- | --- | --- |
| **DEAD** | Set in the config, never read. A section nobody touched is listed once. | Fix the name, or delete the key. |
| **FALLBACK** | Code asked for a key that isn't there and carried on with a default. A dead knob with a similar name, or the same name in another section, is suggested. | Fix the name if there is a suggestion. Otherwise, check that you want the default. |
| **BULK ONLY** | Seen only through `.items()` or `.values()`. That is how `json.dumps` reads a config, but also how some real code does. | Decide whether that was real use or just logging. |

## API

| Function | What it does |
| --- | --- |
| `track(config, at_exit=False)` | Tracked copy of a dict |
| `report(cfg)` | `Report` with `.dead`, `.bulk_only`, `.fallbacks`; `print()` it |
| `check(cfg, allow=())` | Raise `DeadKnobError` if a knob is dead; `allow` takes keys or whole sections |
| `untrack(cfg)` | Plain dict, without counting as a read |

## Limits

- **Read is not the same as used.** `lr = cfg.lr` followed by ignoring `lr` looks alive.
- `f(**cfg)`, `{**cfg}` and `dict(cfg)` count as reading every key in that dict.
- Reads in other processes (such as spawned `DataLoader` workers) are not seen.
- An OmegaConf key used only through `${interpolation}` is resolved before tracking, so it looks
  dead. Add it to `allow`.
- C extensions that read a dict's memory directly bypass tracking.
- It reports on one run. A knob read only in a branch you didn't take is dead *in that run*.
- Config keys named like dict methods (`items`, `copy`) need `cfg["items"]`.

## Why not strict schemas?

If you can use Pydantic with `extra="forbid"` or Hydra structured configs, do: they
catch misspelled keys at load time. They can't tell you that a correctly spelled,
valid field is no longer read by anything. `deadknobs` catches both, with no schema.

## Develop

```
git clone https://github.com/kantharajucn/deadknobs && cd deadknobs
uv run pytest && uv run mypy src && uv run ruff check .
```

Development uses Python 3.14, which uv downloads if you don't have it. The package itself
supports 3.10 and newer, and pull requests are tested on every version from 3.10 to 3.14.

The website is the static files in `docs/`.

### Releases

Merging a pull request into `main` releases it: tests run, the package goes to PyPI, and the
commit gets a version tag and a GitHub release with notes built from the pull request titles.
Labels on the pull request choose the version:

| Label | Example |
| --- | --- |
| none | 0.1.0 to 0.1.1 |
| `minor` | 0.1.0 to 0.2.0 |
| `major` | 0.1.0 to 1.0.0 |
| `skip-release` | no release |

## License

[MIT](https://github.com/kantharajucn/deadknobs/blob/main/LICENSE). Use it, change it and ship it, including in commercial work, as long as
you keep the copyright notice.
