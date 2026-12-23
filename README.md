# deadknobs

**Find the hyperparameters in your config that silently do nothing.**

Your YAML says `warmup_step: 100`. Your code says `cfg.get("warmup_steps", 0)`.
Nothing crashes. You sweep warmup over three values, compare the runs, and
write down a conclusion about a knob that was never connected.

`deadknobs` wraps your config dict, watches what gets read, and tells you.
Pure Python, no dependencies.

## See it

`python examples/sweep.py`:

```
warmup_step=0    loss=0.3415
warmup_step=10   loss=0.3415
warmup_step=100  loss=0.3415

deadknobs report
DEAD: set in config, never read (2)
  optim.warmup_step
  optim.grad_clip
FALLBACK: not in config, code used a default (1)
  optim.warmup_steps -> 0  (examples/sweep.py:11)  <- did you mean 'optim.warmup_step'?
```

## Use it

```python
import deadknobs

cfg = deadknobs.track(yaml.safe_load(open("config.yaml")), at_exit=True)
```

`cfg` is still a `dict`, with attribute access (`cfg.optim.lr`) added. The report
prints to stderr when the run ends. It is skipped if the run crashed.

To avoid finding out after 12 hours of training, check after the first step:

```python
if step == 0:
    deadknobs.check(cfg, allow=("eval",))  # raises DeadKnobError; "eval" is read later
```

| Function | What it does |
| --- | --- |
| `track(config, at_exit=False)` | Tracked copy of a dict |
| `report(cfg)` | `Report` with `.dead`, `.bulk_only`, `.fallbacks`; `print()` it |
| `check(cfg, allow=())` | Raise if a knob is dead; `allow` takes keys or whole sections |
| `untrack(cfg)` | Plain dict, without counting as a read |

Using something other than a dict? Convert first:

```python
deadknobs.track(vars(parser.parse_args()))  # argparse
deadknobs.track(OmegaConf.to_container(cfg, resolve=True))  # Hydra / OmegaConf
```

## What the report means

- **DEAD**: set in the config, never read. A section nobody touched is listed once.
- **FALLBACK**: code asked for a key that isn't there and carried on with a default.
  If a dead knob has a similar name, or the same name in another section, it is suggested.
- **BULK ONLY**: seen only through `.items()` or `.values()`. That is how
  `json.dumps` reads a config, but also how some real code does, so you decide.

## Limits

- **Read is not the same as used.** `lr = cfg.lr` followed by ignoring `lr` looks alive.
- `f(**cfg)`, `{**cfg}` and `dict(cfg)` count as reading every key in that dict. Pass
  `deadknobs.untrack(cfg)` to loggers, checkpoints and `yaml.safe_dump`.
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
uv run pytest && uv run mypy src && uv run ruff check .
```

MIT licensed.
