import copy
import io
import json
import os
import pickle
import subprocess
import sys

import pytest
from rich.console import Console

import deadknobs


def _config() -> dict:
    return {
        "lr": 0.1,
        "warmup_step": 500,
        "optim": {"name": "adamw", "wd": 0.01},
        "layers": [{"dim": 8}, {"dim": 16}],
    }


def test_typo_is_reported_dead_and_linked_to_the_fallback_it_caused() -> None:
    cfg = deadknobs.track(_config())
    assert cfg.get("warmup_steps", 0) == 0
    summary = deadknobs.report(cfg)
    assert "warmup_step" in summary.dead
    (fallback,) = summary.fallbacks
    assert (fallback.key, fallback.default) == ("warmup_steps", "0")
    assert fallback.did_you_mean == "warmup_step"
    assert "test_deadknobs.py:" in fallback.site


def test_key_in_the_wrong_section_is_suggested() -> None:
    cfg = deadknobs.track(_config())
    assert cfg.optim.get("lr", 1.0) == 1.0
    assert deadknobs.report(cfg).fallbacks[0].did_you_mean == "lr"


def test_untouched_section_is_one_finding_and_touched_section_lists_its_keys() -> None:
    cfg = deadknobs.track(_config())
    assert deadknobs.report(cfg).dead == (
        "lr", "warmup_step", "optim", "layers",
    )  # fmt: skip
    assert cfg.optim.name == "adamw"
    assert cfg["layers"][1]["dim"] == 16
    assert deadknobs.report(cfg).dead == ("lr", "warmup_step", "optim.wd", "layers[0].dim")


def test_logging_the_config_does_not_hide_dead_knobs() -> None:
    cfg = deadknobs.track(_config())
    assert json.loads(json.dumps(cfg)) == _config()
    summary = deadknobs.report(cfg)
    assert summary.dead == ()
    assert "optim.wd" in summary.bulk_only
    assert "lr" in summary.bulk_only

    cfg = deadknobs.track(_config())
    repr(cfg)
    assert deadknobs.untrack(cfg) == _config()
    assert type(deadknobs.untrack(cfg)["layers"][0]) is dict
    assert len(deadknobs.report(cfg).dead) == 4


def test_kwargs_expansion_counts_as_reading() -> None:
    cfg = deadknobs.track(_config())
    assert dict(**cfg.optim) == {"name": "adamw", "wd": 0.01}
    assert deadknobs.report(cfg).dead == ("lr", "warmup_step", "layers")


@pytest.mark.parametrize(
    "derive",
    [
        lambda cfg: cfg.copy(),
        copy.copy,
        copy.deepcopy,
        lambda cfg: cfg | {"extra": 1},
        lambda cfg: {"extra": 1} | cfg,
    ],
)
def test_reads_through_copies_and_merges_count(derive) -> None:
    cfg = deadknobs.track(_config())
    derived = derive(cfg)
    assert len(deadknobs.report(cfg).dead) == 4
    assert (derived.lr, derived.optim.wd) == (0.1, 0.01)
    assert deadknobs.report(cfg).dead == ("warmup_step", "optim.name", "layers")


def test_popped_section_is_still_tracked() -> None:
    cfg = deadknobs.track(_config())
    optim = cfg.pop("optim")
    assert optim.pop("name") == "adamw"
    assert "optim" not in dict(cfg)
    assert "optim.wd" in deadknobs.report(cfg).dead
    with pytest.raises(KeyError):
        cfg.pop("nope")


def test_behaves_like_the_dict_it_replaces() -> None:
    original = _config()
    cfg = deadknobs.track(original)
    cfg.lr = 5
    cfg["new"] = 1
    assert (cfg["lr"], cfg.new, original["lr"]) == (5, 1, 0.1)
    del cfg.new
    assert "new" not in cfg
    assert not hasattr(cfg, "nope")
    with pytest.raises(KeyError):
        cfg["nope"]
    assert pickle.loads(pickle.dumps(cfg)).optim.name == "adamw"
    with pytest.raises(TypeError, match="needs a dict"):
        deadknobs.track([1])  # type: ignore[arg-type]


def test_check_raises_unless_dead_knobs_are_allowed() -> None:
    cfg = deadknobs.track(_config())
    assert (cfg.lr, cfg.optim.name) == (0.1, "adamw")
    with pytest.raises(deadknobs.DeadKnobError, match="warmup_step"):
        deadknobs.check(cfg, allow=("optim", "layers"))
    deadknobs.check(cfg, allow=("optim", "layers", "warmup_step"))


@pytest.mark.parametrize(("ending", "reported"), [("", True), ("raise ValueError", False)])
def test_exit_report_is_printed_unless_the_run_crashed(ending: str, reported: bool) -> None:
    script = f"import deadknobs\ndeadknobs.track({{'lr': 1}}, at_exit=True)\n{ending}"
    finished = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert ("deadknobs report" in finished.stderr) is reported


def _drawn_by_rich(summary: deadknobs.Report, width: int = 200) -> str:
    console = Console(file=io.StringIO(), width=width)
    console.print(summary)
    return console.file.getvalue()


def test_rich_table_has_every_finding() -> None:
    cfg = deadknobs.track(_config())
    cfg.get("warmup_steps", 0)
    dict(cfg.optim.items())
    table = _drawn_by_rich(deadknobs.report(cfg))
    rows = [[cell.strip() for cell in line.split("│")[1:-1]] for line in table.splitlines()]
    found = {row[1]: (row[0], row[2]) for row in rows if len(row) == 3}
    assert found["warmup_step"] == ("DEAD", "set in config, never read")
    assert found["optim.wd"] == ("BULK ONLY", "maybe just logging")
    finding, explanation = found["warmup_steps"]
    assert finding == "FALLBACK"
    assert explanation.startswith("used 0, did you mean warmup_step? (")
    assert "test_deadknobs.py:" in explanation


def test_rich_table_shows_keys_that_look_like_markup_and_never_cuts_long_ones() -> None:
    long_key = "k" * 120
    table = _drawn_by_rich(deadknobs.report(deadknobs.track({"[red]x": 1, long_key: 2})), width=60)
    assert "[red]x" in table
    assert table.replace("deadknobs", "").count("k") == 120


def test_rich_says_all_clear() -> None:
    assert _drawn_by_rich(deadknobs.report(deadknobs.track({}))) == "deadknobs: all clear\n"


@pytest.mark.parametrize(
    ("setup", "terminal", "table"),
    [
        ("", True, True),
        ("", False, False),  # logs and pipes keep the plain text, which is easy to grep
        ("import sys; sys.modules['rich'] = sys.modules['rich.console'] = None", True, False),
    ],
    ids=["terminal", "piped", "rich not installed"],
)
def test_exit_report_is_a_table_only_in_a_terminal_with_rich(
    setup: str, terminal: bool, table: bool
) -> None:
    script = f"{setup}\nimport deadknobs\ndeadknobs.track({{'lr': 1}}, at_exit=True)"
    env = {k: v for k, v in os.environ.items() if k not in ("FORCE_COLOR", "TTY_COMPATIBLE")}
    env |= {"FORCE_COLOR": "1"} if terminal else {}  # how Rich is told to act as in a terminal
    finished = subprocess.run([sys.executable, "-c", script], capture_output=True, env=env)
    printed = finished.stderr.decode()
    assert "lr" in printed
    assert "Traceback" not in printed
    assert ("DEAD: set in config, never read (1)" in printed) is not table
