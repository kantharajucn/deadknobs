import copy
import json
import pickle
import subprocess
import sys

import pytest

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
