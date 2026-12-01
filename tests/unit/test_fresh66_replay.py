from pathlib import Path
import runpy

import pytest


RUN = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "run_fresh66_blind.py"))


@pytest.mark.parametrize(("times", "reason"), [
    ((4.,3.8,.2,5.25),None),
    ((4.,4.01,.2,5.25),"reply_after_anchor_ingress"),
    ((4.,3.8,.5,5.25),"fast_exhausted_frame_budget"),
    ((4.,3.8,.4,4.8),"outside_reaction_lead"),
    ((5.9,3.8,.2,6.8),"expired_wall_age"),
])
def test_precommitted_wall_budget_exposes_insufficient_lead(times,reason):
    assert RUN["early_budget_status"](*times)==reason


@pytest.mark.parametrize("value", [float("nan"),float("inf"),-.1,True,"3.8"])
def test_elapsed_clock_must_be_a_finite_nonnegative_duration(value):
    with pytest.raises(ValueError,match="wall-clock"):
        RUN["early_budget_status"](4.,value,.2,5.25)


def test_checkpoint_cannot_replace_the_first_sealed_receipt(tmp_path):
    p=tmp_path/"proof.json"
    assert RUN["seal"](p,{"answer":"hold"})
    with pytest.raises(FileExistsError):
        RUN["seal"](p,{"answer":"brake"})
    assert RUN["read"](p,4096)[0]=={"answer":"hold"}


def test_incomplete_early_sequence_never_reads_any_camera():
    def unavailable(*_):
        raise AssertionError("an absent early frame was invented")
    early=[{"phase":"early_history","status":"missing"},{"phase":"early_request","status":"missing"}]
    assert RUN["compute_early"](None,early,unavailable)=={"status":"missing_early_history"}
    with pytest.raises(ValueError,match="exactly two"):
        RUN["compute_early"](None,[*early,{"phase":"intermediate","status":"available"}],unavailable)
