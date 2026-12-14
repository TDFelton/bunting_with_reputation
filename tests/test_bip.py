"""Tests for buntrl.bip: ball-in-play classes and base-out bookkeeping (1.6a, D110)."""
import pandas as pd
import pytest

from buntrl import config
from buntrl.bip import BIP_CLASSES, INNING_OVER, bip_class, outs, runners


def test_every_event_has_exactly_one_class():
    events = [e for evs in config.BIP_CLASS_EVENTS.values() for e in evs]
    assert len(events) == len(set(events)) and len(BIP_CLASSES) == 8
    got = bip_class(["force_out", "fielders_choice", "fielders_choice_out", "triple_play", "catcher_interf"])
    assert got.tolist() == ["out", "error", "out", "double_play", "error"]   # Thomas's split (D110)


def test_an_unmapped_or_missing_event_raises():
    with pytest.raises(ValueError, match="strikeout"):
        bip_class(["single", "strikeout"])
    with pytest.raises(ValueError, match="missing"):
        bip_class(pd.Series(["single", None]))


def test_runners_and_outs_read_the_label():
    labels = ["___ 0", "1_3 1", "123 2", INNING_OVER]
    assert runners(labels).tolist() == [0, 2, 3, 0]
    assert outs(labels).tolist() == [0, 1, 2, 3]
