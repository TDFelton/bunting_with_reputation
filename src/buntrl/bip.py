"""Swing-away balls in play (PLAN 1.6; docs/doc.md D109-): outcome classes and base-out bookkeeping.

A ball in play's class comes from its final pitch's `events` (config.BIP_CLASS_EVENTS, D110). Runner advancement
starts from the base-out state at the ball-in-play pitch and counts only that pitch's runs (D109 Q3), so steals and
wild pitches earlier in the PA stay out of it (they are measured in 1.6d).
"""
import numpy as np
import pandas as pd

from buntrl import config

BIP_CLASSES = tuple(config.BIP_CLASS_EVENTS)
EVENT_TO_CLASS = {e: c for c, events in config.BIP_CLASS_EVENTS.items() for e in events}
INNING_OVER = "end"   # end state when the play ended the half-inning (or the game)


def bip_class(events) -> pd.Series:
    """Each ball in play's class; an event outside config.BIP_CLASS_EVENTS raises an error."""
    events = pd.Series(events)
    unknown = sorted(set(events.dropna()) - set(EVENT_TO_CLASS)) + (["<missing>"] if events.isna().any() else [])
    if unknown:
        raise ValueError(f"events with no ball-in-play class: {unknown}")
    return events.map(EVENT_TO_CLASS)


def runners(base_out) -> np.ndarray:
    """Runners on base in a base-out label like '1_3 1' (data.base_out_state); INNING_OVER gives 0."""
    s = pd.Series(base_out).astype(str)
    return np.where(s == INNING_OVER, 0, s.str[:3].str.count(r"\d"))


def outs(base_out) -> np.ndarray:
    """Outs in a base-out label; INNING_OVER counts as 3."""
    s = pd.Series(base_out).astype(str)
    return np.where(s == INNING_OVER, 3, pd.to_numeric(s.str[-1], errors="coerce")).astype(int)
