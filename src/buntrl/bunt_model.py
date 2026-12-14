"""The bunt pieces of the PA simulator, loaded for use (PLAN 1.7; docs/doc.md D125-D133).

A bunt PA (PLAN 1.7): its first attempt comes at a count drawn from first_count_probs(state); each attempt is a
fair, foul or missed bunt by attempt_probs(state, zone, count); a foul or missed bunt with two strikes is a strikeout
(STRIKEOUT_ON_TWO_STRIKES); after a failed attempt each pitch is another attempt, a take or a swing by
after_probs(state, zone, count), takes and swings following 1.5 (swing_away); both depend on the start state's
situation group (D144); a fair bunt's class comes from
outcome_probs(state, speed, alignment) and its runners from advancement(state, class).
This module reads the tables 1.7a-1.7d wrote and copies nothing (as D107). Units: probabilities; runs in runs;
speed in ft/s.
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from buntrl import config
from buntrl.bunts import (AFTER_ATTEMPT_ACTIONS, ALIGNMENTS, ATTEMPT_RESULTS, BUNT_CLASSES, SITUATIONS, SPEED_GROUPS,
                          situation, speed_group)
from buntrl.data import BASE_OUT_STATES
from buntrl.pitch_models import COUNTS, N_CELLS, cell_index

STRIKEOUT_ON_TWO_STRIKES = ("foul_bunt", "missed_bunt")   # PLAN 1.7 step 2; checked in 1.7a (D126)


@dataclass(frozen=True)
class BuntModel:
    first_counts: np.ndarray     # (24 states, 12 counts)
    attempt: np.ndarray          # (3 situations x 48 zone x count cells, ATTEMPT_RESULTS), bunts.situation_cells order
    after: np.ndarray            # (3 x 48 cells, AFTER_ATTEMPT_ACTIONS)
    outcome: np.ndarray          # (24 x 3 x 2 cells, BUNT_CLASSES), bunts.fair_bunt_cells order
    advancement: dict            # (state, class) -> DataFrame of end_state, runs, prob
    speed_cuts: list             # tercile cut points, ft/s

    def first_count_probs(self, state: str) -> pd.Series:
        return pd.Series(self.first_counts[BASE_OUT_STATES.index(state)], index=COUNTS)

    def _rows(self, state: str) -> slice:
        s = SITUATIONS.index(str(situation([state])[0]))
        return slice(s * N_CELLS, (s + 1) * N_CELLS)

    def attempt_cells(self, state: str) -> np.ndarray:
        """(48 zone x count cells, ATTEMPT_RESULTS) for the situation of this start state (D144)."""
        return self.attempt[self._rows(state)]

    def after_cells(self, state: str) -> np.ndarray:
        """(48 cells, AFTER_ATTEMPT_ACTIONS) for the situation of this start state (D144)."""
        return self.after[self._rows(state)]

    def attempt_probs(self, state: str, zone: str, count: str) -> pd.Series:
        return pd.Series(self.attempt_cells(state)[cell_index([zone], [count])[0]], index=ATTEMPT_RESULTS)

    def after_probs(self, state: str, zone: str, count: str) -> pd.Series:
        return pd.Series(self.after_cells(state)[cell_index([zone], [count])[0]], index=AFTER_ATTEMPT_ACTIONS)

    def outcome_probs(self, state: str, speed: float, alignment: str) -> pd.Series:
        """Fair-bunt class probabilities for a hitter of this as-of speed (ft/s) against this alignment."""
        group = str(speed_group([speed], self.speed_cuts)[0])
        cell = ((BASE_OUT_STATES.index(state) * len(SPEED_GROUPS) + SPEED_GROUPS.index(group)) * len(ALIGNMENTS)
                + ALIGNMENTS.index(alignment))
        return pd.Series(self.outcome[cell], index=BUNT_CLASSES)

    def advancement_probs(self, state: str, bunt_class: str) -> pd.DataFrame:
        """(end_state, runs, prob) after a fair bunt of this class; KeyError if the class is impossible there."""
        return self.advancement[(state, bunt_class)]


def _matrix(t: pd.DataFrame, row_keys: list, classes, class_col: str = "class") -> np.ndarray:
    """A long table's prob column as (rows, classes), rows in row_keys order, after checking every row is there."""
    wide = t.pivot_table(index=list(t.columns.drop([class_col, "prob"])), columns=class_col, values="prob")
    wide = wide.reindex(pd.MultiIndex.from_tuples(row_keys) if isinstance(row_keys[0], tuple) else row_keys)
    if wide.isna().any().any():
        raise ValueError("a row or class is missing from the saved table")
    return wide[list(classes)].to_numpy()


PITCH_VERSIONS = ("current", "d145", "d142")   # the bunt pitch pieces of the simulator now, after D145, at D142 (D153)


def load(raw: bool = False, pitch_version: str = "current") -> BuntModel:
    """The 2023-2025 bunt pieces (1.7b-1.7d). raw=True (the held-out check, D133, D151) replaces the shrunk rates of
    the first-attempt count, attempt result, after-attempt action and fair-bunt class with each cell's own raw rates;
    a cell with no data keeps its shrunk value, which for an empty cell is exactly its parent's rates. Runner
    advancement is the same in both."""
    fc = pd.read_csv(config.FIRST_ATTEMPT_COUNTS_FILE)
    pm = pd.read_csv(config.BUNT_PITCH_MODELS_SITUATION_FILE)     # D144; 1.7c's zone x count file is kept, unused
    oc = pd.read_csv(config.BUNT_OUTCOMES_FILE)
    if raw:
        fc = fc.assign(prob=fc["raw"].fillna(fc["prob"]))     # pas counts PAs at that count: raw 0 is a real raw rate
        pm = pm.assign(prob=pm["raw"].where(pm["pitches"] > 0, pm["prob"]))
        oc = oc.assign(prob=(oc["bunts"] / oc["cell_bunts"]).where(oc["cell_bunts"] > 0, oc["prob"]))
    first = fc.pivot(index="start_state", columns="count", values="prob").reindex(index=BASE_OUT_STATES, columns=COUNTS)
    cells = [(s, z, c) for s in SITUATIONS for z in config.ZONES for c in COUNTS]
    cols = ["situation", "zone", "count", "class", "prob"]
    att = _matrix(pm[pm["model"] == "attempt"][cols], cells, ATTEMPT_RESULTS)
    aft = _matrix(pm[pm["model"] == "after"][cols], cells, AFTER_ATTEMPT_ACTIONS)
    # Earlier versions, for the D153 comparison: d145 = situation pieces without the after-attempt strikes level
    # (D144); d142 = 1.7c's zone x count pieces, the same in every situation.
    if pitch_version == "d145":
        aft = _matrix(pd.read_csv(config.BUNT_AFTER_D144_FILE)[cols], cells, AFTER_ATTEMPT_ACTIONS)
    elif pitch_version == "d142":
        old = pd.read_csv(config.BUNT_PITCH_MODELS_FILE)
        zc = [(z, c) for z in config.ZONES for c in COUNTS]
        att = np.tile(_matrix(old[old["model"] == "attempt"][["zone", "count", "class", "prob"]], zc, ATTEMPT_RESULTS), (len(SITUATIONS), 1))
        aft = np.tile(_matrix(old[old["model"] == "after"][["zone", "count", "class", "prob"]], zc, AFTER_ATTEMPT_ACTIONS), (len(SITUATIONS), 1))
    elif pitch_version != "current":
        raise ValueError(f"pitch_version must be one of {PITCH_VERSIONS}")
    keys = [(s, sp, al) for s in BASE_OUT_STATES for sp in SPEED_GROUPS for al in ALIGNMENTS]
    out = _matrix(oc[["start_state", "speed_group", "alignment", "class", "prob"]], keys, BUNT_CLASSES)
    adv = pd.read_csv(config.BUNT_ADVANCEMENT_FILE)
    advancement = {k: g[["end_state", "runs", "prob"]].reset_index(drop=True)
                   for k, g in adv.groupby(["start_state", "bip_class"])}
    cuts = json.loads(config.BUNT_TABLE_CHECKS_FILE.read_text())["speed_tercile_cuts_ft_per_s"]
    return BuntModel(first_counts=first.to_numpy(), attempt=att, after=aft, outcome=out, advancement=advancement,
                     speed_cuts=cuts)


def _shift(p: np.ndarray, j: int, delta) -> np.ndarray:
    """Add delta to the log-odds of column j of probability rows p (last axis); the other columns are rescaled in
    proportion so each row still sums to 1. Rows with p[j] at 0 or 1 are left as they are."""
    p = np.array(p, float)
    pj = p[..., j]
    ok = (pj > 0) & (pj < 1)
    lo = np.log(np.where(ok, pj, 0.5) / (1 - np.where(ok, pj, 0.5))) + delta
    new = np.where(ok, 1 / (1 + np.exp(-lo)), pj)
    scale = np.where(ok, (1 - new) / np.where(ok, 1 - pj, 1.0), 1.0)
    out = p * scale[..., None]
    out[..., j] = new
    return out


def load_success_adjustment() -> dict:
    """D212: the fitted bunt-success slopes by situation group (results/phase3/bunt_success_fit.json); {} if not fitted."""
    if not config.BUNT_SUCCESS_JSON.exists():
        return {}
    return {g: v["adjustment"] for g, v in json.loads(config.BUNT_SUCCESS_JSON.read_text())["groups"].items()}


def adjust_for_success(attempt: np.ndarray, fair_class: np.ndarray, state: str, b_f: float, speed: float,
                       adj: dict) -> tuple[np.ndarray, np.ndarray]:
    """D207 / D212: shift P(fair) on each attempt by the hitter's recent bunt share b_f and speed (ft/s), and P(safe)
    given a fair bunt by b_f, in the start state's situation group; slopes only, about the fitting means (the fitted
    intercepts were near 0, so the cells' averages are kept). A situation without fitted slopes (squeeze) is unchanged.
    b_f is extended linearly beyond the data (Thomas, D207)."""
    g = adj.get(str(situation([state])[0]))
    if not g:
        return attempt, fair_class
    d_fair = g["fair_b_f"] * (b_f - g["fair_center_b_f"]) + g["fair_speed"] * (speed - g["fair_center_speed"])
    d_safe = g["safe_b_f"] * (b_f - g["safe_center_b_f"])
    return (_shift(attempt, ATTEMPT_RESULTS.index("fair_bunt"), d_fair),
            _shift(fair_class, BUNT_CLASSES.index("safe"), d_safe))


def pooled_outcomes() -> dict:
    """D223: fair-bunt class probabilities per (start state, alignment), pooled over the three speed groups (weighted by
    each group's bunts; equal weights when a cell has none)."""
    oc = pd.read_csv(config.BUNT_OUTCOMES_FILE)
    out = {}
    for (s, a), g in oc.groupby(["start_state", "alignment"]):
        w = g.groupby("speed_group")["cell_bunts"].first()
        w = w / w.sum() if w.sum() > 0 else pd.Series(1.0 / len(w), index=w.index)
        p = g.pivot(index="speed_group", columns="class", values="prob").reindex(columns=list(BUNT_CLASSES)).fillna(0.0)
        out[(s, a)] = (p.mul(w.reindex(p.index), axis=0)).sum(axis=0).to_numpy(float)
    return out


def speed_safe(state: str, alignment: str, speed: float, pooled: dict, adj: dict) -> np.ndarray:
    """D223: a bunt for a hit's fair-bunt classes: the speed-pooled cell with P(safe)'s log-odds shifted by
    adj['level'] + adj['beta'] (speed - adj['mean_speed']) (beta borrowed from third-base-side grounders, so safe rises
    with speed); the other classes rescaled in proportion."""
    return _shift(pooled[(state, alignment)], BUNT_CLASSES.index("safe"),
                  adj["level"] + adj["beta"] * (speed - adj["mean_speed"]))


def third_base_depth(state: str, speed: float, xwoba: float, b_f: float, dep: dict) -> float:
    """D238: how many feet deeper (+) or closer (-) the third baseman plays because of who is batting, against a hitter
    of dep['speed0'] ft/s, dep['xwoba0'] and b_f = 0 in the same situation. Closer as sqrt(b_f) rises, with a slope per
    runner group (bases empty / first only / other), as fitted on Savant's start positions (D237).
    With dep['own_sqrt_b_f'] (D253): the between-hitter slope applies at the hitter's own usual sqrt(b_f), dep['s'], plus his own
    difference dep['u'] (feet); from there the third baseman moves by the smaller same-hitter slope, in as b_f rises and back as it
    falls. SimModels.for_hitter fills in s and u."""
    g = {"___": "0", "1__": "1"}.get(state[:3], "27")
    if "own_sqrt_b_f" in dep:
        if "s" not in dep:
            raise ValueError("this depth model is per hitter: use SimModels.for_hitter (D253)")
        return (dep["speed"] * (speed - dep["speed0"]) + dep["xwoba"] * (xwoba - dep["xwoba0"]) + dep["sqrt_b_f"][g] * dep["s"] + dep["u"]
                + dep["own_sqrt_b_f"][g] * (np.sqrt(b_f) - dep["s"]))
    return (dep["speed"] * (speed - dep["speed0"]) + dep["xwoba"] * (xwoba - dep["xwoba0"])
            + dep["sqrt_b_f"][g] * np.sqrt(b_f))


def pooled_safe(state: str, alignment: str, speed: float, pooled: dict, adj: dict, b_f: float = float("nan"),
                xwoba: float = float("nan"), theta_safe: float = float("nan")) -> np.ndarray:
    """D224 (Thomas, option a): a non-squeeze fair bunt's classes in two steps. (1) P(batter safe) is one rate for all
    non-squeeze bunts, sacrifices and bunts for a hit alike: sigmoid(level + strategic [alignment is Strategic] +
    beta (speed - mean_speed)), beta borrowed from third-base-side grounders (D223). (2) If he is out, what happens to
    the runners (sac, out, lead runner out, double play) is the state's speed-pooled cell without safe, renormalized.
    D225 (Thomas, option 2): with adj['level_by_situation'], the level is the start state's situation group's own
    (sacrifice or bunt for a hit); the speed slope and the Strategic effect stay shared.
    D238 (Thomas): with adj['depth'], the third baseman's predicted depth at this b_f shifts P(safe), so a hitter who
    bunts more draws him in and is safe less often; b_f and xwoba are then required.
    D240 (Thomas): theta_safe, the batter's safe skill, adds to the log-odds on bunts for a hit only (NaN = none)."""
    si = BUNT_CLASSES.index("safe")
    level = adj.get("level_by_situation", {}).get(str(situation([state])[0]), adj.get("level"))
    p = np.array(pooled[(state, alignment)], float)
    rest = p.copy()
    rest[si] = 0.0
    if rest.sum() <= 0:                                        # no recorded out outcome in this cell: a plain out
        rest[BUNT_CLASSES.index("out")] = 1.0
    rest = rest / rest.sum()
    z = level + adj["strategic"] * (alignment == "Strategic") + adj["beta"] * (speed - adj["mean_speed"])
    if not np.isnan(theta_safe) and str(situation([state])[0]) == "bunt_for_hit":
        z += theta_safe
    if "depth" in adj:
        if np.isnan(b_f) or np.isnan(xwoba):
            raise ValueError("this bunt safe model needs b_f and xwoba (D238)")
        z += adj["depth"]["per_ft"] * third_base_depth(state, speed, xwoba, b_f, adj["depth"])
    ps = 1.0 / (1.0 + np.exp(-z))
    out = rest * (1 - ps)
    out[si] = ps
    return out
