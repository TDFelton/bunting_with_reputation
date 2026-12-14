"""Phase 3: each hitter's MDP inputs (PLAN 3.1-3.2; D166, D191-D192).

State s = (base-out, b_f, f): 24 x 101 x 2. Hitter features x = (speed, xwOBA, b_s), fixed within his MDP.
- Zone mix by b_f: Test 3's ZoneMix with b = b_s - b0 and d = b_f - b_s, averaged exactly over his lineup slot's 2026
  situations (base-out, inning, score) and his own 2026 batter-hand x pitcher-hand mix (as D150), for each count.
- P(Strategic | b_f', b_s, x, base-out'): Test 1's AlignmentDraw, averaged over his slot's 2026 PAs in each base-out
  state (inning, score; PLAN Test 1 step 6) and his hand mix. The model is a logit with no belief x control terms, so
  logit = hitter-and-belief part + control part, and the average of sigmoids is computed over every combination.
- Rewards R[s, a]: the exact expected RE24 of the PA from pa_chain (SimModels.solve_many with the averaged zones).
Units: beliefs are shares of PAs; rewards are runs per PA.
"""
import numpy as np
import pandas as pd

from buntrl import config
from buntrl.data import BASE_OUT_STATES
from buntrl.pitch_models import COUNTS

FS = ("Normal", "Strategic")
ACTIONS = ("swing", "bunt")


def b_grid() -> np.ndarray:
    """The belief grid: B_MIN to B_MAX in steps of B_STEP (101 points)."""
    n = int(round((config.B_MAX - config.B_MIN) / config.B_STEP)) + 1
    return np.round(config.B_MIN + config.B_STEP * np.arange(n), 10)


def slot_situations(season: int) -> tuple[dict, pd.DataFrame]:
    """Per lineup slot: weighted 2026 situations (base_out, inning, score_diff), at the opponent models' levels; and
    every batter's batter-hand x pitcher-hand PA counts that season."""
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("season", "==", season)],
                         columns=["group", "batter", "lineup_slot", "base_out", "inning", "score_diff", "stand", "p_throws"])
    pa = pa[pa["group"] == "regular"].copy()
    pa["inning"] = pa["inning"].clip(upper=config.ZONE_INNING_CAP)
    pa["score_diff"] = pa["score_diff"].clip(-config.ZONE_SCORE_DIFF_CAP, config.ZONE_SCORE_DIFF_CAP)
    sit = {int(s): g.groupby(["base_out", "inning", "score_diff"]).size().rename("w").reset_index()
           for s, g in pa.groupby("lineup_slot")}
    hands = pa.groupby(["batter", "stand", "p_throws"]).size().rename("w").reset_index()
    return sit, hands


ZONE_REF = {"p_throws": "R", "stand": "R", "lineup_slot": 1, "base_out": BASE_OUT_STATES[0], "inning": 1, "score_diff": 0}


def zone_by_b_f(zm, hitter: dict, sit: pd.DataFrame, hand: pd.DataFrame, season: int) -> np.ndarray:
    """(101 b_f values, 12 counts, 4 zones): the zone mix averaged over the slot's situations and the hitter's hand mix.
    The fitted logits are additive (tests/test_opponent.py), so control offsets from a reference row are exact."""
    from buntrl.opponent import average_softmax
    g = b_grid()
    n = len(g)
    grid_rows = np.repeat(g, len(COUNTS))
    # One-belief zone mix (D212, no extra terms): its single belief column is b = b_f - b0. Two-belief (D186):
    # b = b_s - b0 and the gap d = b_f - b_s.
    one = len(getattr(zm, "extra", ())) == 0
    rows = pd.DataFrame({"b": grid_rows - hitter["b0"] if one else hitter["b_s"] - hitter["b0"],
                         "d": grid_rows - hitter["b_s"],
                         "speed": hitter["speed"], "xwoba": hitter["xwoba"], "season": season,
                         "count": COUNTS * n, **ZONE_REF})
    f = zm.logits(rows).reshape(n, len(COUNTS), len(config.ZONES))
    ref = rows.iloc[[0]].reset_index(drop=True)
    ref_logit = zm.logits(ref)

    def offsets(ctrl: pd.DataFrame) -> np.ndarray:
        r = pd.concat([ref.drop(columns=ctrl.columns)] * len(ctrl), ignore_index=True)
        return zm.logits(pd.concat([r, ctrl.reset_index(drop=True)], axis=1)) - ref_logit

    s_off = offsets(sit[["base_out", "inning", "score_diff"]].assign(lineup_slot=hitter["slot"]))
    h_off = offsets(hand[["stand", "p_throws"]])
    goff = np.concatenate([s_off + h for h in h_off])
    w = np.concatenate([sit["w"].to_numpy(float) / sit["w"].sum() * hw for hw in hand["w"].to_numpy(float) / hand["w"].sum()])
    return average_softmax(f, goff, w)


def p_strategic_by_state(draw, hitter: dict, sit: pd.DataFrame, hand: pd.DataFrame, season: int) -> np.ndarray:
    """(101 b_f values, 24 base-out states): P(Strategic) averaged over the slot's 2026 PAs in each base-out state
    (inning, score) and the hitter's hand mix. Exact average of sigmoids over every combination."""
    m = draw.model
    g = b_grid()
    base = {"b_f": g, "b_s": hitter["b_s"], "speed": hitter["speed"], "xwoba": hitter["xwoba"], "season": season,
            "stand": "R", "lineup_slot": hitter["slot"], "base_out": BASE_OUT_STATES[0], "inning": 1, "score_diff": 0}
    lp_grid = m.design(draw.inputs(pd.DataFrame(base))) @ m.params                       # (101,), reference controls
    ref = pd.DataFrame({k: [v[0] if isinstance(v, np.ndarray) else v] for k, v in base.items()})
    lp_ref = float((m.design(draw.inputs(ref)) @ m.params)[0])
    out = np.empty((len(g), len(BASE_OUT_STATES)))
    hw = hand.groupby("stand")["w"].sum()
    hw = hw / hw.sum()
    for j, bo in enumerate(BASE_OUT_STATES):
        s = sit[sit["base_out"] == bo]
        if s.empty:
            raise ValueError(f"slot {hitter['slot']} has no 2026 PA in {bo}")
        offs, ws = [], []
        for stand, wst in hw.items():
            c = pd.concat([ref] * len(s), ignore_index=True).assign(stand=stand, base_out=bo,
                                                                    inning=s["inning"].to_numpy(), score_diff=s["score_diff"].to_numpy())
            offs.append(m.design(draw.inputs(c)) @ m.params - lp_ref)
            ws.append(s["w"].to_numpy(float) / s["w"].sum() * wst)
        off, w = np.concatenate(offs), np.concatenate(ws)
        out[:, j] = (1.0 / (1.0 + np.exp(-(lp_grid[:, None] + off[None, :])))) @ w
    return out


def rewards(sim, hitter: dict, zone: np.ndarray, actions=(0, 1)) -> np.ndarray:
    """(24 states, 101 b_f, 2 f, 2 actions): exact expected RE24 per PA (runs). actions: which to compute; the
    others are NaN (D217 reuses a version's swing-away rewards when only the bunt pieces changed)."""
    g = b_grid()
    full = pd.MultiIndex.from_product([range(len(BASE_OUT_STATES)), range(len(g)), range(2), range(2)],
                                      names=["s", "k", "f", "a"]).to_frame(index=False)
    keep = full["a"].isin(actions).to_numpy()
    idx = full[keep].reset_index(drop=True)
    d = pd.DataFrame({"state": np.array(BASE_OUT_STATES)[idx["s"]], "f": np.array(FS)[idx["f"]],
                      "action": np.array(ACTIONS)[idx["a"]], "b": 0.0, "speed": hitter["speed"],
                      "xwoba": hitter["xwoba"]})
    d["b_f"] = g[idx["k"].to_numpy()]        # D212: used by the bunt-success adjustments when the simulator has them
    if "theta_fair" in hitter:                # D217: the batter's bunt skill (log-odds of a fair attempt)
        d["theta_fair"] = float(hitter["theta_fair"])
    if "theta_safe" in hitter:                # D240: his safe skill on bunts for a hit (log-odds)
        d["theta_safe"] = float(hitter["theta_safe"])
    d["theta_swing"] = [hitter["theta_swing"]] * len(d)
    d["theta_result"] = [hitter["theta_result"]] * len(d)
    r = sim.solve_many(d, zone=zone[idx["k"].to_numpy()])
    out = np.full(len(full), np.nan)
    out[keep] = r["expected_re24"]
    return out.reshape(len(BASE_OUT_STATES), len(g), 2, 2)
