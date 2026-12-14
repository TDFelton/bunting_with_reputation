"""PLAN 1.8d-1: the simulator against real 2026 PAs (held out; every piece fitted on 2023-2025, A9).

Each 2026 regular-season PA inside the simulator (every pitch located, a first-pitch alignment) is solved exactly
(pa_chain.SimModels.solve_many) for the action actually taken (bunt if the PA had a bunt attempt, else swing), using
only what was known before it started (D054): its start state and first-pitch alignment, b entering it (rho = 0.03,
1.8a), the hitter's as-of speed and xwOBA (validation columns, 1.2), his similar-hitters shifts (1.5c-3) and the
zone mix's controls from the PA itself (pitcher hand from its first pitch, batter hand, lineup slot, inning, score;
the main version of D137). New hitters' PAs before a first speed are left out (D105 Q6), and so are PAs ending in
an intentional walk (D149).

Actual endings: a fair bunt takes its class (bunts.bunt_class); a two-strike foul or missed bunt is a bunt
strikeout; otherwise strikeouts, walks and HBPs by config.VALIDATION_*_EVENTS and balls in play by bip.bip_class;
anything else is "other" and counted. Actual pitches are pitch-table rows (from the first attempt on for bunt PAs).

Tables (results/phase1/validation_2026_*): ending shares, predicted (mean probability) vs. actual, with
SE = sqrt(sum p(1-p)) / N and z; pitches per PA; how often each count is reached (swing-away PAs); expected RE24
vs. the real pa_run_value by start state and by deciles of speed and xwOBA; bunt metrics by situation.
Per-PA predictions: data/derived/validation_2026_predictions.parquet.
Usage: python scripts/phase1_validation.py [--quick] [--resume]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.bip import EVENT_TO_CLASS, bip_class  # noqa: E402
from buntrl.bunts import bunt_class, situation  # noqa: E402
from buntrl.data import BASE_OUT_STATES, PA_KEY  # noqa: E402
from buntrl.pa_chain import BB, BIP0, BUNT0, ENDINGS, HBP, K, KB, SimModels  # noqa: E402
from buntrl.pitch_models import COUNTS  # noqa: E402
from buntrl.swing_away import thetas_2026  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402

OTHER = "other"
SEASON = [("season", "==", config.VALIDATION_SEASON)]


def suffixed(path: Path, quick: bool, averaged: bool = False) -> Path:
    tag = ("_averaged" if averaged else "") + ("_quick" if quick else "")
    return path.with_name(f"{path.stem}{tag}{path.suffix}")


# --- The lineup-slot-averaged zone mix (D137 sensitivity; Thomas's H2 and L2, D150) ---------------------------------

ZONE_CONTROLS = ["p_throws", "stand", "lineup_slot", "base_out", "inning", "score_diff"]
# Any valid levels work as the reference: the logits are additive, so offsets from it are exact (tests/test_opponent.py).
REFERENCE = {"p_throws": "R", "stand": "R", "lineup_slot": 1, "base_out": BASE_OUT_STATES[0], "inning": 1, "score_diff": 0}


def averaged_zone(pa: pd.DataFrame, zm) -> tuple[np.ndarray, dict]:
    """(N, 12 counts, 4 zones): each PA's zone mix averaged over the 2026 regular-season situations of its own
    lineup slot (base-out, inning, score; L2) and, independently, over its batter's own 2026 mix of batter hand and
    pitcher hand (H2). b, speed, xwOBA and the count stay the PA's own. Exact: logit = batter-and-count part +
    control offsets, and opponent.average_softmax sums the softmax over every weighted combination."""
    from buntrl.opponent import average_softmax
    allpa = pd.read_parquet(config.PA_TABLE_FILE, filters=SEASON,
                            columns=["group", "batter", "lineup_slot", "base_out", "inning", "score_diff", "stand", "p_throws"])
    allpa = allpa[allpa["group"] == "regular"].copy()
    allpa["inning"] = allpa["inning"].clip(upper=config.ZONE_INNING_CAP)          # the zone mix's own levels (opponent)
    allpa["score_diff"] = allpa["score_diff"].clip(-config.ZONE_SCORE_DIFF_CAP, config.ZONE_SCORE_DIFF_CAP)

    n = len(pa)
    rows = pa.loc[pa.index.repeat(len(COUNTS)), ["b", "speed", "xwoba"]].reset_index(drop=True)
    rows = rows.assign(count=COUNTS * n, **REFERENCE)
    f = zm.logits(rows).reshape(n, len(COUNTS), len(config.ZONES))            # PA features and count, reference controls
    ref = pd.DataFrame([{**pa.iloc[0][["b", "speed", "xwoba"]].to_dict(), "count": COUNTS[0], **REFERENCE}])
    ref_logit = zm.logits(ref)

    def offsets(ctrl: pd.DataFrame) -> np.ndarray:
        r = pd.concat([ref.drop(columns=ctrl.columns)] * len(ctrl), ignore_index=True)
        return zm.logits(pd.concat([r, ctrl.reset_index(drop=True)], axis=1)) - ref_logit

    sit = {}
    for slot, g in allpa.groupby("lineup_slot"):
        w = g.groupby(["base_out", "inning", "score_diff"]).size()
        ctrl = w.index.to_frame(index=False).assign(lineup_slot=int(slot))
        sit[int(slot)] = (offsets(ctrl), (w / w.sum()).to_numpy())
    hw = allpa.groupby(["batter", "stand", "p_throws"]).size()
    hands = hw.index.to_frame(index=False)[["stand", "p_throws"]].drop_duplicates().reset_index(drop=True)
    hand_off = dict(zip(map(tuple, hands.to_numpy()), offsets(hands)))

    out = np.empty_like(f)
    block = config.VALIDATION_ZONE_ROWS_PER_BLOCK // len(COUNTS)
    for (slot, batter), idx in pa.groupby(["lineup_slot", "batter"]).indices.items():
        g_sit, w_sit = sit[int(slot)]
        mix = hw.loc[batter] / hw.loc[batter].sum()
        g = np.concatenate([g_sit + hand_off[h] for h in mix.index])        # situation x hand combinations
        w = np.concatenate([w_sit * v for v in mix.to_numpy()])
        for s in range(0, len(idx), block):
            out[idx[s:s + block]] = average_softmax(f[idx[s:s + block]], g, w)
    info = {"situations_per_slot": {k: len(v[1]) for k, v in sit.items()},
            "hand_combinations_seen": len(hands), "batter_slot_groups": len(pa.groupby(["lineup_slot", "batter"]))}
    return out, info


# --- Inputs ----------------------------------------------------------------------------------------------------------

def load_pas() -> tuple[pd.DataFrame, dict]:
    """Every validated PA with its pre-PA inputs and its actual ending, pitches and run value."""
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=SEASON,
                         columns=PA_KEY + ["group", "batter", "base_out", "alignment", "stand", "lineup_slot", "inning",
                                           "score_diff", "bunt_attempt", "bunt_class", "events", "pa_run_value"])
    pa = pa[pa["group"] == "regular"].drop(columns="group")
    pt = pd.read_parquet(config.PITCH_TABLE_FILE, filters=SEASON,
                         columns=PA_KEY + ["group", "pitch_number", "count", "p_throws", "in_simulator"])
    pt = pt[pt["group"] == "regular"].sort_values(PA_KEY + ["pitch_number"])
    for t in (pa, pt):
        for c in PA_KEY:
            t[c] = t[c].astype("int64")
    sim_pa = pt.groupby(PA_KEY)["in_simulator"].all()
    first = pt.groupby(PA_KEY).first()[["p_throws"]]
    counts = {"pas_regular": len(pa), "pas_without_pitch_rows": int((~pa.set_index(PA_KEY).index.isin(sim_pa.index)).sum()),
              "pas_with_unlocated_pitch_or_no_alignment": int((~sim_pa).sum())}
    pa = pa.join(sim_pa.rename("in_sim"), on=PA_KEY).join(first, on=PA_KEY)
    pa = pa[pa["in_sim"].fillna(False).astype(bool)].drop(columns="in_sim")
    counts["pas_in_simulator"] = len(pa)
    dropped = pa["events"].isin(config.VALIDATION_DROP_EVENTS)
    counts["pas_left_out_intentional_walk"] = int(dropped.sum())     # D149: the simulator has no intentional walks
    pa = pa[~dropped]

    ids, th_s, th_r = thetas_2026(config.VALIDATION_SHIFT_TARGET)
    ids = ids.assign(theta_swing=list(th_s), theta_result=list(th_r))[PA_KEY + ["source", "theta_swing", "theta_result"]]
    pa = pa.merge(ids, on=PA_KEY, how="left", validate="1:1")
    assert pa["source"].notna().all(), "a 2026 PA has no shift row"
    counts["pas_by_shift_source"] = pa["source"].value_counts().to_dict()
    pa = pa[pa["source"] != "new_no_speed"]
    counts["pas_left_out_new_no_speed"] = counts["pas_by_shift_source"].get("new_no_speed", 0)

    feats = pd.read_parquet(config.BATTER_FEATURES_FILE, filters=SEASON, columns=PA_KEY + ["speed", "xwoba"])
    bel = pd.read_parquet(config.BELIEFS_VALIDATION_FILE, filters=SEASON, columns=PA_KEY + ["b"])
    pa = pa.merge(feats, on=PA_KEY, how="left", validate="1:1").merge(bel, on=PA_KEY, how="left", validate="1:1")
    for c in ("speed", "xwoba", "b", "p_throws", "alignment"):
        assert pa[c].notna().all(), f"missing {c}"
    assert np.isfinite(np.vstack(pa["theta_swing"])).all() and np.isfinite(np.vstack(pa["theta_result"])).all()
    pa = pa.rename(columns={"base_out": "state", "alignment": "f"})
    pa["action"] = np.where(pa["bunt_attempt"] == 1, "bunt", "swing")

    # Actual pitches: every pitch-table row, from the first attempt on for bunt PAs (bunt chains start there).
    bt = pd.read_parquet(config.BUNT_TABLE_FILE, filters=SEASON, columns=PA_KEY + ["first_attempt_pitch"])
    for c in PA_KEY:
        bt[c] = bt[c].astype("int64")
    pt = pt.merge(bt, on=PA_KEY, how="left")
    from_first = pt["first_attempt_pitch"].isna() | (pt["pitch_number"] >= pt["first_attempt_pitch"])
    pa = pa.join(pt[from_first].groupby(PA_KEY).size().rename("actual_pitches"), on=PA_KEY)
    reached = pd.crosstab([pt["game_pk"], pt["at_bat_number"]], pt["count"]).reindex(columns=COUNTS, fill_value=0) > 0
    pa = pa.join(reached.add_prefix("actual_reach_"), on=PA_KEY)
    pa["actual_ending"] = actual_endings(pa)
    pa["situation"] = situation(pa["state"])
    return pa.reset_index(drop=True), counts


def actual_endings(pa: pd.DataFrame) -> np.ndarray:
    """Each PA's ending in pa_chain.ENDINGS names, or OTHER."""
    ev = pa["events"]
    out = pd.Series(OTHER, index=pa.index, dtype=object)
    out[ev.isin(config.VALIDATION_STRIKEOUT_EVENTS)] = ENDINGS[K]
    out[ev.isin(config.VALIDATION_WALK_EVENTS)] = ENDINGS[BB]
    out[ev.isin(config.VALIDATION_HBP_EVENTS)] = ENDINGS[HBP]
    in_play = ev.isin(list(EVENT_TO_CLASS))
    out[in_play] = "bip:" + bip_class(ev[in_play])
    fair = (pa["bunt_attempt"] == 1) & (pa["bunt_class"] == "bunt_in_play")
    out[fair] = "bunt:" + pd.Series(bunt_class(ev[fair]), index=ev[fair].index)
    out[(pa["bunt_attempt"] == 1) & (pa["bunt_class"] == "bunt_strikeout")] = ENDINGS[KB]
    return out.to_numpy()


# --- Solving -------------------------------------------------------------------------------------------------------

def solve(pa: pd.DataFrame, partial: Path, resume: bool, averaged: bool = False) -> tuple[pd.DataFrame, dict]:
    """Exact chains for every PA, in chunks saved as they finish; averaged uses the lineup-slot-averaged zone mix."""
    sim = SimModels.load()
    zone, info = (None, {})
    if averaged:
        t0 = time.perf_counter()
        zone, info = averaged_zone(pa, sim.zone_mix)
        info["seconds_averaging"] = time.perf_counter() - t0
        log(f"averaged zone mix built ({info['seconds_averaging']:.0f} s)")
    partial.mkdir(parents=True, exist_ok=True)
    frames, t0 = [], time.perf_counter()
    for k, start in enumerate(range(0, len(pa), config.VALIDATION_CHUNK)):
        f = partial / f"chunk_{k:03d}.parquet"
        d = pa.iloc[start:start + config.VALIDATION_CHUNK]
        if resume and f.exists():
            frames.append(pd.read_parquet(f))
            continue
        r = sim.solve_many(d, zone=None if zone is None else zone[start:start + len(d)])
        out = pd.DataFrame(r["endings"], columns=[f"p_{e}" for e in ENDINGS])
        out.insert(0, "row", np.arange(start, start + len(d)))
        out["expected_re24"], out["pitches"] = r["expected_re24"], r["pitches"]
        for j, c in enumerate(COUNTS):
            out[f"reach_{c}"] = r["count_reach"][:, j]
        out.to_parquet(f)
        frames.append(out)
        log(f"chunk {k}: {start + len(d):,} of {len(pa):,} PAs ({time.perf_counter() - t0:.0f} s)")
    pred = pd.concat(frames).set_index("row").sort_index()
    assert len(pred) == len(pa) and (pred.index == pa.index).all()
    return pred, info


# --- Tables --------------------------------------------------------------------------------------------------------

def share_row(p: np.ndarray, hit: np.ndarray) -> dict:
    """Predicted mean probability vs. actual share; SE = sqrt(sum p(1-p)) / N (the actual share's SE under the model)."""
    n, pred, act = len(p), float(np.mean(p)), float(np.mean(hit))
    se = float(np.sqrt(np.sum(p * (1 - p))) / n)
    return {"n": n, "predicted": pred, "actual": act, "gap": act - pred, "se": se, "z": (act - pred) / se if se > 0 else np.nan}


def mean_row(pred: np.ndarray, actual: np.ndarray) -> dict:
    """Mean prediction vs. mean actual value; SE from the actual values' spread."""
    n = len(actual)
    se = float(np.std(actual, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    gap = float(np.mean(actual) - np.mean(pred))
    return {"n": n, "predicted": float(np.mean(pred)), "actual": float(np.mean(actual)), "gap": gap, "se": se,
            "z": gap / se if se and se > 0 else np.nan}


def groups(pa: pd.DataFrame) -> dict:
    return {"all": pa.index, "swing": pa.index[pa["action"] == "swing"], "bunt": pa.index[pa["action"] == "bunt"]}


def endings_table(pa: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    p = pred[[f"p_{e}" for e in ENDINGS]].to_numpy()
    combos = {e: [i] for i, e in enumerate(ENDINGS)}
    combos.update({"any_strikeout": [K, KB], "walk_or_hbp": [BB, HBP], "ball_in_play": list(range(BIP0, BUNT0)),
                   "fair_bunt": list(range(BUNT0, len(ENDINGS)))})
    act = pa["actual_ending"].to_numpy()
    rows = []
    for g, idx in groups(pa).items():
        for name, cols in combos.items():
            hit = np.isin(act[idx], [ENDINGS[c] for c in cols])
            rows.append({"group": g, "ending": name, **share_row(p[idx][:, cols].sum(axis=1), hit)})
        rows.append({"group": g, "ending": OTHER, "n": len(idx), "predicted": 0.0, "actual": float(np.mean(act[idx] == OTHER))})
    return pd.DataFrame(rows)


def count_reach_table(pa: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    idx = groups(pa)["swing"]
    return pd.DataFrame([{"count": c, **share_row(pred.loc[idx, f"reach_{c}"].to_numpy().clip(0, 1),
                                                  pa.loc[idx, f"actual_reach_{c}"].to_numpy())} for c in COUNTS])


def re24_tables(pa: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    e, a = pred["expected_re24"].to_numpy(), pa["pa_run_value"].to_numpy(float)
    by_state = []
    for g, idx in groups(pa).items():
        by_state.append({"group": g, "state": "all", **mean_row(e[idx], a[idx])})
        for s in BASE_OUT_STATES:
            m = idx[pa.loc[idx, "state"].to_numpy() == s]
            if len(m):
                by_state.append({"group": g, "state": s, **mean_row(e[m], a[m])})
    by_decile = []
    for feat in ("speed", "xwoba"):
        dec = pd.qcut(pa[feat], config.VALIDATION_DECILES, labels=False, duplicates="drop").to_numpy()
        for g, idx in groups(pa).items():
            for q in np.unique(dec):
                m = idx[dec[idx] == q]
                by_decile.append({"feature": feat, "decile": int(q) + 1, "group": g, "feature_min": float(pa.loc[m, feat].min()),
                                  "feature_max": float(pa.loc[m, feat].max()), **mean_row(e[m], a[m])})
    return pd.DataFrame(by_state), pd.DataFrame(by_decile)


def bunt_table(pa: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Bunt PAs by situation: sac success (sac or safe) per bunt PA and per fair bunt, bunt-hit rate (safe share of
    fair bunts), bunt strikeouts, and the share that ended on a take or swing. Per-fair-bunt rates are conditional on
    the PAs that actually ended in a fair bunt, with predicted P(class | fair bunt) for each."""
    p = pred[[f"p_{e}" for e in ENDINGS]].to_numpy()
    fair_p = p[:, BUNT0:].sum(axis=1)
    sac, safe = BUNT0 + 0, BUNT0 + 1
    assert ENDINGS[sac] == "bunt:sac" and ENDINGS[safe] == "bunt:safe"
    act = pa["actual_ending"].to_numpy()
    is_fair = np.char.startswith(act.astype(str), "bunt:")
    bunt = pa["action"].to_numpy() == "bunt"
    rows = []
    for sit in ("all", "sacrifice", "squeeze", "bunt_for_hit"):
        m = bunt & ((pa["situation"].to_numpy() == sit) if sit != "all" else True)
        if not m.any():
            continue
        f = m & is_fair
        q = lambda cols: p[f][:, cols].sum(axis=1) / fair_p[f]
        metrics = {
            "sac_or_safe_per_bunt_pa": share_row(p[m][:, [sac, safe]].sum(axis=1), np.isin(act[m], ["bunt:sac", "bunt:safe"])),
            "sac_or_safe_per_fair_bunt": share_row(q([sac, safe]), np.isin(act[f], ["bunt:sac", "bunt:safe"])),
            "bunt_hit_rate_safe_per_fair_bunt": share_row(q([safe]), act[f] == "bunt:safe"),
            "fair_bunt_per_bunt_pa": share_row(fair_p[m], is_fair[m]),
            "bunt_strikeout_per_bunt_pa": share_row(p[m][:, KB], act[m] == ENDINGS[KB]),
            "ended_on_take_or_swing_per_bunt_pa": share_row(1 - fair_p[m] - p[m][:, KB],
                                                            ~is_fair[m] & (act[m] != ENDINGS[KB]) & (act[m] != OTHER)),
        }
        rows += [{"situation": sit, "metric": k, **v} for k, v in metrics.items()]
    return pd.DataFrame(rows)


def compare_with_own(pa: pd.DataFrame, pred: pd.DataFrame, quick: bool) -> dict:
    """Per-PA differences, averaged minus own controls, from the own-controls run's saved predictions."""
    own = pd.read_parquet(suffixed(config.VALIDATION_PREDICTIONS_FILE, quick))
    m = pd.concat([pa[PA_KEY + ["action", "state"]], pred.reset_index(drop=True)], axis=1).merge(
        own[PA_KEY + ["expected_re24", "pitches", "p_strikeout", "p_walk"]], on=PA_KEY, suffixes=("", "_own"), validate="1:1")
    out = {"pas_matched": len(m)}
    for g, d in [("all", m)] + list(m.groupby("action")):
        diff = d["expected_re24"] - d["expected_re24_own"]
        out[g] = {"mean_expected_re24": float(d["expected_re24"].mean()), "mean_expected_re24_own": float(d["expected_re24_own"].mean()),
                  "mean_difference": float(diff.mean()), "mean_abs_difference": float(diff.abs().mean()),
                  "p99_abs_difference": float(diff.abs().quantile(0.99)), "max_abs_difference": float(diff.abs().max()),
                  "mean_pitches_difference": float((d["pitches"] - d["pitches_own"]).mean()),
                  "mean_p_strikeout_difference": float((d["p_strikeout"] - d["p_strikeout_own"]).mean()),
                  "mean_p_walk_difference": float((d["p_walk"] - d["p_walk_own"]).mean())}
    by_state = m.assign(diff=m["expected_re24"] - m["expected_re24_own"]).groupby("state")["diff"].agg(["mean", lambda x: x.abs().mean()])
    out["by_state_mean_and_mean_abs_difference"] = {s: [float(a), float(b)] for s, (a, b) in by_state.iterrows()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="a random sample of VALIDATION_QUICK_PAS PAs; *_quick outputs")
    ap.add_argument("--resume", action="store_true", help="reuse chunks already saved by an interrupted run")
    ap.add_argument("--averaged", action="store_true", help="lineup-slot-averaged zone mix (D137, D150); *_averaged outputs")
    args = ap.parse_args()
    keep_awake()
    pa, counts = load_pas()
    if args.quick:
        pa = pa.sample(config.VALIDATION_QUICK_PAS, random_state=config.VALIDATION_QUICK_SEED).reset_index(drop=True)
    log(f"{len(pa):,} PAs to solve ({(pa['action'] == 'bunt').sum():,} bunt)")
    t0 = time.perf_counter()
    pred, zone_info = solve(pa, suffixed(config.VALIDATION_PARTIAL_DIR, args.quick, args.averaged), args.resume, args.averaged)
    seconds = time.perf_counter() - t0

    endings = endings_table(pa, pred)
    reach = count_reach_table(pa, pred)
    by_state, by_decile = re24_tables(pa, pred)
    bunts = bunt_table(pa, pred)
    pitches = {g: mean_row(pred.loc[idx, "pitches"].to_numpy(), pa.loc[idx, "actual_pitches"].to_numpy(float))
               for g, idx in groups(pa).items()}
    sums = pred[[f"p_{e}" for e in ENDINGS]].sum(axis=1)
    other = pa.loc[pa["actual_ending"] == OTHER, "events"].fillna("<none>").value_counts().to_dict()
    checks = {
        "quick": args.quick, "averaged": args.averaged, "zone_averaging": zone_info, "pas_solved": len(pa), "bunt_pas": int((pa["action"] == "bunt").sum()), **counts,
        "seconds_solving": seconds, "endings_sum_max_error": float((sums - 1).abs().max()),
        "actual_other_endings": other, "pitches_per_pa": pitches,
        "expected_re24_vs_actual": {r["group"]: {k: r[k] for k in ("n", "predicted", "actual", "gap", "se", "z")}
                                    for r in by_state[by_state["state"] == "all"].to_dict("records")},
        "notes": ["actual pa_run_value includes mid-PA baserunning (about +0.003 runs per PA, D123); the simulator leaves it out",
                  "strikeout_double_play counts as a strikeout; PAs ending in intent_walk are left out (D149)",
                  "bunt PAs' actual pitches are counted from the first attempt on, as the bunt chain starts there"],
    }
    assert checks["endings_sum_max_error"] < 1e-9

    keep = PA_KEY + ["batter", "source", "action", "state", "f", "b", "speed", "xwoba", "situation", "actual_ending",
                     "actual_pitches", "pa_run_value", "events"]
    pd.concat([pa[keep], pred.reset_index(drop=True)], axis=1).to_parquet(suffixed(config.VALIDATION_PREDICTIONS_FILE, args.quick, args.averaged))
    for t, f in ((endings, config.VALIDATION_ENDINGS_FILE), (reach, config.VALIDATION_COUNT_REACH_FILE),
                 (by_state, config.VALIDATION_RE24_STATE_FILE), (by_decile, config.VALIDATION_RE24_DECILE_FILE),
                 (bunts, config.VALIDATION_BUNT_FILE)):
        t.to_csv(suffixed(f, args.quick, args.averaged), index=False)
    if args.averaged:
        checks["versus_own_controls"] = compare_with_own(pa, pred, args.quick)
    suffixed(config.VALIDATION_CHECKS_FILE, args.quick, args.averaged).write_text(json.dumps(jsonable(checks), indent=1))
    print(json.dumps(jsonable(checks), indent=1))
    show = endings[endings["ending"].isin(["strikeout", "bunt_strikeout", "walk", "hit_by_pitch", "ball_in_play", "fair_bunt", OTHER])]
    print(show.round(4).to_string(index=False))
    print(bunts.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
