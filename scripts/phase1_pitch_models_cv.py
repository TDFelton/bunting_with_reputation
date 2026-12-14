"""PLAN 1.5, substep 1.5a: compare the four swing-away pitch-model candidates (ASK A3, D082).

Data (A2, D081): pitches of 2023-2025 regular-season PAs with no bunt attempt, in the simulator (located, in a PA
with a first-pitch alignment), with as-of batter features, validation version (D055). Pitches with no speed are
dropped, so every candidate is scored on the same pitches (D082 assumption 2). 2026 is never read (D054).

Two models:
  swing:  take (0) or swing (1), on every pitch
  result: whiff (0), foul (1) or in play (2), on swings
Each is cross-validated with batter-grouped folds (buntrl.pitch_models). Candidates are compared by mean
out-of-fold log loss with batter-paired SEs, and each model takes the simplest within one SE of the best.

Writes config.PITCH_MODELS_CV_FILE and config.PITCH_MODELS_CALIBRATION_FILE. Since D087 these are the wider-range
run's files (pitch_models_cv_wide*); the first run's (pitch_models_cv.json and pitch_models_cv_calibration.csv,
D085) are kept as its record. The JSON also lists the fits whose tuned setting is at an end of its grid, and
compares every fit with the first run's.
swing_away_data_summary.json is written only if missing; otherwise the run checks its data summary is identical.
Usage: python scripts/phase1_pitch_models_cv.py [--quick]
  --quick runs on PITCH_MODELS_QUICK_SHARE of batters and writes nothing, to check the run end to end.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.pitch_models import (CANDIDATES, batter_folds, cell_index, compare, compare_runs, cross_validate,  # noqa: E402
                                 grid_end_fits, pitch_log_loss)

KEY = ["game_pk", "at_bat_number"]
FIT_SEASONS = [("season", "in", list(config.SIM_FIT_SEASONS))]   # parquet filter: 2026 is never loaded
T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.0f} s] {msg}", flush=True)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(config.PITCH_TABLE_FILE, filters=FIT_SEASONS,
                        columns=KEY + ["season", "group", "batter", "zone", "count", "balls", "strikes", "action", "result",
                                       "bunt_phase", "in_simulator", "is_final_pitch"])
    p = p[p["group"] == "regular"].copy()
    f = pd.read_parquet(config.BATTER_FEATURES_FILE, filters=FIT_SEASONS, columns=KEY + ["xwoba", "speed"])
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=FIT_SEASONS, columns=KEY + ["group", "batter", "bunt_attempt", "events"])
    pa = pa[pa["group"] == "regular"].copy()
    for t in (p, f, pa):
        for c in KEY + (["batter"] if "batter" in t else []):
            t[c] = t[c].astype("int64")
    for c in ("balls", "strikes"):
        p[c] = p[c].astype("int64")
    assert set(p["season"]) <= set(config.SIM_FIT_SEASONS)
    return p, f, pa


def data_summary(p: pd.DataFrame, sw: pd.DataFrame, pa: pd.DataFrame) -> dict:
    """The fitting data's size and D081's evidence: bunt phases, cell sizes, catcher's interference and what a
    rarely-bunting filter would have kept."""
    sim = p[p["in_simulator"]]
    swings, takes = sw[sw["action"] == "swing"], sw[sw["action"] == "take"]
    cells_s, cells_t = swings.groupby(["zone", "count"]).size(), takes.groupby(["zone", "count"]).size()
    ci = pa.loc[pa["events"] == "catcher_interf", KEY]
    ci_last = sw[sw["is_final_pitch"]].merge(ci, on=KEY)
    rate = pa.groupby("batter")["bunt_attempt"].mean()
    b_rate = sw["batter"].map(rate)
    fast = sw["speed"] >= sw["speed"].quantile(config.FAST_SPEED_QUANTILE)
    low = sw["xwoba"] <= sw["xwoba"].quantile(config.LOW_XWOBA_QUANTILE)
    return {
        "seasons": list(config.SIM_FIT_SEASONS),
        "regular_season_located_pitches": int(len(p)), "in_simulator": int(len(sim)),
        "by_bunt_phase_and_action": {ph: g["action"].value_counts().to_dict() for ph, g in sim.groupby("bunt_phase")},
        "after_a_failed_attempt_results": sim.loc[sim["bunt_phase"] == "after", "result"].value_counts().to_dict(),
        "fit_set": {"pitches": int(len(sw)), "pas": int(len(sw[KEY].drop_duplicates())), "batters": int(sw["batter"].nunique()),
                    "actions": sw["action"].value_counts().to_dict(),
                    "take_results": takes["result"].value_counts().to_dict(),
                    "swing_results": swings["result"].value_counts().to_dict(),
                    "missing_speed_pitches": int(sw["speed"].isna().sum()),
                    "missing_xwoba_pitches": int(sw["xwoba"].isna().sum())},
        "smallest_cells": {"swings": {"zone_count": " ".join(cells_s.idxmin()), "n": int(cells_s.min())},
                           "takes": {"zone_count": " ".join(cells_t.idxmin()), "n": int(cells_t.min())}},
        "catcher_interference_final_pitches": {"pitches": int(len(ci_last)),
                                               "by_result": ci_last["result"].value_counts().to_dict()},
        "rarely_bunting_filter_turned_down": {
            "batter_rate_quantiles": {str(q): round(float(rate.reindex(sw["batter"].unique()).quantile(q)), 4)
                                      for q in (0.25, 0.5, 0.75, 0.9, 0.95)},
            "by_threshold": {str(t): {"batters_kept": int(sw.loc[b_rate <= t, "batter"].nunique()),
                                      "share_of_pitches_kept": round(float((b_rate <= t).mean()), 4),
                                      "share_of_fast_hitters_pitches_kept": round(float((b_rate <= t)[fast].mean()), 4),
                                      "share_of_fast_low_xwoba_pitches_kept": round(float((b_rate <= t)[fast & low].mean()), 4)}
                             for t in config.RARE_BUNT_RATE_THRESHOLDS}}}


def check_or_write_summary(summary: dict, write: bool) -> None:
    """The fitting data must be the same in every run: compare with the stored summary, or store it if missing."""
    path = config.SWING_AWAY_DATA_SUMMARY_FILE
    new = json.loads(json.dumps(summary, default=int))
    if path.exists():
        assert new == json.loads(path.read_text()), f"the fitting data differ from those in {path.name}"
        log(f"data summary identical to {path.name}; file left as is")
    elif write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=1, default=int))


def null_oof(d: pd.DataFrame, y: np.ndarray, n_classes: int) -> np.ndarray:
    """Reference: each held-out fold predicted with the training folds' overall class shares."""
    out = np.empty((len(d), n_classes))
    for k in d["fold"].unique():
        test = (d["fold"] == k).to_numpy()
        out[test] = np.bincount(y[~test], minlength=n_classes) / (~test).sum()
    return out


def calibration(d: pd.DataFrame, y: np.ndarray, oof: dict, classes: tuple, model: str) -> tuple[pd.DataFrame, dict]:
    """Observed against mean predicted class shares, out of fold, by zone x count cell and by speed and xwOBA deciles."""
    groups = {"cell": d["cell"].to_numpy(),
              "speed_decile": pd.qcut(d["speed"], config.CALIBRATION_BINS, labels=False, duplicates="drop").to_numpy(),
              "xwoba_decile": pd.qcut(d["xwoba"], config.CALIBRATION_BINS, labels=False, duplicates="drop").to_numpy()}
    observed = np.eye(len(classes))[y]
    rows, summary = [], {}
    for cand, p in oof.items():
        summary[cand] = {}
        for gname, g in groups.items():
            n = pd.Series(g).value_counts().sort_index()
            obs = pd.DataFrame(observed, columns=classes).groupby(g).mean()
            pred = pd.DataFrame(p, columns=classes).groupby(g).mean()
            gap = (obs - pred).abs()
            summary[cand][gname] = {"largest_gap": round(float(gap.to_numpy().max()), 4),
                                    "pitch_weighted_mean_gap": round(float((gap.mean(axis=1) * n).sum() / n.sum()), 5)}
            for grp in obs.index:
                for c in classes:
                    rows.append({"model": model, "candidate": cand, "grouping": gname, "group": int(grp), "pitches": int(n[grp]),
                                 "class": c, "observed": obs.loc[grp, c], "predicted": pred.loc[grp, c]})
    return pd.DataFrame(rows), summary


def run_model(name: str, d: pd.DataFrame, y: np.ndarray, classes: tuple) -> tuple[dict, pd.DataFrame]:
    log(f"{name}: {len(d):,} pitches, {d['batter'].nunique()} batters")
    oof, fits = cross_validate(d, y, len(classes), log=lambda m: log(f"{name} {m}"))
    batters = d["batter"].to_numpy()
    out = compare(oof, y, batters)
    out["null_log_loss"] = round(float(pitch_log_loss(null_oof(d, y, len(classes)), y).mean()), 6)
    out["by_fold"] = {c: {int(k): round(float(pitch_log_loss(p[(d["fold"] == k).to_numpy()], y[(d["fold"] == k).to_numpy()]).mean()), 6)
                          for k in sorted(d["fold"].unique())} for c, p in oof.items()}
    out["pitches"], out["batters"] = int(len(d)), int(d["batter"].nunique())
    out["fits"] = fits
    cal, out["calibration"] = calibration(d, y, oof, classes, name)
    log(f"{name}: choice {out['choice']}; mean log loss {out['mean_log_loss']}")
    return out, cal


def main(quick: bool) -> None:
    p, f, pa = load()
    sw = p[p["in_simulator"] & (p["bunt_phase"] == "no_attempt")].merge(f, on=KEY, how="left", validate="many_to_one")
    summary = data_summary(p, sw, pa)
    log(f"fit set: {summary['fit_set']['pitches']:,} pitches; {summary['fit_set']['missing_speed_pitches']:,} have no speed")
    check_or_write_summary(summary, write=not quick)

    d = sw[sw["speed"].notna()].reset_index(drop=True)
    assert d["xwoba"].notna().all() and set(d["action"]) == set(config.SWING_CLASSES)
    if quick:
        keep = np.random.default_rng(config.CV_SEED).permutation(d["batter"].unique())
        keep = keep[: int(len(keep) * config.PITCH_MODELS_QUICK_SHARE)]
        d = d[d["batter"].isin(keep)].reset_index(drop=True)
    d["cell"] = cell_index(d["zone"], d["count"])
    d["fold"] = batter_folds(d["batter"])

    y_swing = (d["action"] == "swing").to_numpy().astype(int)
    swing_out, swing_cal = run_model("swing", d, y_swing, config.SWING_CLASSES)
    r = d[d["action"] == "swing"].reset_index(drop=True)
    assert set(r["result"]) == set(config.SWING_RESULT_CLASSES)
    y_result = r["result"].map({c: i for i, c in enumerate(config.SWING_RESULT_CLASSES)}).to_numpy()
    result_out, result_cal = run_model("result", r, y_result, config.SWING_RESULT_CLASSES)

    out = {"data": {"pitches_scored": int(len(d)), "dropped_for_missing_speed": summary["fit_set"]["missing_speed_pitches"],
                    "batters": int(d["batter"].nunique()), "folds": config.CV_FOLDS, "fold_seed": config.CV_SEED,
                    "batters_by_fold": d.groupby("fold")["batter"].nunique().to_dict(),
                    "pitches_by_fold": d["fold"].value_counts().sort_index().to_dict()},
           "settings": {"candidates_simplest_first": list(CANDIDATES), "one_se_multiplier": config.ONE_SE_MULTIPLIER,
                        "spline_n_knots": config.SPLINE_N_KNOTS, "spline_degree": config.SPLINE_DEGREE,
                        "spline_extrapolation": "constant", "logit_c_grid": list(config.LOGIT_C_GRID),
                        "hgb_leaf_grid": list(config.HGB_LEAF_GRID), "hgb_learning_rate": config.HGB_LEARNING_RATE,
                        "hgb_max_iter": config.HGB_MAX_ITER, "inner_valid_share": config.INNER_VALID_SHARE},
           "models": {"swing": swing_out, "result": result_out},
           "grid_ends": {m: grid_end_fits(o["fits"]) for m, o in [("swing", swing_out), ("result", result_out)]},
           "runtime_seconds": round(time.perf_counter() - T0)}
    if quick:
        log("quick run done; nothing written")
        print(json.dumps({m: {k: v for k, v in o.items() if k in ("mean_log_loss", "se_of_gap", "choice", "null_log_loss")}
                          for m, o in out["models"].items()}, indent=1))
        print(json.dumps(out["grid_ends"], indent=1))
        return
    first = config.PITCH_MODELS_CV_FIRST_RUN_FILE
    if first.exists() and first != config.PITCH_MODELS_CV_FILE:
        # Round-trip through JSON so both runs have the same key types (fold keys become strings).
        out["comparison_with_first_run"] = compare_runs(json.loads(first.read_text()),
                                                        json.loads(json.dumps(out, default=int)))
        for m, c in out["comparison_with_first_run"].items():
            log(f"{m} vs first run: {c['changed_setting_fits']} fits changed setting; largest loss change among the "
                f"{c['same_setting_fits']} that kept theirs: {c['largest_abs_loss_change_same_setting']}; choice "
                f"{c['choice']['first']} -> {c['choice']['second']}")
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.PITCH_MODELS_CV_FILE.write_text(json.dumps(out, indent=1, default=int))
    pd.concat([swing_cal, result_cal]).to_csv(config.PITCH_MODELS_CALIBRATION_FILE, index=False)
    log("written")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
