"""Phase 2 redo, D202 (Thomas): walk-forward Test 1. The defense model for each 2026 week uses only earlier data.

One-belief alignment model of D199-D200 (d = b_f - b0, d x speed; one coefficient pair per season; DerSimonian-Laird
shrinkage across seasons; spline and control terms as D159). Refit dates T: 2026 opening day, then every
TEST1_WF_STEP_DAYS days. At each T:
  1. choose rho_f: hold out the last TEST1_WF_WINDOW_DAYS days with games before T (the window); fit every rho_f in
     TEST1_RHO_GRID_EXTENDED on all data before the window; keep the rho_f with the lowest window log loss per PA.
     Band errors (predicted vs. actual by recent-bunting bin) are recorded for every rho_f.
  2. refit at the chosen rho_f on all data before T.
  3. predict the PAs of [T, next T). A season in the fit uses its own shrunk belief coefficients and its own season
     level; a season not yet in the fit (the first 2026 week) uses the center and the last season's level (D156).
Bins: TEST1_BIN_EDGES on b_f at TEST1_CALIB_REF_RHO (one common measure of recent bunting, D201).
Per week: results/phase2/walkforward/week_<T>.json (choice, scores) and week_<T>.pkl (opponent.AlignmentDraw, the
model as of T, for the monthly MDPs). All 2026 predictions: data/derived/test1_walkforward_predictions.parquet.
Summary: results/phase2/test1_walkforward.csv (per week) and .json (2026 log loss and calibration by band).
Usage: python scripts/phase2_test1_walkforward.py [--resume] [--weeks N]
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.opponent import AlignmentDraw, save  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402
from phase2_test1_check import GAP  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from phase2_test1_one_belief import fit_one, shrink, with_gap  # noqa: E402
from phase2_test1_profile import add_extension_columns  # noqa: E402

TERMS = (GAP, f"{GAP}_x_speed_c")


def model_for(m, sh: dict, season: int):
    """The fitted seasonal model with one belief pair: `season`'s shrunk values if it was fitted, else the centers.
    The season level comes from the model's own coding (a later season uses the last fitted season's level)."""
    cm = copy.copy(m)
    cm.with_b, cm.extra, cm.res = False, (GAP,), None
    cm.names = cm._names()
    by_name = dict(zip(m.names, m.params))
    key = str(season)
    val = {t: (sh[t]["by_season"][key]["shrunk"] if key in sh[t]["by_season"] else sh[t]["center"]) for t in TERMS}
    cm.params = np.array([val[n] if n in val else by_name[n] for n in cm.names])
    return cm


def fit_and_shrink(data: pd.DataFrame, r: float, b0: float):
    seasons = tuple(sorted(data["season"].unique()))
    m = fit_one(data, r, seasons, b0)
    return m, shrink(m, seasons)


def score(m, sh, data: pd.DataFrame, r: float, b0: float) -> np.ndarray:
    """P(Strategic) for each row of data, each row with its own season's belief coefficients."""
    p = np.empty(len(data))
    for s, idx in data.groupby("season").indices.items():
        p[idx] = model_for(m, sh, int(s)).predict_proba(with_gap(data.iloc[idx], r, b0))
    return np.clip(p, config.PROB_CLIP, 1 - config.PROB_CLIP)


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bands(p, y, b_ref) -> list:
    t = pd.DataFrame({"bin": pd.cut(b_ref, list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str), "p": p, "y": y})
    return (t.groupby("bin").agg(pas=("p", "size"), predicted=("p", "mean"), actual=("y", "mean"))
            .reset_index().to_dict("records"))


def main(resume: bool, max_weeks: int | None, window: int | None = None) -> None:
    """window: D208 mode. b_f = the batter's bunt share over his last `window` PAs (D207), stored under the column
    name of rho = 1/window so the saved AlignmentDraw carries the MDP's rho_f; no weekly rho selection; outputs get a
    `_window<N>` suffix, and a final fit on all data through the end of 2026 is saved too."""
    keep_awake()
    belief_n = window          # the loop below reuses the name `window` for the 4-week holdout frame
    ref = config.TEST1_CALIB_REF_RHO
    if window:
        r_w = 1.0 / window
        rates = [r_w]
        bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), [ref])
        win = pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + [f"bw_{window}"])
        bel = bel.merge(win.rename(columns={f"bw_{window}": rho_col(r_w)}), on=PA_KEY, how="left")
    else:
        rates = sorted(config.TEST1_RHO_GRID_EXTENDED)
        bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), sorted(set(rates) | {ref}))
    d, _ = test1_rows(bel)
    if window:
        assert d[rho_col(rates[0])].notna().all()
    dates = pd.read_parquet(config.PA_TABLE_FILE, columns=PA_KEY + ["play_date"])
    d = d.merge(dates, on=PA_KEY, how="left")
    d["play_date"] = pd.to_datetime(d["play_date"])
    assert d["play_date"].notna().all()
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    s26 = d[d["season"] == config.TEST1_CHECK_SEASON]
    opening, last = s26["play_date"].min(), s26["play_date"].max()
    refits = list(pd.date_range(opening, last, freq=f"{config.TEST1_WF_STEP_DAYS}D"))
    if max_weeks:
        refits = refits[:max_weeks]
    suffix = f"_window{window}" if window else ""
    out_dir = config.TEST1_WF_DIR.with_name(config.TEST1_WF_DIR.name + suffix)
    wf_csv, wf_json = (p.with_name(p.stem + suffix + p.suffix) for p in (config.TEST1_WF_CSV, config.TEST1_WF_JSON))
    wf_pred = config.TEST1_WF_PREDICTIONS.with_name(config.TEST1_WF_PREDICTIONS.stem + suffix + ".parquet")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"{len(refits)} weekly refits from {opening.date()} to {last.date()}; {len(rates)} rho_f values; b0 = {b0:.6f}")

    for i, T in enumerate(refits):
        tag = T.strftime("%Y-%m-%d")
        fj, fp, fq = out_dir / f"week_{tag}.json", out_dir / f"week_{tag}.pkl", out_dir / f"week_{tag}.parquet"
        if resume and fj.exists() and fp.exists() and fq.exists():
            continue
        t0 = time.perf_counter()
        prior = d[d["play_date"] < T]
        # The window is the last TEST1_WF_WINDOW_DAYS days WITH GAMES before T, so early-2026 windows reach back into
        # late 2025 instead of covering empty pre-season dates (found in the 2-week smoke test, D203).
        play_days = np.sort(prior["play_date"].unique())
        w_start, w_end = pd.Timestamp(play_days[-config.TEST1_WF_WINDOW_DAYS]), pd.Timestamp(play_days[-1])
        window = prior[prior["play_date"] >= w_start].reset_index(drop=True)
        sel_fit = prior[prior["play_date"] < w_start].reset_index(drop=True)
        yw = window["strategic"].to_numpy(float)
        cand = []
        for r in (rates if len(rates) > 1 else []):          # window mode: nothing to choose
            m, sh = fit_and_shrink(sel_fit, r, b0)
            p = score(m, sh, window, r, b0)
            cand.append(dict(rho_f=r, converged=m.converged, window_log_loss=float(log_loss(p, yw).mean()),
                             bands=bands(p, yw, window[rho_col(ref)].to_numpy())))
        r = float(min(cand, key=lambda c: c["window_log_loss"])["rho_f"]) if cand else float(rates[0])
        m, sh = fit_and_shrink(prior.reset_index(drop=True), r, b0)
        nxt = refits[i + 1] if i + 1 < len(refits) else last + pd.Timedelta(days=1)
        week = d[(d["play_date"] >= T) & (d["play_date"] < nxt) & (d["season"] == config.TEST1_CHECK_SEASON)].reset_index(drop=True)
        p = score(m, sh, week, r, b0)
        s = config.TEST1_CHECK_SEASON
        draw = AlignmentDraw(model_for(m, sh, s), b0=b0, rho_f=r, rho_s=None, fit_seasons=m.seasons)
        save(draw, fp)
        pd.DataFrame({**{k: week[k] for k in PA_KEY}, "batter": week["batter"], "play_date": week["play_date"],
                      "rho_f": r, "b_f": week[rho_col(r)], "b_f_ref": week[rho_col(ref)], "p_strategic": p,
                      "strategic": week["strategic"]}).to_parquet(fq)
        rec = dict(refit_date=tag, fit_rows=len(prior), fit_seasons=[int(x) for x in m.seasons],
                   rows_2026_in_fit=int((prior["season"] == s).sum()),
                   window=[str(w_start.date()), str(w_end.date())], window_rows=len(window),
                   chosen_rho_f=r, chosen_at_grid_end=bool(cand) and r in (rates[0], rates[-1]),
                   all_converged=bool(all(c["converged"] for c in cand)) and bool(m.converged),
                   belief_2026={t: (sh[t]["by_season"].get(str(s)) or {"center": sh[t]["center"]}) for t in TERMS},
                   centers={t: dict(center=sh[t]["center"], center_se=sh[t]["center_se"], tau2=sh[t]["tau2"]) for t in TERMS},
                   week_rows=len(week), week_log_loss=float(log_loss(p, week["strategic"].to_numpy(float)).mean()),
                   candidates=cand, seconds=time.perf_counter() - t0)
        fj.write_text(json.dumps(jsonable(rec), indent=1))
        log(f"{tag}: rho_f {r} (window {w_start.date()}-{w_end.date()}), week {len(week)} PAs, "
            f"log loss {rec['week_log_loss']:.6f}, {rec['seconds']:.0f} s")

    recs = [json.loads((out_dir / f"week_{T.strftime('%Y-%m-%d')}.json").read_text()) for T in refits]
    preds = pd.concat([pd.read_parquet(out_dir / f"week_{T.strftime('%Y-%m-%d')}.parquet") for T in refits], ignore_index=True)
    preds.to_parquet(wf_pred)
    final = None
    if belief_n:   # D208 option (a): one MDP set on the fit through the end of 2026
        m, sh = fit_and_shrink(d.reset_index(drop=True), rates[0], b0)
        final = out_dir / "final_through_2026.pkl"
        save(AlignmentDraw(model_for(m, sh, config.TEST1_CHECK_SEASON), b0=b0, rho_f=rates[0], rho_s=None,
                           fit_seasons=m.seasons), final)
        final = dict(file=final.name, converged=m.converged, rows=len(d),
                     belief_2026={t: sh[t]["by_season"][str(config.TEST1_CHECK_SEASON)] for t in TERMS},
                     centers={t: dict(center=sh[t]["center"], center_se=sh[t]["center_se"], tau2=sh[t]["tau2"]) for t in TERMS})
    y, p = preds["strategic"].to_numpy(float), preds["p_strategic"].to_numpy()
    static = json.loads(config.TEST1_ONE_BELIEF_JSON.read_text())["test_2026"]
    t = pd.DataFrame([{k: v for k, v in r.items() if k not in ("candidates", "belief_2026", "centers")}
                      | {f"belief_2026_{k}": (v.get("shrunk", v.get("center"))) for k, v in r["belief_2026"].items()}
                      for r in recs])
    t.to_csv(wf_csv, index=False)
    out = {"decision": "D208" if belief_n else "D202", "window_pas": belief_n, "final_fit": final, "refits": len(recs), "step_days": config.TEST1_WF_STEP_DAYS,
           "window_days": config.TEST1_WF_WINDOW_DAYS, "rows_2026": len(preds),
           "log_loss_2026": float(log_loss(p, y).mean()), "predicted": float(p.mean()), "actual": float(y.mean()),
           "by_band_ref_rho": bands(p, y, preds["b_f_ref"].to_numpy()),
           "static_D200": dict(log_loss=static["log_loss"], predicted=static["predicted"], actual=static["actual"]),
           "chosen_rho_f_by_week": t[["refit_date", "chosen_rho_f"]].to_dict("records"),
           "note": "static_D200 bins are on b_f at 0.008952, these on b_f at TEST1_CALIB_REF_RHO"}
    wf_json.write_text(json.dumps(jsonable(out), indent=1))
    print(t.to_string())
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main(resume="--resume" in sys.argv,
         max_weeks=int(sys.argv[sys.argv.index("--weeks") + 1]) if "--weeks" in sys.argv else None,
         window=int(sys.argv[sys.argv.index("--window") + 1]) if "--window" in sys.argv else None)
