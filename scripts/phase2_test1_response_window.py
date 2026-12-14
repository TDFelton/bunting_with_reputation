"""Phase 2 redo, D209 (Thomas, option 2): learn how strongly defenses respond to b_f from a recent window of league play.

Belief: b_f = the batter's bunt share over his last 300 PAs (D207-D208), gap d = b_f - b0. Walk-forward with weekly
refits through a target season S, each on data before the refit date T:
  "recent W" : one logit on all data before T with the belief pair split by recency, d x 1[PA in the last W days with
               games before T] and d x 1[older] (each with x speed, as AlignmentModel adds); controls, splines and season
               levels use all the data. The coming week is predicted with the recent pair.
  "seasonal" : the current approach (D202, D208): season-specific belief pairs shrunk toward their center, the coming
               week predicted with S's shrunk pair (or the center before S has data).
Selection (D173-style): W in TEST1_RESPONSE_WINDOWS and "seasonal" are scored by next-week log loss over the 2025
walk-forward; the best is chosen there. 2026 is then scored for every candidate (reported; the choice is made on 2025).
Writes results/phase2/test1_response_window.csv (per season, candidate, week) and .json (totals, 2026 bands, choice).
"""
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
from buntrl.opponent import AlignmentModel  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402
from phase2_test1_check import GAP  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from phase2_test1_profile import add_extension_columns  # noqa: E402
from phase2_test1_walkforward import bands, fit_and_shrink, log_loss, score  # noqa: E402

RECENT, OLDER = f"{GAP}_recent", f"{GAP}_older"


def load_rows(window: int):
    r = 1.0 / window
    ref = config.TEST1_CALIB_REF_RHO
    bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), [ref])
    win = pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + [f"bw_{window}"])
    bel = bel.drop(columns=rho_col(r), errors="ignore")      # 1 / 200 is also on the exponential-belief grid (D257)
    bel = bel.merge(win.rename(columns={f"bw_{window}": rho_col(r)}), on=PA_KEY, how="left")
    d, _ = test1_rows(bel)
    dates = pd.read_parquet(config.PA_TABLE_FILE, columns=PA_KEY + ["play_date"])
    d = d.merge(dates, on=PA_KEY, how="left")
    d["play_date"] = pd.to_datetime(d["play_date"])
    return d, r


def recent_fit(prior: pd.DataFrame, r: float, b0: float, w_days: int) -> AlignmentModel:
    days = np.sort(prior["play_date"].unique())
    start = pd.Timestamp(days[-w_days]) if len(days) >= w_days else pd.Timestamp(days[0])
    gap = prior[rho_col(r)].to_numpy(float) - b0
    rec = (prior["play_date"] >= start).to_numpy()
    m = AlignmentModel(with_b=False, extra=(RECENT, OLDER))
    m.fit(prior.assign(**{RECENT: np.where(rec, gap, 0.0), OLDER: np.where(rec, 0.0, gap)}), cov=False)
    return m


def recent_predict(m: AlignmentModel, week: pd.DataFrame, r: float, b0: float) -> np.ndarray:
    gap = week[rho_col(r)].to_numpy(float) - b0
    p = m.predict_proba(week.assign(**{RECENT: gap, OLDER: 0.0}))
    return np.clip(p, config.PROB_CLIP, 1 - config.PROB_CLIP)


def walk(d: pd.DataFrame, season: int, r: float, b0: float, cand) -> tuple[list, pd.DataFrame]:
    s = d[d["season"] == season]
    refits = list(pd.date_range(s["play_date"].min(), s["play_date"].max(), freq=f"{config.TEST1_WF_STEP_DAYS}D"))
    rows, preds = [], []
    for i, T in enumerate(refits):
        t0 = time.perf_counter()
        prior = d[d["play_date"] < T].reset_index(drop=True)
        nxt = refits[i + 1] if i + 1 < len(refits) else s["play_date"].max() + pd.Timedelta(days=1)
        week = d[(d["play_date"] >= T) & (d["play_date"] < nxt) & (d["season"] == season)].reset_index(drop=True)
        if cand == "seasonal":
            m, sh = fit_and_shrink(prior, r, b0)
            p, conv = score(m, sh, week, r, b0), m.converged
        else:
            m = recent_fit(prior, r, b0, int(cand))
            p, conv = recent_predict(m, week, r, b0), m.converged
        y = week["strategic"].to_numpy(float)
        rows.append(dict(season=season, candidate=str(cand), refit_date=str(T.date()), week_rows=len(week),
                         converged=conv, week_log_loss_sum=float(log_loss(p, y).sum()),
                         seconds=time.perf_counter() - t0))
        preds.append(pd.DataFrame({"p": p, "y": y, "b_ref": week[rho_col(config.TEST1_CALIB_REF_RHO)].to_numpy()}))
    return rows, pd.concat(preds, ignore_index=True)


def main() -> None:
    keep_awake()
    d, r = load_rows(config.TEST1_RESPONSE_BELIEF_WINDOW)
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    cands = ["seasonal"] + list(config.TEST1_RESPONSE_WINDOWS)
    rows, totals, bands26 = [], [], {}
    for season in (config.TEST1_SELECT_SEASON, config.TEST1_CHECK_SEASON):
        for c in cands:
            wr, pr = walk(d, season, r, b0, c)
            rows += wr
            ll = float(sum(x["week_log_loss_sum"] for x in wr) / sum(x["week_rows"] for x in wr))
            totals.append(dict(season=season, candidate=str(c), log_loss=ll, pas=int(sum(x["week_rows"] for x in wr)),
                               all_converged=all(x["converged"] for x in wr), predicted=float(pr["p"].mean()),
                               actual=float(pr["y"].mean())))
            if season == config.TEST1_CHECK_SEASON:
                bands26[str(c)] = bands(pr["p"].to_numpy(), pr["y"].to_numpy(), pr["b_ref"].to_numpy())
            log(f"{season} {c}: next-week log loss {ll:.6f}")
            pd.DataFrame(rows).to_csv(config.TEST1_RESPONSE_CSV, index=False)
    tot = pd.DataFrame(totals)
    sel = tot[tot["season"] == config.TEST1_SELECT_SEASON]
    chosen = str(sel.loc[sel["log_loss"].idxmin(), "candidate"])
    out = {"decision": "D209", "belief_window_pas": config.TEST1_RESPONSE_BELIEF_WINDOW, "b0": b0,
           "candidates": [str(c) for c in cands], "window_unit": "days with games before the refit date",
           "chosen_on_2025": chosen, "totals": totals, "bands_2026_ref_rho": bands26}
    config.TEST1_RESPONSE_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(tot.to_string(index=False))
    print("chosen on 2025:", chosen)


if __name__ == "__main__":
    main()
