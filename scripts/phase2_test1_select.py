"""Phase 2, D173 (Thomas, option 2): choose rho_f without 2026, then test once on 2026.

Same model as phase2_test1_seasonal.py (run 2, D172): season-specific belief coefficients (b_s - b0, b_s x speed,
d = b_f - b_s, d x speed), DerSimonian-Laird shrinkage, belief terms at their centers to predict a later season.
1. Selection: for each rho_f of c-3's grid (D168), fit on TEST1_SELECT_FIT_SEASONS (2023-24), predict
   TEST1_SELECT_SEASON (2025, coded as 2024's season level) with the center model, and pick the rho_f with the lowest
   2025 log loss per PA (nats). 2026 is not read in this step.
2. Test (once): refit on 2023-25 at the chosen rho_f and score 2026 with its center model: log loss, overall and
   by-b_f-bin calibration.
Caveats written to the output: with two fitting seasons the between-season variance is rough; b0 (the belief start and
centering constant, D136) is the 2023-25 league rate, so the selection step uses one league constant that includes
2025; and D172 already wrote the 2023-25 fit's 2026 losses at every rho_f, so the test number is not new information,
but the choice below is made without it.
Writes results/phase2/test1_seasonal_select.csv (selection, per rho_f) and .json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from phase2_test1_profile import add_extension_columns, per_pa_log_loss  # noqa: E402
from phase2_test1_seasonal import center_model, centered_beliefs, fit_seasonal, shrink_all  # noqa: E402


def centered_fit(fit: pd.DataFrame, r: float, seasons, b0: float):
    m = fit_seasonal(fit, r, seasons, b0)
    sh = shrink_all(m, seasons)
    return m, sh, center_model(m, {k: v["center"] for k, v in sh.items()})


def main() -> None:
    rates = sorted(pd.read_csv(config.TWO_BELIEF_REFINE_CSV)["rho_fast"].astype(float))
    bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), sorted(set(rates) | {config.RHO_S}))
    d, _ = test1_rows(bel)
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())

    # 1. Selection on 2025 from a 2023-24 fit (2026 rows are not used here).
    sel_seasons = tuple(config.TEST1_SELECT_FIT_SEASONS)
    fit = d[d["season"].isin(sel_seasons)].reset_index(drop=True)
    val = d[d["season"] == config.TEST1_SELECT_SEASON].reset_index(drop=True)
    rows = []
    for r in rates:
        m, sh, cm = centered_fit(fit, r, sel_seasons, b0)
        rows.append(dict(rho_fast=r, fit_log_lik=m.llf, converged=m.converged,
                         log_loss_2025_center=float(per_pa_log_loss(cm, centered_beliefs(val, r, b0)).mean()),
                         **{f"center_{k}": v["center"] for k, v in sh.items()},
                         **{f"tau2_{k}": v["tau2"] for k, v in sh.items()}))
        log(f"rho_f {r}: 2025 log loss {rows[-1]['log_loss_2025_center']:.6f}")
    t = pd.DataFrame(rows)
    chosen = float(t.loc[t["log_loss_2025_center"].idxmin(), "rho_fast"])
    log(f"chosen on 2025: rho_f = {chosen}")

    # 2. Test once on 2026 with the 2023-25 fit at the chosen rho_f.
    seasons = tuple(config.TEST1_FIT_SEASONS)
    fit25 = d[d["season"].isin(seasons)].reset_index(drop=True)
    chk = d[d["season"] == config.TEST1_CHECK_SEASON].reset_index(drop=True)
    m, sh, cm = centered_fit(fit25, chosen, seasons, b0)
    p26 = cm.predict_proba(centered_beliefs(chk, chosen, b0))
    loss26 = float(per_pa_log_loss(cm, centered_beliefs(chk, chosen, b0)).mean())
    bins = pd.cut(chk[rho_col(chosen)], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    calib = (pd.DataFrame({"bin": bins, "pred": p26, "actual": chk["strategic"]})
             .groupby("bin").agg(pas=("pred", "size"), predicted=("pred", "mean"), actual=("actual", "mean")))
    calib["gap"] = calib["actual"] - calib["predicted"]
    out = {"selection": dict(fit_seasons=list(sel_seasons), validation_season=config.TEST1_SELECT_SEASON,
                             fit_rows=len(fit), validation_rows=len(val), all_converged=bool(t["converged"].all()),
                             chosen_rho_f=chosen, chosen_at_grid_end=chosen in (rates[0], rates[-1])),
           "test_2026": dict(fit_seasons=list(seasons), rows=len(chk), rho_f=chosen, log_loss=loss26,
                             predicted=float(p26.mean()), actual=float(chk["strategic"].mean()),
                             by_b_f_bin=calib.reset_index().to_dict("records"), shrinkage=sh),
           "caveats": ["two fitting seasons make the between-season variance rough",
                       "b0 is the 2023-25 league rate (D136), a single constant that includes 2025",
                       "D172 already wrote the 2023-25 fit's 2026 loss at every rho_f; the choice here does not use it"]}
    config.PHASE2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(config.TEST1_SELECT_CSV, index=False)
    config.TEST1_SELECT_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(t.to_string())
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
