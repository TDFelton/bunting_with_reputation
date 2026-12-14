"""Phase 2, substep 2.1b (D159, D161-D162): Test 1's profile likelihood over rho and its batter-grouped CV check,
on 2023-2025.

For each rho in the grid, and for the no-b baseline:
1. Fit opponent.AlignmentModel on every 2023-25 Test 1 row (2.1a). Record the log likelihood (nats), iterations,
   convergence, and the point estimates of b and b x speed (their CIs are 2.1c's). The likelihood-ratio statistic
   2 (llf_rho - llf_baseline) is reported as computed; it treats PAs as independent (D159), so it is not a test yet.
2. Batter-grouped 5-fold CV (pitch_models.batter_folds, CV_SEED): mean held-out log loss per PA (nats), and its
   batter-paired SE against the CV-best model (pitch_models.paired_se).
The profile picks the rho with the highest log likelihood; the CV picks the lowest mean log loss. Both are flagged
if they sit at an end of the grid (D159: stop and ask). 2026 is not touched here (2.1c).

--extended (D162): the grid adds config.TEST1_RHO_EXTENSION, and a "rho_to_0" model replaces b by
c = (bunts so far - b0 x PAs so far), the exact limit of (b - b0) / rho as rho -> 0, since
b_t - b0 = rho * sum_{s<t} (1[bunt_s] - b_s) and every b_s -> b0. Its b x speed term becomes c x speed; the b0 x speed
part of the limit is linear in speed, which the speed spline spans within its knot range (inferred: a cubic B-spline
basis with an intercept spans linear functions there). Writes the *_extended files; the first run's are kept.
Writes results/phase2/test1_profile[_extended].csv, .json and test1_params_2023_2025[_extended].json.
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
from buntrl.opponent import AlignmentModel, beliefs  # noqa: E402
from buntrl.pitch_models import batter_folds, paired_se  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402

BASELINE = "no_b"
LIMIT = "rho_to_0"


def per_pa_log_loss(m: AlignmentModel, d: pd.DataFrame) -> np.ndarray:
    """Each PA's held-out log loss, -ln P(the alignment that happened), in nats."""
    p = np.clip(m.predict_proba(d), config.PROB_CLIP, 1 - config.PROB_CLIP)
    y = d["strategic"].to_numpy(float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def add_extension_columns(bel: pd.DataFrame, rhos) -> pd.DataFrame:
    """Belief columns for rhos not in the grid file, and the rho -> 0 limit covariate, from the bunt history."""
    h = pd.read_parquet(config.BUNT_HISTORY_FILE).sort_values(["batter", "seq"]).reset_index(drop=True)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    new = h[PA_KEY].copy()
    for r in rhos:
        if rho_col(r) not in bel.columns:
            new[rho_col(r)] = beliefs(h["batter"].to_numpy(), h["bunt_attempt"].to_numpy(), r, b0)
    bunts_before = h.groupby("batter")["bunt_attempt"].cumsum() - h["bunt_attempt"]
    pas_before = h.groupby("batter").cumcount()
    new[LIMIT] = bunts_before - b0 * pas_before
    return bel.merge(new, on=PA_KEY, how="left")


def main(extended: bool) -> None:
    keep_awake()
    grid = config.TEST1_RHO_GRID_EXTENDED if extended else config.TEST1_RHO_GRID
    bel = pd.read_parquet(config.BELIEFS_GRID_FILE)
    if extended:
        bel = add_extension_columns(bel, grid)
    d, _ = test1_rows(bel)
    d = d[d["season"].isin(config.TEST1_FIT_SEASONS)].reset_index(drop=True)
    folds = batter_folds(d["batter"].to_numpy())
    log(f"2023-25 rows: {len(d):,}, batters {d['batter'].nunique()}, grid {len(grid)} rho, extended {extended}")

    specs = [(BASELINE, None, None)] + ([(LIMIT, None, LIMIT)] if extended else []) + \
            [(f"{r:.6f}", r, rho_col(r)) for r in grid]
    rows, params, cv_loss = [], {}, {}
    for label, r, col in specs:
        t0 = time.perf_counter()
        with_b = col is not None
        x = d.assign(b=d[col]) if with_b else d
        m = AlignmentModel(with_b=with_b).fit(x, cov=False)
        row = dict(model=label, rho=r, log_lik=m.llf, iterations=m.n_iter, converged=m.converged, parameters=len(m.params))
        if with_b:
            row.update(b_coef=m.params[m.names.index("b")], b_x_speed_coef=m.params[m.names.index("b_x_speed_c")])
        params[label] = dict(zip(m.names, m.params))
        loss = np.empty(len(x))
        fold_ok = []
        for k in range(config.CV_FOLDS):
            te = folds == k
            mk = AlignmentModel(with_b=with_b).fit(x[~te], cov=False)
            fold_ok.append(mk.converged)
            loss[te] = per_pa_log_loss(mk, x[te])
        cv_loss[label] = loss
        row.update(cv_mean_log_loss=float(loss.mean()), cv_folds_converged=int(sum(fold_ok)))
        rows.append(row)
        log(f"{label}: llf {m.llf:.2f}, cv {loss.mean():.6f}, {time.perf_counter() - t0:.0f} s")

    t = pd.DataFrame(rows)
    base_llf = float(t.loc[t["model"] == BASELINE, "log_lik"].iloc[0])
    t["lr_vs_no_b_naive"] = 2 * (t["log_lik"] - base_llf)
    on_grid = t[t["rho"].notna()]
    prof_best = on_grid.loc[on_grid["log_lik"].idxmax(), "model"]
    cv_grid_best = on_grid.loc[on_grid["cv_mean_log_loss"].idxmin(), "model"]
    cv_best = t.loc[t["cv_mean_log_loss"].idxmin(), "model"]
    t["cv_diff_vs_cv_best"] = t["cv_mean_log_loss"] - t.loc[t["model"] == cv_best, "cv_mean_log_loss"].iloc[0]
    t["cv_paired_se_vs_cv_best"] = [0.0 if mdl == cv_best else paired_se(cv_loss[mdl] - cv_loss[cv_best], d["batter"])
                                    for mdl in t["model"]]
    ends = {f"{grid[0]:.6f}", f"{grid[-1]:.6f}"}
    out = {"fit_rows": len(d), "fit_batters": int(d["batter"].nunique()), "baseline_log_lik": base_llf,
           "grid": list(grid), "profile_best_rho": float(prof_best), "profile_best_at_grid_end": prof_best in ends,
           "cv_best_on_grid": cv_grid_best, "cv_best_on_grid_at_grid_end": cv_grid_best in ends,
           "cv_best_any_model": cv_best, "cv_picks_same_rho_as_profile": cv_grid_best == prof_best,
           "all_full_fits_converged": bool(t["converged"].all()),
           "all_cv_folds_converged": bool((t["cv_folds_converged"] == config.CV_FOLDS).all()),
           "note": "lr_vs_no_b_naive treats PAs as independent; batter-level inference is 2.1c's"}
    if extended:
        lim = t[t["model"] == LIMIT].iloc[0]
        out["limit_model"] = dict(log_lik=float(lim["log_lik"]), cv_mean_log_loss=float(lim["cv_mean_log_loss"]),
                                  log_lik_minus_profile_best=float(lim["log_lik"] - on_grid["log_lik"].max()))
    csv_path, json_path, params_path = ((config.TEST1_PROFILE_EXT_CSV, config.TEST1_PROFILE_EXT_JSON, config.TEST1_PARAMS_EXT_JSON)
                                        if extended else (config.TEST1_PROFILE_CSV, config.TEST1_PROFILE_JSON, config.TEST1_PARAMS_JSON))
    config.PHASE2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(jsonable(out), indent=1))
    params_path.write_text(json.dumps(jsonable(params), indent=1))
    print(t.to_string())
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main(extended="--extended" in sys.argv)
