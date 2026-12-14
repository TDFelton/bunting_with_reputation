"""Phase 2, substep 2.1c-2 (D171): Test 1 with season-specific belief coefficients, shrunk toward their center.

Model, fit on 2023-25: opponent.AlignmentModel with the D159 controls, splines and season dummies, and the four belief
terms (b_s, b_s x speed, d, d x speed; b_s at RHO_S, d = b_f - b_s) given one coefficient per season. For each rho_f
of c-3's profile (D168):
1. the log likelihood (profile over rho_f) and batter-clustered SEs;
2. DerSimonian-Laird shrinkage of each belief term's three season estimates toward their random-effects center
   (opponent.dl_shrink; terms shrunk separately);
3. the "center model": the same fit with the belief terms set to their centers, which predicts 2026 (and later the
   MDP's alignment draw): 2026 log loss per PA (nats) and, at rho-hat_f, calibration by b_f bin.
rho-hat_f = the rho_f with the highest log likelihood. Its cluster-adjusted interval keeps every rho_f with
2 (llf_max - llf) <= TEST1_LR_CRITICAL x c, where c = the mean over the 12 belief coefficients of clustered variance /
model-based variance at rho-hat_f (a first-order design-effect correction; an approximation).
Writes results/phase2/test1_seasonal.csv (per rho_f) and .json.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.opponent import AlignmentModel, dl_shrink  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase2_test1_check import GAP, with_beliefs  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from phase2_test1_profile import add_extension_columns, per_pa_log_loss  # noqa: E402

BASE_TERMS = ("bs", "d")                       # each also gets a x speed term inside AlignmentModel
CENTER_NAMES = {"bs": "b", "bs_x_speed_c": "b_x_speed_c", "d": GAP, "d_x_speed_c": f"{GAP}_x_speed_c"}


def seasonal_columns(x: pd.DataFrame, seasons, b0: float) -> tuple[pd.DataFrame, tuple]:
    """One column per belief term and season: the term where season == t, else 0.

    b_s enters as b_s - b0 (run 2, D172): b_s sits near b0, not 0, so with an uncentered b_s each season's dummy was
    estimated jointly with that season's b_s slope, and swapping in the center slope shifted the predicted level
    (run 1's 2026 level gap was 0.022). Measured from b0, a season's dummy is the level for a hitter at the league rate.
    d = b_f - b_s already sits near 0."""
    cols, names = {}, []
    for term, src, shift in (("bs", "b", b0), ("d", GAP, 0.0)):
        for t in seasons:
            name = f"{term}_{t}"
            cols[name] = np.where(x["season"].to_numpy() == t, x[src].to_numpy(float) - shift, 0.0)
            names.append(name)
    return x.assign(**cols), tuple(names)


def center_model(m: AlignmentModel, centers: dict) -> AlignmentModel:
    """The fitted seasonal model with its belief terms replaced by single terms at their centers (D171)."""
    cm = copy.copy(m)
    cm.with_b, cm.extra, cm.res = True, (GAP,), None
    cm.names = cm._names()
    by_name = dict(zip(m.names, m.params))
    rev = {v: k for k, v in CENTER_NAMES.items()}
    cm.params = np.array([centers[rev[n]] if n in rev else by_name[n] for n in cm.names])
    return cm


def centered_beliefs(d: pd.DataFrame, r: float, b0: float) -> pd.DataFrame:
    """b = b_s - b0 and d = b_f - b_s, the center model's inputs (run 2, D172)."""
    x = with_beliefs(d, d[rho_col(r)], d[rho_col(config.RHO_S)])
    return x.assign(b=x["b"] - b0)


def fit_seasonal(fit: pd.DataFrame, r: float, seasons, b0: float, cov_type: str = "cluster"):
    x = with_beliefs(fit, fit[rho_col(r)], fit[rho_col(config.RHO_S)])
    x, extra = seasonal_columns(x, seasons, b0)
    m = AlignmentModel(with_b=False, extra=extra)
    m.fit(x, groups=x["batter"]) if cov_type == "cluster" else m.fit(x, cov=False)
    return m


def shrink_all(m: AlignmentModel, seasons) -> dict:
    """DL shrinkage of each of the four belief terms across seasons."""
    v = np.diag(np.asarray(m.res.cov_params()))
    out = {}
    for term in ("bs", "bs_x_speed_c", "d", "d_x_speed_c"):
        base, suffix = (term.split("_x_")[0], "_x_speed_c") if "_x_" in term else (term, "")
        idx = [m.names.index(f"{base}_{t}{suffix}") for t in seasons]
        r = dl_shrink(m.params[idx], v[idx])
        out[term] = dict(by_season={str(t): dict(est=float(m.params[i]), se=float(np.sqrt(v[i])), shrunk=s)
                                    for t, i, s in zip(seasons, idx, r["shrunk"])},
                         tau2=r["tau2"], q=r["q"], center=r["center"], center_se=r["center_se"])
    return out


def main() -> None:
    rates = sorted(pd.read_csv(config.TWO_BELIEF_REFINE_CSV)["rho_fast"].astype(float))
    bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), sorted(set(rates) | {config.RHO_S}))
    d, _ = test1_rows(bel)
    fit = d[d["season"].isin(config.TEST1_FIT_SEASONS)].reset_index(drop=True)
    chk = d[d["season"] == config.TEST1_CHECK_SEASON].reset_index(drop=True)
    seasons = tuple(config.TEST1_FIT_SEASONS)
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())

    rows, shrinks, centers_by_rho = [], {}, {}
    for r in rates:
        m = fit_seasonal(fit, r, seasons, b0)
        sh = shrink_all(m, seasons)
        centers = {k: v["center"] for k, v in sh.items()}
        cm = center_model(m, centers)
        x26 = centered_beliefs(chk, r, b0)
        rows.append(dict(rho_fast=r, log_lik=m.llf, converged=m.converged, log_loss_2026_center=float(per_pa_log_loss(cm, x26).mean()),
                         **{f"center_{k}": v for k, v in centers.items()}, **{f"tau2_{k}": sh[k]["tau2"] for k in sh}))
        shrinks[r], centers_by_rho[r] = sh, cm
        log(f"rho_f {r}: llf {m.llf:.2f}, 2026 log loss (center) {rows[-1]['log_loss_2026_center']:.6f}")
    t = pd.DataFrame(rows)
    best = float(t.loc[t["log_lik"].idxmax(), "rho_fast"])
    best_2026 = float(t.loc[t["log_loss_2026_center"].idxmin(), "rho_fast"])

    # Design effect at rho-hat_f: clustered / model-based variance of the 12 belief coefficients.
    mc = fit_seasonal(fit, best, seasons, b0)
    mn = fit_seasonal(fit, best, seasons, b0, cov_type="naive")
    idx = [mc.names.index(n) for n in mc.extra] + [mc.names.index(f"{n}_x_speed_c") for n in mc.extra]
    ratio = np.diag(np.asarray(mc.res.cov_params()))[idx] / np.diag(np.asarray(mn.res.cov_params()))[idx]
    c = float(ratio.mean())
    t["lr_drop"] = 2 * (t["log_lik"].max() - t["log_lik"])
    inside = t.loc[t["lr_drop"] <= config.TEST1_LR_CRITICAL * c, "rho_fast"]
    naive_inside = t.loc[t["lr_drop"] <= config.TEST1_LR_CRITICAL, "rho_fast"]

    # 2026 calibration with the center model at rho-hat_f.
    cm = centers_by_rho[best]
    x26 = centered_beliefs(chk, best, b0)
    p26 = cm.predict_proba(x26)
    bins = pd.cut(chk[rho_col(best)], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    calib = (pd.DataFrame({"bin": bins, "pred": p26, "actual": chk["strategic"]})
             .groupby("bin").agg(pas=("pred", "size"), predicted=("pred", "mean"), actual=("actual", "mean")))
    calib["gap"] = calib["actual"] - calib["predicted"]
    prev = json.loads(config.TEST1_CHECK_JSON.read_text())["calibration_2026"]["by_b_f_bin"]

    out = {"run": 2, "b_s_centered_at_b0": b0, "rho_s": config.RHO_S, "seasons": list(seasons), "fit_rows": len(fit), "rows_2026": len(chk),
           "all_converged": bool(t["converged"].all()), "rho_hat_f": best,
           "rho_hat_at_grid_end": best in (rates[0], rates[-1]),
           "design_effect_c": c, "design_effect_by_coefficient": dict(zip([mc.names[i] for i in idx], ratio.tolist())),
           "interval_cluster_adjusted": [float(inside.min()), float(inside.max())],
           "interval_naive": [float(naive_inside.min()), float(naive_inside.max())],
           "interval_note": "grid points only; an end at a grid end means the interval may extend beyond the grid",
           "rho_f_best_on_2026_center": best_2026,
           "shrinkage_at_rho_hat": shrinks[best],
           "calibration_2026_center": dict(predicted=float(p26.mean()), actual=float(chk["strategic"].mean()),
                                           by_b_f_bin=calib.reset_index().to_dict("records")),
           "calibration_2026_pooled_D169": prev}
    config.PHASE2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(config.TEST1_SEASONAL_CSV, index=False)
    config.TEST1_SEASONAL_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(t.to_string())
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
