"""Phase 2, substep 2.1c-1 (D166, D168): Test 1's 2026 check, the response size, and collinearity.

Model: opponent.AlignmentModel with b = b_s (rho_s = RHO_S) and the gap d = b_f - b_s (D163-D166), fit on 2023-25.
1. 2026 check (D156): for every rho_f of c-3's profile, fit on 2023-25 and score held-out 2026 (log loss per PA,
   nats; 2026 coded as 2025's season). Which rho_f does 2026 favor? Calibration at rho-hat_f: predicted vs. actual
   Strategic share overall and by b_f bin.
2. Response size at rho-hat_f (read from TWO_BELIEF_REFINE_JSON), on a seeded sample of 2023-25 rows:
   - Delta P(Strategic) as b_f goes from 0 to TEST1_B_REFERENCE with each row's b_s fixed, overall and by speed
     quartile (the belief x speed terms);
   - per bunt: b_f -> b_f + rho_f (1 - b_f) with b_s fixed (the MDP's view, D166), and with b_s also moving by
     rho_s (1 - b_s) (for comparison).
   95% CIs from TEST1_PARAM_DRAWS draws of the coefficients from their batter-clustered covariance.
3. Collinearity: variance inflation factors of the belief terms and linear speed and xwOBA on the fitting rows.
Writes results/phase2/test1_check_2026.csv (per rho_f) and .json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.opponent import AlignmentModel  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from phase2_test1_profile import add_extension_columns, per_pa_log_loss  # noqa: E402

GAP = "d"


def with_beliefs(d: pd.DataFrame, b_f, b_s) -> pd.DataFrame:
    return d.assign(b=b_s, **{GAP: np.asarray(b_f) - np.asarray(b_s)})


def mean_p(m: AlignmentModel, x: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Mean P(Strategic) over rows, for each coefficient vector (rows of beta)."""
    return (1.0 / (1.0 + np.exp(-(x @ beta.T)))).mean(axis=0)


def vif(frame: pd.DataFrame) -> dict:
    """Variance inflation factor of each column: the diagonal of the inverse correlation matrix."""
    inv = np.linalg.inv(np.corrcoef(frame.to_numpy(float), rowvar=False))
    return dict(zip(frame.columns, np.diag(inv)))


def main() -> None:
    prof = pd.read_csv(config.TWO_BELIEF_REFINE_CSV)
    rho_hat = float(json.loads(config.TWO_BELIEF_REFINE_JSON.read_text())["best_pair"]["rho_fast"])
    rates = sorted(prof["rho_fast"].astype(float))
    bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), sorted(set(rates) | {config.RHO_S}))
    d, _ = test1_rows(bel)
    fit = d[d["season"].isin(config.TEST1_FIT_SEASONS)].reset_index(drop=True)
    chk = d[d["season"] == config.TEST1_CHECK_SEASON].reset_index(drop=True)
    log(f"fit {len(fit):,} rows, 2026 {len(chk):,}; rho-hat_f = {rho_hat}")

    # 1. 2026 check over rho_f.
    rows = []
    for r in rates:
        m = AlignmentModel(extra=(GAP,)).fit(with_beliefs(fit, fit[rho_col(r)], fit[rho_col(config.RHO_S)]), cov=False)
        x26 = with_beliefs(chk, chk[rho_col(r)], chk[rho_col(config.RHO_S)])
        rows.append(dict(rho_fast=r, fit_log_lik=m.llf, log_loss_2026=float(per_pa_log_loss(m, x26).mean()),
                         log_lik_2026=m.log_lik(x26)))
        log(f"rho_f {r}: 2026 log loss {rows[-1]['log_loss_2026']:.6f}")
    t = pd.DataFrame(rows)
    best_2026 = float(t.loc[t["log_loss_2026"].idxmin(), "rho_fast"])

    # Fit at rho-hat_f with clustered SEs; 2026 calibration.
    xf = with_beliefs(fit, fit[rho_col(rho_hat)], fit[rho_col(config.RHO_S)])
    m = AlignmentModel(extra=(GAP,)).fit(xf, groups=xf["batter"])
    x26 = with_beliefs(chk, chk[rho_col(rho_hat)], chk[rho_col(config.RHO_S)])
    p26 = m.predict_proba(x26)
    bins = pd.cut(chk[rho_col(rho_hat)], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    calib = (pd.DataFrame({"bin": bins, "pred": p26, "actual": chk["strategic"]})
             .groupby("bin").agg(pas=("pred", "size"), predicted=("pred", "mean"), actual=("actual", "mean")))
    calib["gap"] = calib["actual"] - calib["predicted"]

    # 2. Response size with parameter draws from the clustered covariance.
    rng = np.random.default_rng(config.CV_SEED)
    s = xf.sample(min(config.TEST1_EFFECT_SAMPLE, len(xf)), random_state=config.CV_SEED).reset_index(drop=True)
    beta = np.vstack([m.params, rng.multivariate_normal(m.params, np.asarray(m.res.cov_params()), config.TEST1_PARAM_DRAWS)])
    b_s, b_f = s["b"].to_numpy(), s[rho_col(rho_hat)].to_numpy()

    def contrast(sub, bf0, bs0, bf1, bs1) -> dict:
        x0, x1 = m.design(with_beliefs(sub, bf0, bs0)), m.design(with_beliefs(sub, bf1, bs1))
        p0, p1 = mean_p(m, x0, beta), mean_p(m, x1, beta)
        diff = p1 - p0
        return dict(p_before=float(p0[0]), p_after=float(p1[0]), delta=float(diff[0]),
                    ci95=[float(np.quantile(diff[1:], 0.025)), float(np.quantile(diff[1:], 0.975))])

    ref = config.TEST1_B_REFERENCE
    effects = {
        "b_f_0_to_reference_b_s_fixed": contrast(s, np.zeros(len(s)), b_s, np.full(len(s), ref), b_s),
        "per_bunt_b_s_fixed": contrast(s, b_f, b_s, b_f + rho_hat * (1 - b_f), b_s),
        "per_bunt_both_move": contrast(s, b_f, b_s, b_f + rho_hat * (1 - b_f), b_s + config.RHO_S * (1 - b_s)),
    }
    q = pd.qcut(s["speed"], config.TEST1_SPEED_GROUPS, labels=False)
    by_speed = {}
    for g in range(config.TEST1_SPEED_GROUPS):
        sub = s[q == g]
        e = contrast(sub, np.zeros(len(sub)), sub["b"].to_numpy(), np.full(len(sub), ref), sub["b"].to_numpy())
        by_speed[f"q{g + 1}"] = dict(speed_min=float(sub["speed"].min()), speed_max=float(sub["speed"].max()), **e)

    # 3. Collinearity.
    sc = xf["speed"] - m.speed_mean
    v = vif(pd.DataFrame({"b_s": xf["b"], "b_s_x_speed_c": xf["b"] * sc, GAP: xf[GAP], f"{GAP}_x_speed_c": xf[GAP] * sc,
                          "speed": xf["speed"], "xwoba": xf["xwoba"]}))
    se = np.sqrt(np.diag(np.asarray(m.res.cov_params())))
    out = {"rho_s": config.RHO_S, "rho_hat_f": rho_hat, "fit_rows": len(fit), "rows_2026": len(chk),
           "rho_f_best_on_2026": best_2026, "rho_f_best_on_2026_equals_rho_hat": best_2026 == rho_hat,
           "clustered": {n: dict(coef=float(m.params[i]), se=float(se[i])) for i, n in enumerate(m.names)
                         if n in ("b", "b_x_speed_c", GAP, f"{GAP}_x_speed_c")},
           "calibration_2026": dict(predicted=float(p26.mean()), actual=float(chk["strategic"].mean()),
                                    by_b_f_bin=calib.reset_index().to_dict("records")),
           "effects": effects, "b_f_0_to_reference_by_speed_quartile": by_speed,
           "effect_sample_rows": len(s), "param_draws": config.TEST1_PARAM_DRAWS,
           "vif": v, "vif_warning": {k: val > config.TEST1_VIF_WARN for k, val in v.items()},
           "note": "b in the model is b_s; d = b_f - b_s. Delta P CIs use the clustered covariance at fixed rho; "
                   "rho_f's own uncertainty is the bootstrap's (2.1c-2)."}
    config.PHASE2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(config.TEST1_CHECK_CSV, index=False)
    config.TEST1_CHECK_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(t.to_string())
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
