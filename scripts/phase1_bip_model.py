"""PLAN 1.6e: fit the chosen ball-in-play logit (D119) on all fitting rows, measure its Strategic effect, check and
save it for the simulator.

Data: the 2023-2025 swing-away balls in play inside the simulator with an as-of speed (as in 1.6b). The model is
bip_models.BipLogit (interactions off), C chosen by the same inner-hold-out grid search as in the CV. 2026 is never
read.

Strategic effect (D114's note): every fitting play is predicted twice, once with f = Normal and once with
f = Strategic, all else equal; the effect is the mean difference in each class's probability and in the hit
probability (single + double + triple + home run), over all plays and over the plays that faced Strategic. The raw
Strategic - Normal difference in class shares is shown next to it (it mixes in which states Strategic is used).
95% CI: batter-cluster bootstrap, BIP_BOOT_REPS resamples of hitters with replacement; each refit keeps the full
fit's C and spline knots and starts from its coefficients (assumptions, D124). Percentile intervals.

Checks: in-sample calibration by class within zone, base-out state, alignment, speed decile and xwOBA decile;
probabilities sum to 1; every (state, class) the model allows has a runner-advancement row (1.6c).
Writes results/phase1/bip_logit.pkl (the model), bip_logit_coefficients.json, bip_model_calibration.csv and
bip_model_checks.json.
Usage: python scripts/phase1_bip_model.py [--quick]   (--quick: a share of batters and 5 resamples; nothing written)
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.bip import BIP_CLASSES  # noqa: E402
from buntrl.bip_models import BipLogit, N_ZONES, indices, mask, save_model  # noqa: E402
from buntrl.data import BASE_OUT_STATES  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402
from phase1_swing_away_checks import table  # noqa: E402

HITS = [BIP_CLASSES.index(c) for c in ("single", "double", "triple", "home_run")]


def effects(p_normal: np.ndarray, p_strategic: np.ndarray, faced: np.ndarray) -> dict:
    """Mean Strategic - Normal difference per class and in hit probability, over all plays and over those that
    faced Strategic."""
    diff = p_strategic - p_normal
    out = {}
    for name, rows in (("all_plays", slice(None)), ("plays_that_faced_strategic", faced)):
        m = diff[rows].mean(axis=0)
        out[name] = {**dict(zip(BIP_CLASSES, m)), "hit": float(m[HITS].sum())}
    return out


def flatten(e: dict) -> dict:
    return {f"{k}/{c}": v for k, d in e.items() for c, v in d.items()}


def main(quick: bool) -> None:
    keep_awake()
    t = pd.read_parquet(config.BIP_TABLE_FILE)
    d = t[t["season"].isin(config.SIM_FIT_SEASONS) & t["in_simulator"] & t["speed"].notna()].reset_index(drop=True)
    if quick:
        keep = np.random.default_rng(config.CV_SEED).permutation(d["batter"].unique())
        d = d[d["batter"].isin(keep[: int(len(keep) * config.PITCH_MODELS_QUICK_SHARE)])].reset_index(drop=True)
    y = d["bip_class"].map({c: i for i, c in enumerate(BIP_CLASSES)}).to_numpy()
    log(f"fitting rows: {len(d):,}, {d['batter'].nunique()} batters")

    t0 = time.perf_counter()
    m = BipLogit(len(BIP_CLASSES), config.CV_SEED).fit(d, y)
    log(f"fit: C = {m.c}, {m.n_iter} lbfgs iterations, {time.perf_counter() - t0:.0f} s")
    state = indices(d)[0]
    allowed = m.allowed[state]
    x_n, x_s = m.design(d.assign(alignment="Normal")), m.design(d.assign(alignment="Strategic"))
    p = m.predict_proba(d)
    faced = (d["alignment"] == "Strategic").to_numpy()
    est = effects(mask(m.model.predict_proba(x_n), allowed), mask(m.model.predict_proba(x_s), allowed), faced)
    raw = {c: float((y[faced] == i).mean() - (y[~faced] == i).mean()) for i, c in enumerate(BIP_CLASSES)}
    raw["hit"] = float(np.isin(y[faced], HITS).mean() - np.isin(y[~faced], HITS).mean())

    # Batter-cluster bootstrap of the Strategic effect.
    reps = 5 if quick else config.BIP_BOOT_REPS
    rng = np.random.default_rng(config.BIP_BOOT_SEED)
    rows_of = d.groupby("batter").indices
    batters = np.array(list(rows_of))
    x = m.design(d)
    boot, iters = [], []
    for b in range(reps):
        idx = np.concatenate([rows_of[u] for u in rng.choice(batters, size=len(batters), replace=True)])
        if len(np.unique(y[idx])) < len(BIP_CLASSES):
            raise ValueError("a bootstrap resample lacks a class")
        lr = LogisticRegression(C=m.c, fit_intercept=False, max_iter=config.LOGIT_MAX_ITER, tol=config.LOGIT_TOL,
                                warm_start=True)
        lr.coef_ = m.model.coef_.copy()      # start from the full fit (warm start)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            lr.fit(x[idx], y[idx])
        iters.append(int(np.max(lr.n_iter_)))
        boot.append(flatten(effects(mask(lr.predict_proba(x_n[idx]), allowed[idx]),
                                    mask(lr.predict_proba(x_s[idx]), allowed[idx]), faced[idx])))
        if (b + 1) % 10 == 0 or quick:
            log(f"bootstrap {b + 1}/{reps}")
    boot = pd.DataFrame(boot)
    lo, hi = (1 - config.CI_LEVEL) / 2, 1 - (1 - config.CI_LEVEL) / 2
    ci = {k: {"estimate": v, "lo": float(boot[k].quantile(lo)), "hi": float(boot[k].quantile(hi)),
              "boot_sd": float(boot[k].std())} for k, v in flatten(est).items()}

    # In-sample calibration and checks.
    groups = {"zone": d["zone"].to_numpy(), "base_out": pd.Categorical(d["base_out_bip"], BASE_OUT_STATES),
              "alignment": d["alignment"].to_numpy(),
              "speed_decile": pd.qcut(d["speed"], 10, labels=False) + 1,
              "xwoba_decile": pd.qcut(d["xwoba"], 10, labels=False) + 1}
    cal = table("bip", BIP_CLASSES, y, p, groups)
    adv = pd.read_csv(config.RUNNER_ADVANCEMENT_FILE)
    adv_rows = set(zip(adv["start_state"], adv["bip_class"]))
    allowed_rows = {(BASE_OUT_STATES[s], BIP_CLASSES[c]) for s, c in zip(*np.nonzero(m.allowed))}
    checks = {"rows": len(d), "batters": int(d["batter"].nunique()), "fit": m.summary(),
              "rows_sum_to_one_max_error": float(np.abs(p.sum(axis=1) - 1).max()),
              "allowed_rows_without_advancement": sorted(allowed_rows - adv_rows),
              "allowed_state_class_rows": len(allowed_rows),
              "largest_calibration_gap": {g: {"max_abs_diff": float(c["diff"].abs().max()),
                                              "at": c.loc[c["diff"].abs().idxmax(), ["class", "group"]].astype(str).tolist()}
                                          for g, c in cal.groupby("grouping")},
              "strategic_effect": ci, "raw_strategic_minus_normal_share": raw,
              "bootstrap": {"reps": reps, "seed": config.BIP_BOOT_SEED, "max_lbfgs_iterations": max(iters),
                            "all_converged": max(iters) < config.LOGIT_MAX_ITER}}
    assert checks["rows_sum_to_one_max_error"] < 1e-9
    assert not checks["allowed_rows_without_advancement"]
    print(json.dumps(jsonable({k: v for k, v in checks.items() if k != "fit"}), indent=1))
    if quick:
        log("quick run done; nothing written")
        return
    save_model(m)
    knots = {f: b.bsplines_[0].t.tolist() for f, b in (("speed", m.speed_basis), ("xwoba", m.xwoba_basis))}
    columns = (list(BASE_OUT_STATES) + [f"zone_{z}" for z in config.ZONES[1:]] + ["strategic"]
               + [f"speed_spline_{i}" for i in range(m.speed_basis.n_features_out_)]
               + [f"xwoba_spline_{i}" for i in range(m.xwoba_basis.n_features_out_)])
    assert len(columns) == m.n_columns and N_ZONES == len(config.ZONES)
    config.BIP_MODEL_COEF_FILE.write_text(json.dumps(jsonable(
        {"classes": BIP_CLASSES, "C": m.c, "columns": columns, "coef": m.model.coef_, "spline_knots": knots,
         "allowed": m.allowed}), indent=1))
    cal.to_csv(config.BIP_MODEL_CALIBRATION_FILE, index=False)
    config.BIP_MODEL_CHECKS_FILE.write_text(json.dumps(jsonable(checks), indent=1))
    log("written")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
