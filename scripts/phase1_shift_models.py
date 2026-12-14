"""PLAN 1.5c-2: the swing and swing-result models chosen in C1 (D098), fitted on 2023-2025 (A9) for the simulator.

For each model, swing (swing vs. take) and swing result (whiff, foul, in play):
  - base: zone x count cell rates by D084's rule, refitted on 2023-2025
  - by-zone per-batter shifts on top of it (SHIFT_FORM_CHOSEN), each fit run to the slope target by fit_to_convergence
    (noise around the target accepted, D100):
      league target (the sensitivity version), then
      similar-hitters target (A1b) with k = SHIFT_K_CHOSEN[model], plus its beta restarts from SHIFT_BETA_RESTARTS
The three seasons count equally (D101 Q2). Same pitches as 1.5a/1.5b: D081's selection with no-speed pitches dropped
(D082 assumption 2). A batter's similar-hitters features are his as-of speed and xwOBA at his last 2023-2025 pitch,
standardized over these batters (as in 1.5b); the neighbors' shifts use the league fit's prior. 2026 is never read.
Batters new in 2026 get their values in 1.5c-3.

Writes results/phase1/shift_models.json (fits, restarts, comparison with 1.5b's 2023-24 fits),
shift_models_estimates.csv (each batter's posterior and prior-mean shift per parameter) and shift_models_cell_rates.csv
(the base cell tables). Each finished fit is saved at once to shift_models_partial.json; --resume restarts saved fits
from their parameters. --quick runs on PITCH_MODELS_QUICK_SHARE of batters and writes nothing. The process asks
Windows not to sleep while it runs (no setting changes).
Usage: python scripts/phase1_shift_models.py [--quick] [--resume]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.batter_shifts import SharedPlusGroupCov, design, fit_to_convergence, neighbor_shifts, similar_hitters  # noqa: E402
from buntrl.pitch_models import COUNTS, N_CELLS  # noqa: E402
from phase1_batter_shifts import (MODELS, T0, batter_features, fit_record, integration_method, jsonable, load,  # noqa: E402
                                  log, model_inputs)
from phase1_batter_shifts_refit import keep_awake  # noqa: E402


def compare_with_1_5b(fit: dict, stored: dict) -> dict:
    """2023-2025 settings next to 1.5b's 2023-24 ones: means, SDs (sqrt of the covariance's diagonal) and beta."""
    return {"mu_now": fit["mu"], "mu_1_5b": stored["mu"], "sd_now": np.sqrt(np.diag(fit["cov"])),
            "sd_1_5b": np.sqrt(np.diag(np.array(stored["cov"]))), "beta_now": fit["beta"], "beta_1_5b": stored["beta"]}


def main(quick: bool, resume: bool) -> None:
    keep_awake()
    p = load(quick)
    p["test"] = False                      # 1.5c fits on every 2023-2025 pitch; nothing is scored here
    feats, feat_scale = batter_features(p)
    train_pitches = p.groupby("batter").size()
    stored = json.loads(config.BATTER_SHIFTS_FILE.read_text())["models"]
    partial_file = config.SHIFT_MODELS_PARTIAL_FILE
    ckpt = json.loads(partial_file.read_text()) if resume and partial_file.exists() and not quick else {}
    n_zones = len(config.ZONES)
    out, estimates, cell_rates = {}, [], []

    for name in MODELS:
        m = model_inputs(name, p, feats, train_pitches)
        log(f"{name}: {len(m.train):,} pitches, {len(m.tr_batters)} batters; cell table k = {m.base.k:.3f}")
        a = design(np.arange(N_CELLS) // len(COUNTS), n_zones, m.j)
        cm = SharedPlusGroupCov(n_zones, m.j)
        method = integration_method(a)
        k = min(config.SHIFT_K_CHOSEN[name], len(m.tr_batters) - 1)     # smaller only in a --quick run
        fits = {}

        def run(key, nbr=None, p0=None):
            """One fit to the slope target, saved as soon as it ends."""
            full = f"{name}/{key}"
            if full in ckpt:
                p0 = np.array(ckpt[full]["x"])
                log(f"{full}: resuming from saved parameters")
            log(f"{full}: fitting ({method})")
            t0 = time.perf_counter()
            fit = fit_to_convergence(m.counts, m.eta, a, cm, method, nbr=nbr, p0=p0, log=log)
            rec = {**fit_record(fit), "converged": fit["converged"], "rounds": fit["rounds"],
                   "seconds": time.perf_counter() - t0}
            log(f"{full}: converged {fit['converged']}, logml {fit['logml']:.4f}, beta {fit['beta']:.4f}, "
                f"slope {fit['max_abs_gradient']:.1e}, {rec['seconds']:.0f} s")
            if not quick:
                ckpt[full] = {"record": jsonable(rec), "x": [float(v) for v in fit["x"]]}
                partial_file.write_text(json.dumps(ckpt, indent=1))
            return fit, rec

        fits["league"] = run("league")
        league = fits["league"][0]
        nbr = neighbor_shifts(m.counts, similar_hitters(m.f_all, m.self_pos, m.f_tr, k), m.eta, a, league["mu"],
                              league["cov"])[m.is_train]
        fits["similar"] = run("similar", nbr=nbr, p0=np.concatenate([league["x"], [0.0]]))
        restarts = [run(f"similar/restart_beta_{b0}", nbr=nbr, p0=np.concatenate([league["x"], [logit(b0)]]))[1]
                    for b0 in config.SHIFT_BETA_RESTARTS]

        base_1_5b = stored[name]["versions"]
        out[name] = {"classes": m.classes, "pitches": len(m.train), "batters": len(m.tr_batters), "k": k,
                     "method": method, "cell_table_k": m.base.k,
                     "fits": {t: rec for t, (_, rec) in fits.items()},
                     "beta_restarts": [{key: r[key] for key in ("beta", "logml", "max_abs_gradient", "converged")}
                                       | {"start_beta": b0} for r, b0 in zip(restarts, config.SHIFT_BETA_RESTARTS)],
                     "vs_1_5b": {t: compare_with_1_5b(fits[t][0], base_1_5b[f"{config.SHIFT_FORM_CHOSEN}/{t}"]["fit"])
                                 for t in config.SHIFT_TARGETS}}
        for target, (fit, _) in fits.items():
            for d_i in range(a.shape[2]):
                estimates.append(pd.DataFrame({
                    "model": name, "target": target, "batter": m.tr_batters, "n_pitches": m.counts.sum(axis=(1, 2)),
                    "param": d_i, "zone": config.ZONES[d_i // m.j], "class": m.classes[d_i % m.j],
                    "shift": fit["post"][:, d_i], "prior_mean": fit["prior_mean"][:, d_i]}))
        rates = pd.DataFrame(m.base.rates, columns=[f"p_{c}" for c in m.classes])
        cell_rates.append(rates.assign(model=name, zone=np.repeat(config.ZONES, len(COUNTS)),
                                       count=COUNTS * n_zones, pitches=m.base.counts.sum(axis=1).astype(int)))

    result = {"data": {"seasons": list(config.SIM_FIT_SEASONS), "pitches": len(p), "batters": int(p["batter"].nunique())},
              "settings": {"form": config.SHIFT_FORM_CHOSEN, "k": config.SHIFT_K_CHOSEN, "targets": config.SHIFT_TARGETS,
                           "beta_restarts": config.SHIFT_BETA_RESTARTS, "gtol": config.SHIFT_FIT_GTOL},
              "feature_standardization": feat_scale, "models": out, "runtime_seconds": time.perf_counter() - T0}
    if quick:
        log("quick run done; nothing written")
        return
    config.SHIFT_MODELS_FILE.write_text(json.dumps(jsonable(result), indent=1))
    pd.concat(estimates).to_csv(config.SHIFT_MODELS_ESTIMATES_FILE, index=False)
    pd.concat(cell_rates).to_csv(config.SHIFT_MODELS_CELL_RATES_FILE, index=False)
    log("written")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, resume="--resume" in sys.argv)
