"""PLAN 1.5b follow-up (Thomas, 2026-11-24): refit 1.5b's unconverged fits to convergence.

All of them are in the swing-result model, by zone or 4-dimensional, so all use the Laplace approximation (D096):
  - by-zone league fit
  - by-zone similar-hitters fits for k = 25 and k = 50
  - the k = 10 fit's restart from beta = 0.1
  - the 2023-vs-2024 stability fit
Each runs through fit_to_convergence: fit_prior, restarted from its own answer until the projected gradient is at most
SHIFT_FIT_GTOL. SciPy's own success flag is not trusted.

Then k is chosen again for the by-zone similar target. The candidates are k = 5, 10 and 100 as stored in
batter_shifts_v2.json, plus the refitted k = 25 and 50. If the best k changes, it gets the beta restarts and a 2025
score. The refitted league fit is also scored on 2025 again.

Same data and setup as scripts/phase1_batter_shifts.py, whose input builders it reuses: fit on 2023-24, score on 2025,
never read 2026 (D054). Every similar-hitters target uses neighbor shifts under the 1.5b league fit's stored mu and
cov, as the stored k fits did, so all five k are compared on the same targets. Before any fitting, the stored league
and k = 10 fits are evaluated again at their stored settings. The run stops unless their log marginal likelihoods come
back within SHIFT_REFIT_CHECK_TOL.

Reads results/phase1/batter_shifts_v2.json and never writes it. Writes results/phase1/batter_shifts_v2_refit.json.
Each finished fit is saved at once to batter_shifts_v2_refit_partial.json, and --resume starts each saved fit from its
saved parameters. While it runs, the process asks Windows not to sleep (SetThreadExecutionState). The request ends
when the process exits, and no power setting changes. A sleep reboot killed a 1.5b run (D095).
Usage: python scripts/phase1_batter_shifts_refit.py [--resume]
"""
import ctypes
import json
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.batter_shifts import (FullCov, SharedPlusGroupCov, design, fit_to_convergence, laplace,  # noqa: E402
                                  log_probs, neighbor_shifts, shifts, similar_hitters)
from buntrl.pitch_models import COUNTS, N_CELLS  # noqa: E402
from phase1_batter_shifts import (T0, batter_features, fit_record, integration_method, jsonable, load, log,  # noqa: E402
                                  model_inputs, score_2025, stability_inputs, theta_all)

NAME = "result"
K_REFIT = (25, 50)
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001   # Windows API flags for SetThreadExecutionState


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs. The request ends when the process exits."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def score(m, a, fit, prior_all) -> dict:
    """2025 score of one fit, overall and by history bin (phase1_batter_shifts.score_2025)."""
    lp_all = log_probs(m.eta, shifts(a, theta_all(fit, prior_all, m.is_train)))
    return score_2025(lp_all, m.bpos, m.te_cell, m.y_te, m.loss_base, m.te_b, m.hist)[0]


def k_row(fit: dict, source: str) -> dict:
    return {"logml": fit["logml"], "beta": fit["beta"], "max_abs_gradient": fit["max_abs_gradient"], "source": source}


def main(resume: bool) -> None:
    keep_awake()
    prev = json.loads(config.BATTER_SHIFTS_FILE.read_text())["models"][NAME]
    p = load(False)
    feats, _ = batter_features(p)
    m = model_inputs(NAME, p, feats, p[~p["test"]].groupby("batter").size())
    assert (len(m.train), len(m.test)) == (prev["train_pitches"], prev["test_pitches"]), "not 1.5b's pitches"
    assert abs(m.base.k - prev["base"]["prior_strength_k"]) < 1e-3, "not 1.5b's cell table"

    n_zones = len(config.ZONES)
    a = design(np.arange(N_CELLS) // len(COUNTS), n_zones, m.j)
    cm = SharedPlusGroupCov(n_zones, m.j)
    stored = {"league": prev["versions"]["by_zone/league"], "similar": prev["versions"]["by_zone/similar"]}
    mu0, cov0 = np.array(stored["league"]["fit"]["mu"]), np.array(stored["league"]["fit"]["cov"])

    @cache
    def nbr_all(k):
        """Every batter's similar-hitters shift under the stored league prior; [m.is_train] for fitting."""
        return neighbor_shifts(m.counts, similar_hitters(m.f_all, m.self_pos, m.f_tr, k), m.eta, a, mu0, cov0)

    # Reproduction check: the stored fits' log marginal likelihoods at their stored settings.
    f10, k_prev = stored["similar"]["fit"], stored["similar"]["k"]
    mu10 = np.array(f10["mu"])
    check = {"league": (laplace(m.counts, m.eta, a, np.tile(mu0, (len(m.counts), 1)), cov0)[0].sum(),
                        stored["league"]["fit"]["logml"]),
             f"similar_k{k_prev}": (laplace(m.counts, m.eta, a, mu10 + f10["beta"] * (nbr_all(k_prev)[m.is_train] - mu10),
                                            np.array(f10["cov"]))[0].sum(), f10["logml"])}
    for key, (now, then) in check.items():
        log(f"check {key}: logml {now:.4f} now vs {then:.4f} stored (difference {now - then:+.4f})")
        assert abs(now - then) < config.SHIFT_REFIT_CHECK_TOL, f"{key} does not reproduce 1.5b"

    partial_file = config.BATTER_SHIFTS_REFIT_PARTIAL_FILE
    ckpt = json.loads(partial_file.read_text()) if resume and partial_file.exists() else {}
    records = {}

    def run(key, p0, counts=m.counts, eta=m.eta, a=a, cov_model=cm, nbr=None):
        """One fit to convergence, saved to the partial file as soon as it ends."""
        if key in ckpt:
            p0 = np.array(ckpt[key]["x"])
            log(f"{key}: resuming from saved parameters")
        log(f"{key}: fitting")
        t0 = time.perf_counter()
        fit = fit_to_convergence(counts, eta, a, cov_model, integration_method(a), nbr=nbr, p0=p0, log=log)
        records[key] = {**fit_record(fit), "converged": fit["converged"], "rounds": fit["rounds"],
                        "seconds": time.perf_counter() - t0}
        log(f"{key}: converged {fit['converged']}, logml {fit['logml']:.4f}, beta {fit['beta']:.4f}, "
            f"slope {fit['max_abs_gradient']:.1e}, {records[key]['seconds']:.0f} s")
        ckpt[key] = {"record": jsonable(records[key]), "x": [float(v) for v in fit["x"]]}
        partial_file.write_text(json.dumps(ckpt, indent=1))
        return fit

    league = run("by_zone/league", np.concatenate([mu0, cm.params(cov0)]))

    def run_similar(k, beta0, key=None):
        """A by-zone similar-hitters fit for k, starting from the refitted league fit with beta = beta0."""
        return run(key or f"by_zone/similar/k={k}", np.concatenate([league["x"], [logit(beta0)]]),
                   nbr=nbr_all(k)[m.is_train])

    similar = {k: run_similar(k, config.SHIFT_REFIT_START_BETA) for k in K_REFIT}
    b0 = config.SHIFT_BETA_RESTARTS[0]
    run_similar(k_prev, b0, f"by_zone/similar/k={k_prev}/restart_beta_{b0}")

    # Stability: one overall shift per training season, from its stored settings.
    st_counts, st_a, st_eta = stability_inputs(m.train, m.y_tr, m.eta, len(m.classes), m.tr_pos)
    st_cm = FullCov(st_a.shape[2])
    st_prev = prev["stability"]
    st_cov0 = np.array(st_prev["correlation_matrix"]) * np.outer(st_prev["sd"], st_prev["sd"])
    st = run("stability", np.concatenate([st_prev["mu"], st_cm.params(st_cov0)]), counts=st_counts, eta=st_eta, a=st_a,
             cov_model=st_cm)
    st_sd = np.sqrt(np.diag(st["cov"]))
    st_corr = st["cov"] / np.outer(st_sd, st_sd)

    # k chosen again: stored k = 5, 10 and 100, refitted 25 and 50.
    by_k = {r["k"]: k_row(r, "batter_shifts_v2.json") for r in stored["similar"]["k_search"] if r["k"] not in K_REFIT}
    by_k.update({k: k_row(fit, "refit") for k, fit in similar.items()})
    k_best = max(by_k, key=lambda k: by_k[k]["logml"])
    ranked = ", ".join(f"{k}: {v['logml']:.4f}" for k, v in sorted(by_k.items()))
    log(f"k by logml: {ranked}; best k = {k_best}")

    out = {"reproduction_check": {k: {"now": v[0], "stored": v[1]} for k, v in check.items()},
           "fits": records,
           "k_choice": {"by_k": dict(sorted(by_k.items())), "best_k": k_best, "previous_k": k_prev,
                        "changed": k_best != k_prev},
           "test_2025": {"by_zone/league": score(m, a, league, np.tile(league["mu"], (len(m.all_batters), 1))),
                         "previous_by_zone/league": stored["league"]["test"],
                         "previous_by_zone/similar": stored["similar"]["test"]},
           "stability": {"seasons": list(config.SHIFT_TRAIN_SEASONS), "mu": st["mu"], "sd": st_sd,
                         "correlation_matrix": st_corr,
                         "season_to_season_correlation": {f"shift_{c}": st_corr[j, m.j + j]
                                                          for j, c in enumerate(m.classes[:m.j])},
                         "previous": st_prev["season_to_season_correlation"]}}
    if k_best != k_prev:
        if k_best not in similar:        # a stored k that wasn't refitted here: fit it so its posterior is at hand
            similar[k_best] = run_similar(k_best, config.SHIFT_REFIT_START_BETA)
        for b in config.SHIFT_BETA_RESTARTS:
            run_similar(k_best, b, f"by_zone/similar/k={k_best}/restart_beta_{b}")
        best = similar[k_best]
        out["test_2025"]["by_zone/similar"] = score(m, a, best, best["mu"] + best["beta"] * (nbr_all(k_best) - best["mu"]))
    out["runtime_seconds"] = time.perf_counter() - T0
    config.BATTER_SHIFTS_REFIT_FILE.write_text(json.dumps(jsonable(out), indent=1))
    log(f"written {config.BATTER_SHIFTS_REFIT_FILE.name}")


if __name__ == "__main__":
    main(resume="--resume" in sys.argv)
