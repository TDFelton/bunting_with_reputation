"""PLAN 1.5, substep 1.5b: measure per-batter shifts to the swing-away cell rates (D082 part 2, D091).

Fit on 2023-24 and test on 2025; 2026 is never read (D054). For the swing model and the swing-result model:
  - the base: zone x count cell rates by D084's rule, refitted on 2023-24
  - per-batter shifts (buntrl.batter_shifts), overall and by zone, each with A1b's similar-hitters target (k chosen
    by marginal likelihood on 2023-24) and with the league target; every prior setting by maximum marginal likelihood
  - the 2025 log loss of each against the base, with batter-paired SEs, overall and by the batter's 2023-24 history
  - how far batters differ (spreads with CIs), how stable a batter's shift is from 2023 to 2024, and calibration
Data: D081's pitches with no-speed pitches dropped, as in 1.5a (D091 assumption 1).

Writes results/phase1/batter_shifts.json, batter_shifts_calibration.csv and batter_shifts_estimates.csv.
Usage: python scripts/phase1_batter_shifts.py [--quick] [--resume]
  --resume reuses models already saved by an earlier run that was cut off.
  --quick runs on PITCH_MODELS_QUICK_SHARE of batters and writes nothing, to check the run end to end.
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.batter_shifts import (FullCov, SharedPlusGroupCov, base_logits, design, fit_prior, log_probs,  # noqa: E402
                                  neighbor_shifts, numerical_hessian, shifts, similar_hitters, wald_interval)
from buntrl.pitch_models import COUNTS, N_CELLS, CellRates, cell_index, paired_se, swing_away_pitches  # noqa: E402

MODELS = {"swing": ("swing", "take"), "result": tuple(config.SWING_RESULT_CLASSES)}   # reference class last
ORDER = ["play_date", "game_order", "at_bat_number", "pitch_number"]
T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.0f} s] {msg}", flush=True)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return round(float(x), 6)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def load(quick: bool) -> pd.DataFrame:
    seasons = tuple(config.SHIFT_TRAIN_SEASONS) + (config.SHIFT_TEST_SEASON,)
    assert set(seasons) == set(config.SIM_FIT_SEASONS), "1.5b uses the validation fit's seasons only (D054)"
    p = swing_away_pitches(seasons)
    s = json.loads(config.SWING_AWAY_DATA_SUMMARY_FILE.read_text())["fit_set"]
    assert len(p) == s["pitches"] and int(p["speed"].isna().sum()) == s["missing_speed_pitches"], "not 1.5a's pitches"
    assert p["action"].value_counts().to_dict() == s["actions"]
    log(f"swing-away pitches: {len(p):,}, as in 1.5a; dropping {int(p['speed'].isna().sum()):,} with no speed")
    p = p[p["speed"].notna()].reset_index(drop=True)
    assert p["xwoba"].notna().all() and p["play_date"].notna().all()
    if quick:
        keep = np.random.default_rng(config.CV_SEED).permutation(p["batter"].unique())
        p = p[p["batter"].isin(keep[: int(len(keep) * config.PITCH_MODELS_QUICK_SHARE)])].reset_index(drop=True)
    p["cell"] = cell_index(p["zone"], p["count"])
    p["test"] = (p["season"] == config.SHIFT_TEST_SEASON).to_numpy()
    return p


def batter_features(p: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Each batter's (speed, xwOBA) for the similar-hitters target, as known before his 2025 pitches: his as-of
    values at his last 2023-24 pitch or, for a batter new in 2025, at his first 2025 pitch (D054). Standardized by
    the training batters' mean and SD, each batter counted once."""
    s = p.sort_values(ORDER)
    last_train = s[~s["test"]].groupby("batter")[["speed", "xwoba"]].last()
    first_test = s[s["test"]].groupby("batter")[["speed", "xwoba"]].first()
    feats = pd.concat([last_train, first_test[~first_test.index.isin(last_train.index)]]).sort_index()
    mean, sd = last_train.mean(), last_train.std(ddof=0)
    return (feats - mean) / sd, {"mean": mean.to_dict(), "sd": sd.to_dict()}


def history_bins(n: pd.Series) -> pd.Series:
    edges = list(config.HISTORY_BIN_EDGES)
    labels = ["none"] + [f"{lo + 1}-{hi}" for lo, hi in zip(edges[:-1], edges[1:])] + [f">{edges[-1]}"]
    return pd.cut(n, [-0.5] + [e + 0.5 for e in edges] + [np.inf], labels=labels)


def fit_record(fit: dict) -> dict:
    """A fit's settings and optimizer record for the JSON. x (the raw parameters) lets a later run restart from it."""
    return {k: fit[k] for k in ("method", "mu", "cov", "beta", "logml", "success", "n_iter", "message", "max_abs_gradient",
                                "params_on_sd_floor", "x")}


def integration_method(a: np.ndarray) -> str:
    """Exact quadrature up to AGHQ_MAX_DIM shift dimensions, the Laplace approximation above."""
    return "aghq" if a.shape[2] <= config.AGHQ_MAX_DIM else "laplace"


def theta_all(fit: dict, prior_all: np.ndarray, is_train: np.ndarray) -> np.ndarray:
    """Every batter's shift: the posterior mean if he has 2023-24 pitches, else his prior mean (D091 assumption 5)."""
    th = prior_all.copy()
    th[is_train] = fit["post"]
    return th


def model_inputs(name: str, p: pd.DataFrame, feats: pd.DataFrame, train_pitches: pd.Series) -> SimpleNamespace:
    """One model's inputs: 2023-24 class counts per batter and cell on the refitted cell table, and the 2025 pitches
    to score, with each batter's position, history bin and the cell table's own loss."""
    classes = MODELS[name]
    d = p if name == "swing" else p[p["action"] == "swing"]
    y = (d["action"] if name == "swing" else d["result"]).map({c: i for i, c in enumerate(classes)})
    assert y.notna().all()
    y = y.to_numpy().astype(int)
    tr, te = ~d["test"].to_numpy(), d["test"].to_numpy()
    train, test, y_tr, y_te = d[tr], d[te], y[tr], y[te]
    base = CellRates(len(classes)).fit(train, y_tr)
    tr_batters = np.sort(train["batter"].unique())
    tr_pos = pd.Series(np.arange(len(tr_batters)), index=tr_batters)
    counts = np.zeros((len(tr_batters), N_CELLS, len(classes)))
    np.add.at(counts, (train["batter"].map(tr_pos).to_numpy(), train["cell"].to_numpy(), y_tr), 1)
    all_batters = np.union1d(tr_batters, test["batter"].unique())
    self_pos = tr_pos.reindex(all_batters).fillna(-1).astype(int).to_numpy()
    te_cell = test["cell"].to_numpy()
    return SimpleNamespace(
        classes=classes, j=len(classes) - 1, train=train, test=test, y_tr=y_tr, y_te=y_te, base=base,
        eta=base_logits(base.rates), tr_batters=tr_batters, tr_pos=tr_pos, counts=counts, all_batters=all_batters,
        self_pos=self_pos, is_train=self_pos >= 0, f_all=feats.loc[all_batters].to_numpy(),
        f_tr=feats.loc[tr_batters].to_numpy(), bpos=np.searchsorted(all_batters, test["batter"].to_numpy()),
        te_cell=te_cell, te_b=test["batter"].to_numpy(), hist=history_bins(test["batter"].map(train_pitches).fillna(0)),
        loss_base=-np.log(base.rates)[te_cell, y_te])


def stability_inputs(train: pd.DataFrame, y_tr: np.ndarray, eta: np.ndarray, n_classes: int, tr_pos: pd.Series):
    """Counts, design and base log-odds for one overall shift per training season (cells repeated per season)."""
    seasons = list(config.SHIFT_TRAIN_SEASONS)
    s_idx = train["season"].map({s: i for i, s in enumerate(seasons)}).to_numpy()
    counts = np.zeros((len(tr_pos), len(seasons) * N_CELLS, n_classes))
    np.add.at(counts, (train["batter"].map(tr_pos).to_numpy(), s_idx * N_CELLS + train["cell"].to_numpy(), y_tr), 1)
    a = design(np.repeat(np.arange(len(seasons)), N_CELLS), len(seasons), n_classes - 1)
    return counts, a, np.vstack([eta] * len(seasons))


def score_2025(lp_all, bpos, cell, y, loss_base, batters, hist) -> tuple[dict, np.ndarray]:
    """2025 log loss of one version against the base, overall and by the batter's 2023-24 history."""
    loss = -lp_all[bpos, cell, y]
    out = {"mean_log_loss": loss.mean(), "gain_vs_base": loss_base.mean() - loss.mean(),
           "se_of_gain": paired_se(loss - loss_base, batters), "by_history": {}}
    for label in hist.cat.categories:
        m = (hist == label).to_numpy()
        if m.any():
            out["by_history"][label] = {"pitches": int(m.sum()), "batters": int(len(np.unique(batters[m]))),
                                        "gain_vs_base": loss_base[m].mean() - loss[m].mean(),
                                        "se_of_gain": paired_se(loss[m] - loss_base[m], batters[m])}
    return out, loss


def overall_spread(fit, eta, weights, classes) -> dict:
    """Class shares, averaged over the training pitch mix, for batters at the 10th / 50th / 90th percentile of each
    shifted class's shift, with the other shifts at their conditional mean given it."""
    mu, cov = fit["mu"], fit["cov"]
    z = norm.ppf(config.SPREAD_QUANTILE)
    w = weights / weights.sum()
    out = {"base_shares": dict(zip(classes, (w[:, None] * np.exp(log_probs(eta, np.zeros((len(eta), len(mu)))))).sum(0)))}
    for j in range(len(mu)):
        sd = np.sqrt(cov[j, j])
        row = {}
        for label, q in (("p10", -z), ("p50", 0.0), ("p90", z)):
            theta = mu + cov[:, j] / cov[j, j] * (q * sd)
            shares = (w[:, None] * np.exp(log_probs(eta, np.tile(theta, (len(eta), 1))))).sum(0)
            row[label] = dict(zip(classes, shares))
        out[f"by_{classes[j]}_shift"] = row
    return out


def overall_cis(fit, classes) -> dict:
    """Wald intervals (delta method) for the league fit's means, SDs and correlation, from the curvature of the
    marginal likelihood."""
    hess = numerical_hessian(fit["objective"], fit["x"])
    out = {}
    j_n = len(fit["mu"])
    for j in range(j_n):
        est, lo, hi, se = wald_interval(lambda p, j=j: p[j], fit["x"], hess)
        out[f"mu_{classes[j]}"] = {"estimate": est, "lower": lo, "upper": hi}
        est, lo, hi, se = wald_interval(lambda p, j=j: 0.5 * np.log(fit["unpack"](p)[1][j, j]), fit["x"], hess)
        out[f"sd_{classes[j]}"] = {"estimate": np.exp(est), "lower": np.exp(lo), "upper": np.exp(hi)}
    if j_n == 2:
        def z_corr(p):
            c = fit["unpack"](p)[1]
            return np.arctanh(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]))
        est, lo, hi, se = wald_interval(z_corr, fit["x"], hess)
        out["correlation"] = {"estimate": np.tanh(est), "lower": np.tanh(lo), "upper": np.tanh(hi)}
    return out


def by_zone_summary(fit, cov_model, classes) -> dict:
    """Per zone and class: the mean shift, the SD of the total zone shift, and the share of its variance that is the
    batter's overall shift (the rest is the zone's own deviation)."""
    j_n = len(classes) - 1
    overall = cov_model.overall_part(fit["x"][len(fit["mu"]):len(fit["mu"]) + cov_model.n_params])
    out = {}
    for g, zone in enumerate(config.ZONES):
        for j in range(j_n):
            d = g * j_n + j
            out[f"{zone}/{classes[j]}"] = {"mu": fit["mu"][d], "sd_total": np.sqrt(fit["cov"][d, d]),
                                           "share_from_overall": overall[j, j] / fit["cov"][d, d]}
    return out


def stability(train, y_tr, eta, classes, tr_pos) -> dict:
    """Each batter gets one overall shift per training season, with any correlation between seasons, fitted by
    maximum marginal likelihood (league target). The correlation is how well a batter's shift carries over."""
    seasons = list(config.SHIFT_TRAIN_SEASONS)
    j_n = len(classes) - 1
    counts, a, eta_seasons = stability_inputs(train, y_tr, eta, len(classes), tr_pos)
    method = integration_method(a)
    fit = fit_prior(counts, eta_seasons, a, FullCov(a.shape[2]), method)
    sd = np.sqrt(np.diag(fit["cov"]))
    corr = fit["cov"] / np.outer(sd, sd)
    return {"method": method, "success": fit["success"], "max_abs_gradient": fit["max_abs_gradient"],
            "params_on_sd_floor": fit["params_on_sd_floor"], "seasons": seasons, "mu": fit["mu"], "sd": sd,
            "correlation_matrix": corr,
            "season_to_season_correlation": {f"shift_{c}": corr[j, j_n + j] for j, c in enumerate(classes[:j_n])}}


def run_model(name: str, p: pd.DataFrame, feats: pd.DataFrame, train_pitches: pd.Series):
    """Every 1.5b result for one model: base, both forms and targets, spreads, CIs, stability and calibration."""
    m = model_inputs(name, p, feats, train_pitches)
    classes, k_n, j_n = m.classes, len(m.classes), m.j
    train, test, y_tr, y_te, base, eta = m.train, m.test, m.y_tr, m.y_te, m.base, m.eta
    tr_batters, tr_pos, counts, all_batters, self_pos, is_train = (m.tr_batters, m.tr_pos, m.counts, m.all_batters,
                                                                    m.self_pos, m.is_train)
    f_all, f_tr, bpos, te_cell, te_b, hist, loss_base = m.f_all, m.f_tr, m.bpos, m.te_cell, m.te_b, m.hist, m.loss_base
    log(f"{name}: train {len(train):,} ({train['batter'].nunique()} batters), test {len(test):,} ({test['batter'].nunique()} batters)")
    lp_base = np.log(base.rates)[None].repeat(len(all_batters), axis=0)
    out = {"classes": classes, "train_pitches": len(train), "test_pitches": len(test),
           "train_batters": len(tr_batters), "test_batters": int(test["batter"].nunique()),
           "test_batters_new": int((~is_train[np.unique(bpos)]).sum()),
           "base": {"prior_strength_k": base.k, "test_mean_log_loss": loss_base.mean(),
                    "by_history_pitches": hist.value_counts().reindex(hist.cat.categories).to_dict()},
           "versions": {}}
    lp_versions, estimates = {"base": lp_base}, []

    for form in config.SHIFT_FORMS:
        groups = np.zeros(N_CELLS, int) if form == "overall" else np.arange(N_CELLS) // len(COUNTS)
        n_groups = 1 if form == "overall" else len(config.ZONES)
        a = design(groups, n_groups, j_n)
        cov_model = FullCov(j_n) if form == "overall" else SharedPlusGroupCov(n_groups, j_n)
        method = integration_method(a)
        t0 = time.perf_counter()
        league = fit_prior(counts, eta, a, cov_model, method)
        log(f"{name} {form} league ({method}): logml {league['logml']:.2f}, success {league['success']}, "
            f"max gradient {league['max_abs_gradient']:.1e}, {time.perf_counter() - t0:.0f} s")
        fits = {"league": (league, theta_all(league, np.tile(league["mu"], (len(all_batters), 1)), is_train))}

        search, best = [], None
        grid = [k for k in config.KNN_K_GRID if k < len(tr_batters)]   # all of them except in a tiny --quick run
        for k in grid:
            t0 = time.perf_counter()
            nbr_all = neighbor_shifts(counts, similar_hitters(f_all, self_pos, f_tr, k), eta, a, league["mu"], league["cov"])
            fit = fit_prior(counts, eta, a, cov_model, method, nbr=nbr_all[is_train], p0=np.concatenate([league["x"], [0.0]]))
            search.append({"k": k, "logml": fit["logml"], "beta": fit["beta"], "success": fit["success"],
                           "n_iter": fit["n_iter"], "message": fit["message"], "max_abs_gradient": fit["max_abs_gradient"],
                           "params_on_sd_floor": fit["params_on_sd_floor"]})
            log(f"{name} {form} similar k={k}: logml {fit['logml']:.2f}, beta {fit['beta']:.3f}, "
                f"success {fit['success']}, max gradient {fit['max_abs_gradient']:.1e}, {time.perf_counter() - t0:.0f} s")
            if best is None or fit["logml"] > best[0]["logml"]:
                best = (fit, k, nbr_all)
        fit, k_best, nbr_all = best
        fits["similar"] = (fit, theta_all(fit, fit["mu"] + fit["beta"] * (nbr_all - fit["mu"]), is_train))
        # Check the chosen fit doesn't depend on where beta starts.
        restarts = []
        for b0 in config.SHIFT_BETA_RESTARTS:
            again = fit_prior(counts, eta, a, cov_model, method, nbr=nbr_all[is_train],
                              p0=np.concatenate([league["x"], [np.log(b0 / (1 - b0))]]))
            restarts.append({"start_beta": b0, "beta": again["beta"], "logml": again["logml"],
                             "success": again["success"], "max_abs_gradient": again["max_abs_gradient"]})
            log(f"{name} {form} similar k={k_best} restart from beta {b0}: beta {again['beta']:.3f}, logml {again['logml']:.2f}")

        for target in config.SHIFT_TARGETS:
            fit, th = fits[target]
            lp_all = log_probs(eta, shifts(a, th))
            key = f"{form}/{target}"
            scores, _ = score_2025(lp_all, bpos, te_cell, y_te, loss_base, te_b, hist)
            rec = {"fit": fit_record(fit), "test": scores}
            if target == "similar":
                rec.update({"k": k_best, "k_search": search, "beta_restarts": restarts})
            out["versions"][key] = rec
            lp_versions[key] = lp_all
            for d_i in range(a.shape[2]):
                estimates.append(pd.DataFrame({"model": name, "form": form, "target": target, "batter": tr_batters,
                                               "n_train": counts.sum(axis=(1, 2)), "param": d_i,
                                               "shift": fit["post"][:, d_i], "prior_mean": fit["prior_mean"][:, d_i]}))
            log(f"{name} {key}: 2025 gain {scores['gain_vs_base']:.6f} +- {scores['se_of_gain']:.6f}")

        if form == "overall":
            out["spread_overall_league"] = overall_spread(league, eta, counts.sum(axis=(0, 2)), classes)
            out["cis_overall_league"] = overall_cis(league, classes)
            if method == "aghq":
                lap = fit_prior(counts, eta, a, cov_model, "laplace")
                lp_lap = log_probs(eta, shifts(a, theta_all(lap, np.tile(lap["mu"], (len(all_batters), 1)), is_train)))
                s_lap, _ = score_2025(lp_lap, bpos, te_cell, y_te, loss_base, te_b, hist)
                out["laplace_check_overall_league"] = {
                    "laplace": {"mu": lap["mu"], "cov": lap["cov"], "logml": lap["logml"], "test_mean_log_loss": s_lap["mean_log_loss"]},
                    "aghq": {"mu": league["mu"], "cov": league["cov"], "logml": league["logml"],
                             "test_mean_log_loss": out["versions"]["overall/league"]["test"]["mean_log_loss"]},
                    "largest_abs_shift_difference": np.abs(lap["post"] - league["post"]).max()}
            overall_first_shift = fits["league"][1][:, 0]     # for the calibration groups below
        else:
            out["by_zone_league"] = by_zone_summary(league, cov_model, classes)

    log(f"{name}: stability (2023 vs 2024)")
    out["stability"] = stability(train, y_tr, eta, classes, tr_pos)

    # Calibration: 2025 batters with history, by decile (over pitches) of their overall league shift on the first
    # shifted class (swing, or whiff); batters new in 2025 as their own group. Many pitches share a batter's shift,
    # so tied decile edges are merged.
    with_hist = is_train[bpos]
    grp = pd.Series("new", index=range(len(test)), dtype=object)
    grp[with_hist] = pd.qcut(overall_first_shift[bpos][with_hist], config.CALIBRATION_BINS, labels=False,
                             duplicates="drop").astype(str)
    obs = np.eye(k_n)[y_te]
    rows, summary = [], {}
    for key, lp_all in lp_versions.items():
        pred = np.exp(lp_all[bpos, te_cell, :])
        o = pd.DataFrame(obs, columns=classes).groupby(grp.to_numpy()).mean()
        q = pd.DataFrame(pred, columns=classes).groupby(grp.to_numpy()).mean()
        n = grp.value_counts()
        summary[key] = {"largest_gap_deciles": (o - q).abs().drop(index="new", errors="ignore").to_numpy().max(),
                        "largest_gap_new": (o - q).abs().loc["new"].max() if "new" in o.index else None}
        for g in o.index:
            for c in classes:
                rows.append({"model": name, "version": key, "group": g, "pitches": int(n[g]), "class": c,
                             "observed": o.loc[g, c], "predicted": q.loc[g, c]})
    out["calibration_summary"] = summary
    return out, pd.DataFrame(rows), pd.concat(estimates)


def main(quick: bool) -> None:
    p = load(quick)
    feats, feat_scale = batter_features(p)
    train_pitches = p[~p["test"]].groupby("batter").size()
    results, cals, ests = {}, [], []
    # Each finished model is saved at once, so a run killed partway (the PC slept and rebooted, D095) keeps it;
    # --resume reloads finished models instead of refitting them.
    ckpt = {m: config.PHASE1_RESULTS_DIR / f"{config.BATTER_SHIFTS_FILE.stem}_partial_{m}" for m in MODELS}
    for name in MODELS:
        files = [ckpt[name].with_suffix(s) for s in (".json", ".cal.csv", ".est.csv")]
        if not quick and "--resume" in sys.argv and all(f.exists() for f in files):
            results[name] = json.loads(files[0].read_text())
            cal, est = pd.read_csv(files[1]), pd.read_csv(files[2])
            log(f"{name}: resumed from {files[0].name}")
        else:
            results[name], cal, est = run_model(name, p, feats, train_pitches)
            if not quick:
                config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                files[0].write_text(json.dumps(jsonable(results[name]), indent=1))
                cal.to_csv(files[1], index=False)
                est.to_csv(files[2], index=False)
                log(f"{name}: saved {files[0].name}")
        cals.append(cal)
        ests.append(est)
    out = {"data": {"pitches": len(p), "train_pitches": int((~p["test"]).sum()), "test_pitches": int(p["test"].sum()),
                    "train_batters": int(p.loc[~p["test"], "batter"].nunique()),
                    "test_batters": int(p.loc[p["test"], "batter"].nunique())},
           "settings": {"train_seasons": config.SHIFT_TRAIN_SEASONS, "test_season": config.SHIFT_TEST_SEASON,
                        "forms": config.SHIFT_FORMS, "targets": config.SHIFT_TARGETS, "knn_k_grid": config.KNN_K_GRID,
                        "aghq_nodes": config.AGHQ_NODES, "aghq_max_dim": config.AGHQ_MAX_DIM,
                        "spread_quantile": config.SPREAD_QUANTILE, "ci_level": config.CI_LEVEL,
                        "history_bin_edges": config.HISTORY_BIN_EDGES},
           "feature_standardization": feat_scale,
           "models": results,
           "runtime_seconds": time.perf_counter() - T0}
    out = jsonable(out)
    if quick:
        log("quick run done; nothing written")
        for name, r in out["models"].items():
            print(name, {k: (v["test"]["gain_vs_base"], v["test"]["se_of_gain"]) for k, v in r["versions"].items()})
        return
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.BATTER_SHIFTS_FILE.write_text(json.dumps(out, indent=1))
    pd.concat(cals).to_csv(config.BATTER_SHIFTS_CALIBRATION_FILE, index=False)
    pd.concat(ests).to_csv(config.BATTER_SHIFTS_ESTIMATES_FILE, index=False)
    log("written")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
