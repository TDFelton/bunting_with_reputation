"""PLAN 1.2: evidence for Thomas's three open choices on batter features.

These are choices between methods, so they rest on 2023-2025 only (docs/doc.md D054). 2026 is never read.
2022's leaderboards serve only as 2023's prior season (D061).

  1. How the prior-season estimate and current-season PAs combine, by how well each rule predicts the next PA.
  2. What a flagged rookie's xwOBA and first-game speed take, and what a rookie with no leaderboard speed gets.
  3. Whether postseason PAs count toward as-of totals and career PAs.

It also checks how well the sigma^2/n noise form fits sprint speed (PLAN A1b).
Standard errors treat each batter as one cluster, since his PAs aren't independent.

Writes results/phase1/feature_options_check.json.
Usage: python scripts/phase1_feature_options.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.features import as_of_totals, fit_normal_prior, normal_loglik, normal_posterior, pa_xwoba_value, season_chain  # noqa: E402

BUILD = list(config.RE_BUILD_SEASONS)
FIRST = min(config.BOARD_SEASONS)
BANDS = config.ROOKIE_CHECK_PA_BANDS
OLD_K = config.LEAK_CHECK_PRIOR_PAS


def load_pas(seasons) -> pd.DataFrame:
    """Every PA of these seasons, regular and postseason, with its xwOBA value and denominator."""
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group"] + PA_KEY + ["game_date", "batter"])
    pa = pa[pa["season"].isin(seasons)]
    last = []
    for season in seasons:
        df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season),
                             columns=PA_KEY + ["pitch_number", "woba_value", "woba_denom", "estimated_woba_using_speedangle"])
        df = df.sort_values(PA_KEY + ["pitch_number"]).groupby(PA_KEY, sort=False).tail(1).reset_index(drop=True)
        last.append(pd.concat([df[PA_KEY], pa_xwoba_value(df)], axis=1))
    p = pa.merge(pd.concat(last, ignore_index=True), on=PA_KEY, how="left", validate="1:1")
    p["one"] = 1.0
    return p.sort_values(["game_date", "game_pk", "at_bat_number"], ignore_index=True)


def board(pattern: str, season: int) -> pd.DataFrame:
    df = pd.read_parquet(config.DATA_DIR / pattern.format(season=season))
    return df.assign(player_id=df["player_id"].astype("int64"))


def season_totals(pas: pd.DataFrame, board_22: pd.DataFrame) -> pd.DataFrame:
    """One row per batter-season: summed value and denominator. 2022 comes from the leaderboard, with PAs as n."""
    t = pas.groupby(["batter", "season"], as_index=False).agg(total=("xw_value", "sum"), n=("xw_denom", "sum"))
    b = board_22.dropna(subset=["est_woba"])
    early = pd.DataFrame({"batter": b["player_id"], "season": FIRST, "total": b["est_woba"] * b["pa"], "n": b["pa"].astype(float)})
    return pd.concat([early, t], ignore_index=True)


def cluster_diff(diff: pd.Series, batters: pd.Series) -> dict:
    """Mean of a per-PA difference and its standard error, with each batter as a cluster."""
    mean = float(diff.mean())
    total = (diff - mean).groupby(batters).sum()
    return {"mean": round(mean, 6), "se": round(float(np.sqrt((total ** 2).sum())) / len(diff), 6), "pas": int(len(diff)), "batters": int(batters.nunique())}


def add_as_of(pas: pd.DataFrame) -> pd.DataFrame:
    """As-of xwOBA totals restart each season. Career PAs count every real PA, across seasons."""
    out = pas.copy()
    frames = [as_of_totals(g, "xw_value", "xw_denom") for _, g in out.groupby("season")]
    out[["asof_total", "asof_n"]] = pd.concat(frames).sort_index()
    out["career_before"] = as_of_totals(out, "one", "xw_denom")["one"]
    return out


def predict(pas: pd.DataFrame, chain: pd.DataFrame, sigma2: float) -> pd.Series:
    """The posterior mean as of each PA, from its season's prior and the batter's earlier PAs that season."""
    j = pas[["batter", "season", "asof_total", "asof_n"]].merge(chain[["batter", "season", "m0", "v0"]], on=["batter", "season"], how="left")
    mean, _ = normal_posterior(j["m0"].to_numpy(), j["v0"].to_numpy(), j["asof_total"].to_numpy(), j["asof_n"].to_numpy(), sigma2)
    return pd.Series(mean, index=pas.index)


def score(pas: pd.DataFrame, pred: pd.Series) -> dict:
    """How well a prediction lines up with each PA's own value: squared error, correlation, calibration slope."""
    y, x = pas["xw_value"], pred
    return {"pas": int(len(y)), "mse": round(float(((y - x) ** 2).mean()), 6), "corr": round(float(x.corr(y)), 5),
            "calibration_slope": round(float(np.cov(x, y)[0, 1] / np.var(x, ddof=1)), 3), "mean_error": round(float((y - x).mean()), 5)}


def fit_chain_joint(totals: pd.DataFrame, start: dict, rookie_prior: bool = False) -> dict:
    """Maximum likelihood for the whole random-walk model at once, with an optional separate prior for new batters."""
    def unpack(x):
        out = {"mu": x[0], "tau2": np.exp(x[1]), "sigma2": np.exp(x[2]), "delta2": np.exp(x[3])}
        if rookie_prior:
            out.update(new_mu=x[4], new_tau2=np.exp(x[5]), first_season=FIRST)
        return out

    def loss(x):
        return -season_chain(totals, **unpack(x))[1]

    x0 = [start["mu"], np.log(start["tau2"]), np.log(start["sigma2"]), np.log(start["delta2"])]
    if rookie_prior:
        x0 += [start["mu"] - 0.02, np.log(start["tau2"])]
    fit = minimize(loss, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 6000, "maxfev": 6000})
    return {**{k: (float(v) if k != "first_season" else v) for k, v in unpack(fit.x).items()}, "loglik": float(-fit.fun), "converged": bool(fit.success)}


def rules(totals: pd.DataFrame) -> dict:
    """Fit every way of combining the prior season with the current one. Returns the chain and settings of each."""
    seen = totals[totals["n"] > 0]
    a1b = fit_normal_prior(seen["total"] / seen["n"], seen["n"])
    base = {k: a1b[k] for k in ("mu", "tau2", "sigma2")}
    out = {}

    alone = totals.assign(m0=base["mu"], v0=base["tau2"])
    out["current_season_only"] = {"chain": alone, "settings": dict(base), "loglik": a1b["loglik"]}

    pooled, ll = season_chain(totals, **base, delta2=0.0, memory="one")
    out["prior_pas_count_in_full"] = {"chain": pooled, "settings": dict(base), "loglik": ll}

    returning = totals["season"].to_numpy() > totals.groupby("batter")["season"].transform("min").to_numpy()
    fixed, _ = season_chain(totals, **base, delta2=0.0, memory="one")
    fixed = fixed.merge(totals.assign(returning=returning)[["batter", "season", "returning"]], on=["batter", "season"])
    fixed["v0"] = fixed["v0"].where(~fixed["returning"], base["sigma2"] / OLD_K)
    out["prior_counts_as_200_pas"] = {"chain": fixed, "settings": {**base, "prior_season_pas": OLD_K}, "loglik": None}

    one = minimize_scalar(lambda d: -season_chain(totals, **base, delta2=np.exp(d), memory="one")[1], bounds=(np.log(1e-6), np.log(1e-2)), method="bounded")
    delta2_one = float(np.exp(one.x))
    drift_one, ll = season_chain(totals, **base, delta2=delta2_one, memory="one")
    out["last_season_with_drift"] = {"chain": drift_one, "settings": {**base, "delta2": delta2_one}, "loglik": ll}

    joint = fit_chain_joint(totals, {**base, "delta2": delta2_one})
    settings = {k: joint[k] for k in ("mu", "tau2", "sigma2", "delta2")}
    chain, ll = season_chain(totals, **settings, memory="chain")
    out["all_seasons_with_drift"] = {"chain": chain, "settings": {**settings, "converged": joint["converged"]}, "loglik": ll}
    return out


def question_1(pas: pd.DataFrame, totals: pd.DataFrame, reg: pd.DataFrame) -> tuple[dict, dict]:
    fitted = rules(totals)
    baseline = "last_season_with_drift"
    preds = {name: predict(reg, f["chain"], f["settings"]["sigma2"]) for name, f in fitted.items()}
    early = reg["asof_n"] < 100
    out = {"fit_seasons": [FIRST] + BUILD, "settings": {}, "all_pas": {}, "pas_with_under_100_this_season": {}, "extra_squared_error_vs_last_season_with_drift": {}}
    for name, f in fitted.items():
        s = f["settings"]
        out["settings"][name] = {**{k: (round(v, 7) if isinstance(v, float) else v) for k, v in s.items()},
                                 "loglik": None if f["loglik"] is None else round(f["loglik"], 1),
                                 "tau": round(float(np.sqrt(s["tau2"])), 4),
                                 "prior_strength_pas": round(s["sigma2"] / s["tau2"], 1),
                                 **({"delta": round(float(np.sqrt(s["delta2"])), 4), "most_a_past_season_can_count_as_pas": round(s["sigma2"] / s["delta2"], 1)} if "delta2" in s else {})}
        out["all_pas"][name] = score(reg, preds[name])
        out["pas_with_under_100_this_season"][name] = score(reg[early], preds[name][early])
        if name != baseline:
            d = (reg["xw_value"] - preds[name]) ** 2 - (reg["xw_value"] - preds[baseline]) ** 2
            out["extra_squared_error_vs_last_season_with_drift"][name] = {"all_pas": cluster_diff(d, reg["batter"]), "under_100_this_season": cluster_diff(d[early], reg.loc[early, "batter"])}
    out["league_mean_squared_error_baseline"] = round(float(((reg["xw_value"] - reg.groupby("season")["xw_value"].transform("mean")) ** 2).mean()), 6)

    # An honest forward test: settings fitted through 2024, predicting 2025's PAs.
    train = totals[totals["season"] < max(BUILD)]
    forward = rules(train)
    test = reg[reg["season"] == max(BUILD)]
    out["forward_test_fit_through_2024_predict_2025"] = {}
    for name, f in forward.items():
        s = {k: f["settings"][k] for k in ("mu", "tau2", "sigma2") if k in f["settings"]}
        if name == "current_season_only":
            chain = totals.assign(m0=s["mu"], v0=s["tau2"])
        elif name == "prior_counts_as_200_pas":
            chain, _ = season_chain(totals, **s, delta2=0.0, memory="one")
            ret = chain["season"].to_numpy() > chain.groupby("batter")["season"].transform("min").to_numpy()
            chain["v0"] = chain["v0"].where(~ret, s["sigma2"] / OLD_K)
        else:
            memory = "chain" if name == "all_seasons_with_drift" else "one"
            chain, _ = season_chain(totals, **s, delta2=f["settings"].get("delta2", 0.0), memory=memory)
        out["forward_test_fit_through_2024_predict_2025"][name] = score(test, predict(test, chain, s["sigma2"]))
    return out, fitted


def question_2_xwoba(reg: pd.DataFrame, totals: pd.DataFrame, fitted: dict, first_seen: pd.Series, board_22_pa: pd.Series) -> dict:
    settings = {k: fitted["all_seasons_with_drift"]["settings"][k] for k in ("mu", "tau2", "sigma2", "delta2")}
    joint = fit_chain_joint(totals, settings, rookie_prior=True)
    full = {k: joint[k] for k in ("mu", "tau2", "sigma2", "delta2", "new_mu", "new_tau2")}
    league_chain, _ = season_chain(totals, **settings, memory="chain")
    rookie_chain, _ = season_chain(totals, **full, first_season=FIRST, memory="chain")
    league = predict(reg, league_chain, settings["sigma2"])
    own = predict(reg, rookie_chain, full["sigma2"])
    career = reg["career_before"]
    rookie = reg["batter"].map(first_seen) > FIRST
    names = [f"{a}-{b - 1}" if b < BANDS[-1] else f"{a}+" for a, b in zip(BANDS[:-1], BANDS[1:])]
    bands = pd.cut(career, BANDS, right=False, labels=names)
    out = {"fit": {k: (round(v, 7) if isinstance(v, float) else v) for k, v in joint.items()},
           "new_batter_prior_minus_league_mu": round(joint["new_mu"] - joint["mu"], 4),
           "new_batter_tau": round(float(np.sqrt(joint["new_tau2"])), 4), "league_tau": round(float(np.sqrt(joint["tau2"])), 4),
           "rookies_error_by_career_pas": {}}
    for band in names:
        m = rookie & (bands == band)
        out["rookies_error_by_career_pas"][band] = {
            "league_prior_mean_error": cluster_diff(reg.loc[m, "xw_value"] - league[m], reg.loc[m, "batter"]),
            "rookie_prior_mean_error": cluster_diff(reg.loc[m, "xw_value"] - own[m], reg.loc[m, "batter"]),
            "rookie_minus_league_prior_squared_error": cluster_diff((reg.loc[m, "xw_value"] - own[m]) ** 2 - (reg.loc[m, "xw_value"] - league[m]) ** 2, reg.loc[m, "batter"])}
    flagged = rookie & (career < config.ROOKIE_FLAG_CAREER_PAS)
    out["flagged"] = {"pas": int(flagged.sum()), "share_of_pas_pct": round(100 * float(flagged.mean()), 2), "batters": int(reg.loc[flagged, "batter"].nunique()),
                      "pas_on_his_first_date": int((rookie & (career == 0)).sum())}
    # What a flag would absorb in a fit: regress each PA's value on the feature plus the flag.
    regress = {}
    for name, x in (("league_prior", league), ("rookie_prior", own)):
        X = np.column_stack([np.ones(len(reg)), x, flagged.astype(float)])
        beta = np.linalg.lstsq(X, reg["xw_value"].to_numpy(), rcond=None)[0]
        resid = reg["xw_value"].to_numpy() - X @ beta
        bread = np.linalg.inv(X.T @ X)
        scores = pd.DataFrame(X * resid[:, None]).groupby(reg["batter"].to_numpy()).sum().to_numpy()
        se = np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread))
        regress[name] = {"slope_on_feature": round(float(beta[1]), 3), "flag_coefficient": round(float(beta[2]), 4), "flag_se": round(float(se[2]), 4)}
    out["value_regressed_on_feature_plus_flag"] = regress

    # Batters on the 2022 board with few PAs there: are they more like rookies or veterans? Their 2022 PAs are all we can see.
    short = reg["batter"].map(board_22_pa).notna() & ~rookie
    with_22 = reg["batter"].map(board_22_pa).fillna(0) + career
    m = short & (with_22 < config.ROOKIE_FLAG_CAREER_PAS)
    vets = short & ~m
    out["on_2022_board_under_150_pas_counting_2022"] = {
        "pas": int(m.sum()), "batters": int(reg.loc[m, "batter"].nunique()), "share_of_pas_pct": round(100 * float(m.mean()), 2),
        "league_prior_mean_error": cluster_diff(reg.loc[m, "xw_value"] - league[m], reg.loc[m, "batter"]),
        "value_minus_league_mean": cluster_diff(reg.loc[m, "xw_value"] - reg["xw_value"].mean(), reg.loc[m, "batter"])}
    out["other_veterans_league_prior_mean_error"] = cluster_diff(reg.loc[vets, "xw_value"] - league[vets], reg.loc[vets, "batter"])
    return out


def question_2_speed(reg: pd.DataFrame, first_seen: pd.Series) -> dict:
    boards = pd.concat([board(config.RAW_SPEED_BOARD_FILE, s).assign(season=s) for s in [FIRST] + BUILD], ignore_index=True)
    boards["y"], boards["n"] = boards["sprint_speed"].astype(float), boards["competitive_runs"].astype(float)
    fit = fit_normal_prior(boards["y"], boards["n"])
    out = {"fit": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in fit.items()}, "tau": round(float(np.sqrt(fit["tau2"])), 3),
           "prior_strength_runs": round(fit["sigma2"] / fit["tau2"], 2), "board_rows": int(len(boards)), "min_competitive_runs_on_board": int(boards["n"].min())}

    # Does the noise fall like 1/n? First a free power, n^-a, against the assumed a = 1.
    def power_loss(x):
        var = np.exp(x[0]) + np.exp(x[1]) / boards["n"].to_numpy() ** x[2]
        w = 1 / var
        return -normal_loglik(boards["y"].to_numpy(), np.sum(w * boards["y"].to_numpy()) / np.sum(w), var)
    power = minimize(power_loss, [np.log(fit["tau2"]), np.log(fit["sigma2"]), 1.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 4000})
    out["noise_form"] = {"free_power_a": round(float(power.x[2]), 3), "tau2_at_free_power": round(float(np.exp(power.x[0])), 4), "sigma2_at_free_power": round(float(np.exp(power.x[1])), 4),
                         "likelihood_ratio_vs_a_1": round(2 * (-power.fun - fit["loglik"]), 2), "chi2_1df_5pct_critical": 3.84}
    # Then by sample-size bins: observed spread against what the model implies, and whether low-run hitters differ.
    bins = pd.qcut(boards["n"], 6, duplicates="drop")
    rows = []
    for b, g in boards.groupby(bins, observed=True):
        rows.append({"runs": str(b), "batter_seasons": int(len(g)), "mean_speed": round(float(g["y"].mean()), 3), "observed_var": round(float(g["y"].var()), 3),
                     "model_var": round(float((fit["tau2"] + fit["sigma2"] / g["n"]).mean()), 3)})
    out["noise_form"]["by_runs"] = rows
    # Year to year, a batter's true speed mostly cancels, so what's left shows the noise without the spread across hitters.
    wide = boards[["player_id", "season", "y", "n"]]
    pairs = wide.merge(wide.assign(season=wide["season"] - 1), on=["player_id", "season"], suffixes=("_a", "_b"))
    X = np.column_stack([np.ones(len(pairs)), 1 / pairs["n_a"] + 1 / pairs["n_b"]])
    beta = np.linalg.lstsq(X, ((pairs["y_a"] - pairs["y_b"]) ** 2).to_numpy(), rcond=None)[0]
    resid = ((pairs["y_a"] - pairs["y_b"]) ** 2).to_numpy() - X @ beta
    cov = np.linalg.inv(X.T @ X) * resid.var(ddof=2)
    out["noise_form"]["year_to_year"] = {"pairs": int(len(pairs)), "sigma2_slope": round(float(beta[1]), 3), "slope_se": round(float(np.sqrt(cov[1, 1])), 3), "intercept_two_seasons_of_true_change": round(float(beta[0]), 4),
                                         "true_change_sd_per_season": round(float(np.sqrt(max(beta[0], 0) / 2)), 3), "mean_change": round(float((pairs["y_b"] - pairs["y_a"]).mean()), 3)}

    # Rookies on the board in their first season, against the league.
    boards["first_seen"] = boards["player_id"].map(first_seen)
    rookies_on = boards[(boards["first_seen"] == boards["season"]) & (boards["season"] > FIRST)]
    new = fit_normal_prior(rookies_on["y"], rookies_on["n"])
    out["rookies_on_board"] = {"batter_seasons": int(len(rookies_on)), "prior_mean": round(new["mu"], 3), "minus_league_mu": round(new["mu"] - fit["mu"], 3), "tau": round(float(np.sqrt(new["tau2"])), 3),
                               "first_game_fill_error": {"league_mean": {"bias": round(float((rookies_on["y"] - fit["mu"]).mean()), 3), "mae": round(float((rookies_on["y"] - fit["mu"]).abs().mean()), 3)},
                                                         "rookie_mean": {"bias": round(float((rookies_on["y"] - new["mu"]).mean()), 3), "mae": round(float((rookies_on["y"] - new["mu"]).abs().mean()), 3)}}}
    # Rookies with no speed in their first season: how many, and how fast did they turn out to be later?
    bs = reg.groupby(["batter", "season"], as_index=False).size()
    bs["first_seen"] = bs["batter"].map(first_seen)
    keys = set(zip(boards["player_id"], boards["season"]))
    bs["on_board"] = [(b, s) in keys for b, s in zip(bs["batter"], bs["season"])]
    all_earlier = boards.sort_values("season")
    earliest_board = all_earlier.groupby("player_id")["season"].min()
    bs["earlier_board"] = bs["batter"].map(earliest_board) < bs["season"]
    miss = bs[(bs["first_seen"] == bs["season"]) & ~bs["on_board"]]
    later = miss.merge(boards[["player_id", "season", "y", "n"]].rename(columns={"season": "later_season"}), left_on="batter", right_on="player_id")
    later = later[later["later_season"] > later["season"]].sort_values("later_season").groupby("batter").head(1)
    out["rookies_not_on_board_in_first_season"] = {
        "batters": int(len(miss)), "pas": int(miss["size"].sum()), "share_of_pas_pct": round(100 * float(miss["size"].sum() / len(reg)), 3), "median_pas": float(miss["size"].median()), "max_pas": int(miss["size"].max()),
        "later_on_board": {"batters": int(len(later)), "mean_speed": round(float(later["y"].mean()), 3) if len(later) else None,
                           "minus_league_mu": round(float(later["y"].mean() - fit["mu"]), 3) if len(later) else None,
                           "minus_rookie_mean": round(float(later["y"].mean() - new["mu"]), 3) if len(later) else None,
                           "se": round(float(later["y"].std() / np.sqrt(len(later))), 3) if len(later) > 1 else None}}
    # Batter-seasons where someone isn't a rookie but has no earlier speed, so the rookie rule would have to stretch.
    stretch = bs[(bs["first_seen"] < bs["season"]) & ~bs["earlier_board"]]
    out["returning_batters_with_no_earlier_speed"] = {"batter_seasons": int(len(stretch)), "pas": int(stretch["size"].sum()), "share_of_pas_pct": round(100 * float(stretch["size"].sum() / len(reg)), 3),
                                                      "of_which_on_board_this_season": int(stretch["on_board"].sum()), "pas_with_no_speed_this_season_either": int(stretch.loc[~stretch["on_board"], "size"].sum())}
    dates = reg.loc[reg["batter"].map(first_seen) > FIRST].groupby("batter")["game_date"].transform("min")
    rookie_rows = reg[reg["batter"].map(first_seen) > FIRST]
    out["pas_on_a_rookies_first_date"] = {"pas": int((rookie_rows["game_date"] == dates).sum()), "share_of_pas_pct": round(100 * float((rookie_rows["game_date"] == dates).sum() / len(reg)), 3)}
    # A returning batter with few runs last season is pulled toward the league, under the prior-season rule.
    prior = boards.assign(season=boards["season"] + 1)[["player_id", "season", "n"]].rename(columns={"n": "prior_runs"})
    with_prior = bs.merge(prior, left_on=["batter", "season"], right_on=["player_id", "season"])
    out["pas_of_returning_batters_by_prior_season_runs"] = {"under_10": int(with_prior.loc[with_prior["prior_runs"] < 10, "size"].sum()), "10_plus": int(with_prior.loc[with_prior["prior_runs"] >= 10, "size"].sum())}
    return out


def question_3(p: pd.DataFrame, reg: pd.DataFrame, totals: pd.DataFrame, fitted: dict, first_seen: pd.Series) -> dict:
    out = {"board_pas_vs_ours": {}}
    for s in BUILD:
        b = board(config.RAW_XWOBA_BOARD_FILE, s)
        out["board_pas_vs_ours"][s] = {"board": int(b["pa"].sum()), "our_regular": int((p.loc[p["season"] == s, "group"] == "regular").sum()), "our_regular_plus_postseason": int((p["season"] == s).sum())}
    post = p[p["group"] == "postseason"].copy()
    settings = {k: fitted["all_seasons_with_drift"]["settings"][k] for k in ("mu", "tau2", "sigma2", "delta2")}
    chain, _ = season_chain(totals, **settings, memory="chain")
    end = chain.set_index(["batter", "season"])["m_end"]
    post = post.join(end.rename("regular_end"), on=["batter", "season"])
    counted = post[(post["xw_denom"] > 0) & post["regular_end"].notna()]
    out["postseason"] = {"pas": int(len(post)), "share_of_all_pas_pct": round(100 * float(len(post) / len(p)), 2), "batters": int(post["batter"].nunique()),
                         "value_minus_same_batters_end_of_regular_season_estimate": cluster_diff(counted["xw_value"] - counted["regular_end"], counted["batter"]),
                         "pas_of_batters_with_no_regular_season_pa_that_season": int(post["regular_end"].isna().sum())}
    # Next-season test: add each postseason to that season's totals and see if the next season gets better predicted.
    extra = post.groupby(["batter", "season"], as_index=False).agg(total_post=("xw_value", "sum"), n_post=("xw_denom", "sum"))
    both = totals.merge(extra, on=["batter", "season"], how="outer")
    both[["total", "n", "total_post", "n_post"]] = both[["total", "n", "total_post", "n_post"]].fillna(0.0)
    with_post = both.assign(total=both["total"] + both["total_post"], n=both["n"] + both["n_post"])[["batter", "season", "total", "n"]]
    chain_post, _ = season_chain(with_post, **settings, memory="chain")
    seasons_after = reg[reg["season"] > min(BUILD)]
    had_post = pd.MultiIndex.from_frame(extra[["batter", "season"]].assign(season=extra["season"] + 1))
    m = pd.MultiIndex.from_frame(seasons_after[["batter", "season"]]).isin(had_post)
    test = seasons_after[m]
    a, b = predict(test, chain, settings["sigma2"]), predict(test, chain_post, settings["sigma2"])
    out["next_season_of_batters_who_played_in_the_postseason"] = {
        "regular_only": score(test, a), "with_postseason": score(test, b),
        "with_postseason_minus_regular_only_squared_error": cluster_diff((test["xw_value"] - b) ** 2 - (test["xw_value"] - a) ** 2, test["batter"]),
        "note": "2023 is left out because the 2022 board has no postseason PAs; 2025's postseason would inform 2026, which is held out."}
    # Career PAs: does the flag move if the postseason counts?
    rookie_rows = p[p["batter"].map(first_seen) > FIRST].copy()
    rookie_rows["reg_one"] = (rookie_rows["group"] == "regular").astype(float)
    regular_only = as_of_totals(rookie_rows, "reg_one", "one")["reg_one"]
    with_post_career = as_of_totals(rookie_rows, "one", "reg_one")["one"]
    is_reg = rookie_rows["group"] == "regular"
    differ = (regular_only < config.ROOKIE_FLAG_CAREER_PAS) != (with_post_career < config.ROOKIE_FLAG_CAREER_PAS)
    out["career_pa_flag"] = {"regular_pas_where_the_flag_would_differ": int((differ & is_reg).sum()), "batters": int(rookie_rows.loc[differ & is_reg, "batter"].nunique()),
                             "postseason_pas_where_the_flag_would_differ": int((differ & ~is_reg).sum())}
    return out


def main() -> None:
    p = add_as_of(load_pas(BUILD).pipe(lambda d: d[d["group"] == "regular"]))
    all_pas = load_pas(BUILD)
    reg = p[p["xw_denom"] > 0].copy()
    board_22 = board(config.RAW_XWOBA_BOARD_FILE, FIRST)
    totals = season_totals(p, board_22)
    # A rookie has no season earlier in our range. 2022's board reaches every speed-board batter (checked below).
    speed_22 = set(board(config.RAW_SPEED_BOARD_FILE, FIRST)["player_id"])
    board_22_ids = set(board_22["player_id"])
    first_seen = p.groupby("batter")["season"].min()
    for b in board_22_ids | speed_22:
        first_seen.loc[b] = FIRST
    out = {"seasons": BUILD, "pa_counts": {"regular": int(len(p)), "regular_with_denominator": int(len(reg)), "regular_no_denominator": int((p["xw_denom"] == 0).sum())},
           "speed_2022_all_on_xwoba_2022": len(speed_22 - board_22_ids) == 0}
    q1, fitted = question_1(p, totals, reg)
    out["q1"] = q1
    out["q2_xwoba"] = question_2_xwoba(reg, totals, fitted, first_seen, board_22.set_index("player_id")["pa"])
    out["q2_speed"] = question_2_speed(p, first_seen)
    out["q3"] = question_3(all_pas, reg, totals, fitted, first_seen)
    (config.PHASE1_RESULTS_DIR / "feature_options_check.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
