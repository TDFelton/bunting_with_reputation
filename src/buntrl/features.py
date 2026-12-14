"""Batter features (PLAN 1.2).

As-of values: a PA may use only what was known before it. Following Thomas's example (2026-11-02), a PA
on May 15 uses the batter's data through May 14, so every PA from the same date is left out, even earlier
ones in a doubleheader. A PA's date is the day it was played (play_date, D078): the later part of a suspended
game counts on the day it was finished, not on the game's first date as Statcast dates it.

Shrinkage (ASK A1b): each hitter's true value ~ Normal(mu, tau2) across hitters, and his observed average
over n trials ~ Normal(true value, sigma2 / n). Bayes' rule then gives an exact Normal posterior.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def as_of_totals(df: pd.DataFrame, value: str, weight: str, key: str = "batter", date: str = "game_date") -> pd.DataFrame:
    """Each row's batter totals of `value` and `weight` from strictly earlier dates in `df`.

    Pass one season at a time to start each season from zero. A batter's first date gets totals of 0.
    Returns a frame aligned with df's index, with columns named after value and weight.
    """
    daily = df.groupby([key, date], sort=True)[[value, weight]].sum()
    before = daily.groupby(level=key).cumsum().groupby(level=key).shift(1).fillna(0.0)
    joined = df[[key, date]].join(before, on=[key, date])
    return joined[[value, weight]]


def regular_season_as_of(pas: pd.DataFrame, date: str = "game_date") -> pd.DataFrame:
    """As-of xwOBA totals this season, career PAs and first date, from regular-season PAs on strictly earlier dates.

    pas needs group ("regular" or "postseason"), season, batter, the `date` column, xw_value, xw_denom and one (1 per PA).
    The build passes date="play_date", the day MLB says the PA was played (D078).
    Only regular-season PAs count (Thomas, 1.2-Q3). A postseason PA comes after every regular-season date, so it sees
    that whole regular season and nothing from the postseason. Career PAs count every real regular-season PA, across
    seasons. first_date is the batter's first regular-season date that season (missing if he had none).
    Returns asof_total, asof_n, career_before and first_date, aligned with pas's index.
    """
    reg = pas["group"] == "regular"
    r = pas[reg]
    out = pd.DataFrame(index=pas.index, columns=["asof_total", "asof_n", "career_before"], dtype=float)
    out.loc[reg, ["asof_total", "asof_n"]] = pd.concat([as_of_totals(g, "xw_value", "xw_denom", date=date)
                                                        for _, g in r.groupby("season")]).sort_index().to_numpy()
    out.loc[reg, "career_before"] = as_of_totals(r, "one", "xw_denom", date=date)["one"]
    season = r.groupby(["batter", "season"])[["xw_value", "xw_denom", "one"]].sum()
    post = pas.loc[~reg, ["batter", "season"]].join(season, on=["batter", "season"])
    # Career PAs through each season he batted in; a batter with no regular-season PA that season keeps his earlier total.
    through = season["one"].groupby(level="batter").cumsum().rename("career_through").reset_index()
    keys = post[["batter", "season"]].reset_index().sort_values("season")
    career = pd.merge_asof(keys, through.sort_values("season"), on="season", by="batter", direction="backward").set_index("index")["career_through"]
    out.loc[~reg, "asof_total"] = post["xw_value"].fillna(0.0)
    out.loc[~reg, "asof_n"] = post["xw_denom"].fillna(0.0)
    out.loc[~reg, "career_before"] = career.fillna(0.0)
    first = r.groupby(["batter", "season"])[date].min().rename("first_date")
    return out.join(pas[["batter", "season"]].join(first, on=["batter", "season"])["first_date"])


def pa_xwoba_value(last_pitch: pd.DataFrame) -> pd.DataFrame:
    """Each PA's expected wOBA value and denominator, from its final pitch (PLAN 1.2).

    The value is estimated_woba_using_speedangle on a ball in play and woba_value otherwise. A PA with a missing
    or zero woba_denom (intentional walks, sacrifice bunts, a few untracked plays) adds nothing to either total,
    which is what summing and dividing by woba_denom means. Returns xw_value (wOBA points) and xw_denom.
    """
    denom = pd.to_numeric(last_pitch["woba_denom"], errors="coerce").fillna(0.0)
    expected = pd.to_numeric(last_pitch["estimated_woba_using_speedangle"], errors="coerce")
    value = expected.where(expected.notna(), pd.to_numeric(last_pitch["woba_value"], errors="coerce"))
    return pd.DataFrame({"xw_value": value.where(denom > 0, 0.0).fillna(0.0).astype(float), "xw_denom": denom.astype(float)})


def normal_loglik(y: np.ndarray, mean: np.ndarray, var: np.ndarray) -> float:
    """Sum of Normal log densities."""
    return float(-0.5 * np.sum(np.log(2 * np.pi * var) + (y - mean) ** 2 / var))


def fit_normal_prior(y: np.ndarray, n: np.ndarray) -> dict:
    """Maximum marginal likelihood for true ~ Normal(mu, tau2), observed y ~ Normal(true, sigma2 / n).

    Integrating out each hitter's true value gives y ~ Normal(mu, tau2 + sigma2 / n), so hitters with few trials
    count for less. Given the variances, the best mu is a weighted mean, so only the variances are searched.
    """
    y, n = np.asarray(y, float), np.asarray(n, float)

    def fit_mu(tau2, sigma2):
        weight = 1 / (tau2 + sigma2 / n)
        return np.sum(weight * y) / np.sum(weight)

    def loss(log_var):
        tau2, sigma2 = np.exp(log_var)
        return -normal_loglik(y, fit_mu(tau2, sigma2), tau2 + sigma2 / n)

    # Start from the spread of the larger samples and the noise that spread leaves over.
    big = n >= np.median(n)
    tau2_start = max(np.var(y[big]) * 0.5, 1e-8)
    sigma2_start = max(np.mean((y - np.average(y, weights=n)) ** 2 * n), 1e-8)
    fit = minimize(loss, np.log([tau2_start, sigma2_start]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 4000})
    tau2, sigma2 = np.exp(fit.x)
    return {"mu": float(fit_mu(tau2, sigma2)), "tau2": float(tau2), "sigma2": float(sigma2), "loglik": float(-fit.fun), "converged": bool(fit.success)}


def normal_posterior(m0, v0, total, n, sigma2):
    """Posterior mean and variance of a true value with prior Normal(m0, v0), after n trials summing to `total`."""
    precision = 1 / np.asarray(v0, float) + np.asarray(n, float) / sigma2
    return (np.asarray(m0, float) / v0 + np.asarray(total, float) / sigma2) / precision, 1 / precision


def season_chain(totals: pd.DataFrame, mu: float, tau2: float, sigma2: float, delta2: float = 0.0, memory: str = "chain",
                 new_mu: float | None = None, new_tau2: float | None = None, first_season: int | None = None) -> tuple[pd.DataFrame, float]:
    """Start-of-season priors, batter by batter, season by season.

    `totals` has one row per batter-season: batter, season, total (summed value), n. A returning batter's prior is
    his most recent earlier posterior, with delta2 of added variance per season since then, for how much true talent
    moves between seasons (delta2 = 0 means it doesn't). memory "chain" carries his whole history forward; "one" keeps
    only his latest season. A batter with no earlier season starts from Normal(mu, tau2), or from Normal(new_mu, new_tau2)
    if given and his first season comes after first_season, which is when the data begins, so it isn't really his first.

    Returns the frame with m0, v0, m_end, v_end added, and the total log likelihood of the observed seasons given
    their priors, which for memory "chain" is the exact marginal likelihood of this random-walk model.
    """
    out = totals.sort_values(["season", "batter"]).reset_index(drop=True)
    ids, index = np.unique(out["batter"].to_numpy(), return_inverse=True)
    state_m, state_v = np.zeros(len(ids)), np.zeros(len(ids))
    state_season = np.full(len(ids), -1)
    season, total, n = out["season"].to_numpy(), out["total"].to_numpy(float), out["n"].to_numpy(float)
    m0, v0, m_end, v_end = (np.zeros(len(out)) for _ in range(4))
    loglik = 0.0
    for s in np.unique(season):
        rows = np.flatnonzero(season == s)
        who = index[rows]
        back = state_season[who] >= 0
        start_m, start_v = np.full(len(rows), mu, dtype=float), np.full(len(rows), tau2, dtype=float)
        if new_mu is not None and (first_season is None or s > first_season):
            start_m[:] = new_mu
            start_v[:] = new_tau2
        m0[rows] = np.where(back, state_m[who], start_m)
        v0[rows] = np.where(back, state_v[who] + delta2 * (s - state_season[who]), start_v)
        seen = n[rows] > 0
        y = total[rows][seen] / n[rows][seen]
        loglik += normal_loglik(y, m0[rows][seen], v0[rows][seen] + sigma2 / n[rows][seen])
        m_end[rows], v_end[rows] = normal_posterior(m0[rows], v0[rows], total[rows], n[rows], sigma2)
        if memory == "chain":
            state_m[who], state_v[who] = m_end[rows], v_end[rows]
        else:
            state_m[who], state_v[who] = normal_posterior(start_m, start_v, total[rows], n[rows], sigma2)
        state_season[who] = s
    return out.assign(m0=m0, v0=v0, m_end=m_end, v_end=v_end), float(loglik)


def fit_season_chain(totals: pd.DataFrame, start: dict, first_season: int | None = None) -> dict:
    """Maximum likelihood for the whole random-walk model at once (Thomas's choice for ASK 1.2-Q1, 2026-11-06).

    Fits mu, tau2, sigma2 and delta2, plus new_mu and new_tau2 for batters whose first season comes after
    first_season (his choice for rookies, 1.2-Q2) when first_season is given. Nelder-Mead is restarted once from
    its answer, since it can stop early in six dimensions; both log likelihoods are returned.
    """
    rookies = first_season is not None

    def unpack(x):
        out = {"mu": x[0], "tau2": np.exp(x[1]), "sigma2": np.exp(x[2]), "delta2": np.exp(x[3])}
        if rookies:
            out.update(new_mu=x[4], new_tau2=np.exp(x[5]))
        return out

    def loss(x):
        return -season_chain(totals, **unpack(x), first_season=first_season)[1]

    x = [start["mu"], np.log(start["tau2"]), np.log(start["sigma2"]), np.log(start["delta2"])]
    if rookies:
        x += [start.get("new_mu", start["mu"]), np.log(start.get("new_tau2", start["tau2"]))]
    options = {"xatol": 1e-4, "fatol": 1e-3, "maxiter": 6000, "maxfev": 6000}
    first = minimize(loss, x, method="Nelder-Mead", options=options)
    again = minimize(loss, first.x, method="Nelder-Mead", options=options)
    return {**{k: float(v) for k, v in unpack(again.x).items()}, "loglik": float(-again.fun),
            "loglik_before_restart": float(-first.fun), "converged": bool(again.success)}


def speed_as_of(pas: pd.DataFrame, speed: pd.DataFrame, date: str = "game_date") -> pd.DataFrame:
    """Each PA's sprint speed, by the approved rule (PLAN 1.2; docs/doc.md D056, D064, and Thomas's 1.2-Q2 answer).

    pas needs batter, season, the `date` column and first_date (the batter's first regular-season date that season,
    from the same date column; the build uses play_date, D078).
    speed has one row per board season: batter, season, speed (ft/s).
      - His most recent board season before this one, if there is one ("prior_season").
      - Otherwise this season's board value ("current_season"). That value includes runs from later dates, a deliberate
        exception to the as-of rule, so it is missing on his first date ("first_date").
      - Otherwise missing ("no_board"). Missing speeds stay missing: fits that use speed drop those PAs.
    Returns speed, speed_source and speed_board_season, aligned with pas's index.
    """
    as_int = {"batter": "int64", "season": "int64"}
    speed = speed.astype(as_int)
    key = pas[["batter", "season"]].drop_duplicates().astype(as_int)
    earlier = pd.merge_asof(key.sort_values("season"),
                            speed[["batter", "season", "speed"]].assign(board_season=speed["season"]).sort_values("season")
                            .rename(columns={"season": "season_key"}),
                            left_on="season", right_on="season_key", by="batter", allow_exact_matches=False, direction="backward")
    earlier = earlier.set_index(["batter", "season"])[["speed", "board_season"]]
    now = speed.set_index(["batter", "season"])["speed"]
    j = pas[["batter", "season", date, "first_date"]].astype(as_int).join(earlier, on=["batter", "season"]).join(now.rename("current"), on=["batter", "season"])
    has_earlier = j["speed"].notna()
    has_now = ~has_earlier & j["current"].notna()
    first = has_now & (j[date] == j["first_date"])
    source = np.select([has_earlier, first, has_now], ["prior_season", "first_date", "current_season"], "no_board")
    value = j["speed"].where(has_earlier, j["current"].where(has_now & ~first))
    board_season = j["board_season"].where(has_earlier, j["season"].where(has_now & ~first))
    return pd.DataFrame({"speed": value.astype(float), "speed_source": source, "speed_board_season": board_season.astype("Int64")}, index=pas.index)
