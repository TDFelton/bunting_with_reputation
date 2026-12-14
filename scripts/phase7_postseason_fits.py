"""D264 (Thomas, F4 = blend): move three regular-season pieces toward the postseason, as far as the postseasons themselves support.

For each memory N, on the 2023-2026 postseason PAs (b_f = the bunt share of the hitter's last N PAs, postseason ones included):
  alignment  logit P(Strategic) = regular-season model + u0 + u1 d / SD(d),  d = b_f - b0
  zones      each zone's logit = regular-season model + v_zone (an overall mix shift; no new response to b_f)
  swings     a constant added to swing-away run values: postseason mean of actual minus a regular-season regression on base-out, xwOBA,
             speed, alignment and season (runs per PA). Does not depend on N
Each adjustment has a normal prior at 0 (the regular season). Its SD is chosen from a grid by leave-one-postseason-out prediction
(log loss; squared error for swings): SD 0 keeps the regular season, a large one is the postseason alone.
Bunt results, third-base depth and the pitch response to b_f stay regular season: too few postseason bunts (D263).
Writes results/phase7/w<N>/alignment_playoff.pkl, zone_mix_playoff.pkl and results/phase7/postseason_fits.json.
Usage: python scripts/phase7_postseason_fits.py
"""
import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.opponent import load, save, window_beliefs  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402
from phase2_test1_check import GAP  # noqa: E402

YEARS = (2023, 2024, 2025, 2026)


def pieces_dir(n: int) -> Path:
    return config.W200_DIR if n == config.SERIES_MEMORY_REF else config.PHASE7_RESULTS_DIR / f"w{n}"


def playoff_dir(n: int) -> Path:
    d = config.PHASE7_RESULTS_DIR / f"w{n}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fit_logit(x: np.ndarray, y: np.ndarray, offset: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MAP estimate of u ~ N(0, diag(sd^2)) with a fixed offset (Newton), and its posterior SD. sd = 0 pins a coefficient at 0."""
    on, u, post = sd > 0, np.zeros(len(sd)), np.zeros(len(sd))
    if not on.any():
        return u, post
    xs, pen, v = x[:, on], np.diag(1 / sd[on] ** 2), np.zeros(on.sum())
    for _ in range(50):
        p = 1 / (1 + np.exp(-(offset + xs @ v)))
        h = xs.T @ (xs * (p * (1 - p))[:, None]) + pen
        step = np.linalg.solve(h, xs.T @ (y - p) - pen @ v)
        v = v + step
        if np.abs(step).max() < 1e-10:
            break
    u[on], post[on] = v, np.sqrt(np.diag(np.linalg.inv(h)))
    return u, post


def fit_zone(off: np.ndarray, y: np.ndarray, sd: float) -> np.ndarray:
    """MAP zone shifts v ~ N(0, sd^2) each, added to the regular-season logits."""
    if sd == 0:
        return np.zeros(off.shape[1])
    one = np.eye(off.shape[1])[y]

    def f(v):
        lp = log_softmax(off + v, axis=1)
        return -(lp * one).sum() + 0.5 * (v ** 2).sum() / sd ** 2, -(one - np.exp(lp)).sum(axis=0) + v / sd ** 2
    return minimize(f, np.zeros(off.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-4}).x


def choose(grid, seasons: np.ndarray, fit, loss) -> tuple:
    """The grid point with the lowest leave-one-postseason-out loss: fit(mask, g) -> estimate, loss(mask, estimate) -> summed loss."""
    tot = {g: [float(loss(seasons == y, fit(seasons != y, g))) for y in YEARS] for g in grid}
    best = min(grid, key=lambda g: sum(tot[g]))
    return best, tot


def postseason_rows() -> tuple[pd.DataFrame, float]:
    pa = pd.read_parquet(config.PA_TABLE_FILE).sort_values(["batter", "play_date", "game_order", "game_pk", "at_bat_number"]).reset_index(drop=True)
    pa = pa.merge(pd.read_parquet(config.BATTER_FEATURES_FILE, columns=PA_KEY + ["speed", "xwoba"]), on=PA_KEY, how="left", validate="1:1")
    b0 = float(pa.loc[(pa["group"] == "regular") & pa["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    for n in (*config.SERIES_MEMORIES, config.SERIES_MEMORY_REF):
        pa[f"b_{n}"] = window_beliefs(pa["batter"], pa["bunt_attempt"], n, b0)
    return pa, b0


def swing_level(pa: pd.DataFrame) -> dict:
    d = pa[(pa["bunt_attempt"] == 0) & pa["pa_run_value"].notna() & pa["alignment"].notna() & pa["speed"].notna() & pa["xwoba"].notna()]
    x = pd.concat([d[["xwoba", "speed"]], (d["alignment"] == "Strategic").rename("st").astype(float),
                   pd.get_dummies(d["base_out"], dtype=float), pd.get_dummies(d["season"], dtype=float).iloc[:, 1:]], axis=1).to_numpy(float)
    y, reg = d["pa_run_value"].to_numpy(), (d["group"] == "regular").to_numpy()
    beta = np.linalg.lstsq(x[reg], y[reg], rcond=None)[0]
    r, s = (y - x @ beta)[~reg], d["season"].to_numpy()[~reg]
    var = float(r.var())
    grid = (0.0, *config.SERIES_SWING_PRIOR_SDS)
    est = lambda k, sd: 0.0 if sd == 0 else float(r[k].sum() / var / (k.sum() / var + 1 / sd ** 2))
    sd, tot = choose(grid, s, est, lambda k, e: ((r[k] - e) ** 2).sum())
    return {"pas": len(r), "raw_mean": float(r.mean()), "raw_se": float(np.sqrt(var / len(r))),
            "raw_by_postseason": {int(t): float(r[s == t].mean()) for t in YEARS}, "prior_sd": sd, "shift": est(np.ones(len(r), bool), sd),
            "loo_squared_error": {str(g): sum(v) for g, v in tot.items()}, "at_grid_edge": sd == grid[-1]}


def bunt_level_check(pa: pd.DataFrame) -> dict:
    """Do postseason bunts also come in below the regular season's? Same kind of residual, from a regression on regular-season bunt PAs
    (third base empty, the model's bunt states; ridge-free, base-out, speed, alignment, season). Not used in the model: too few bunts."""
    d = pa[(pa["bunt_attempt"] == 1) & pa["pa_run_value"].notna() & pa["alignment"].notna() & pa["speed"].notna() & pa["base_out"].str[2].eq("_")]
    x = pd.concat([d[["speed"]], (d["alignment"] == "Strategic").rename("st").astype(float), pd.get_dummies(d["base_out"], dtype=float),
                   pd.get_dummies(d["season"], dtype=float).iloc[:, 1:]], axis=1).to_numpy(float)
    y, reg = d["pa_run_value"].to_numpy(), (d["group"] == "regular").to_numpy()
    r = (y - x @ np.linalg.lstsq(x[reg], y[reg], rcond=None)[0])[~reg]
    from phase3_version_compare import clustered_mean
    return clustered_mean(pd.Series(r), pd.Series(d["batter"].to_numpy()[~reg]))


def main() -> None:
    pa, b0 = postseason_rows()
    out = {"decision": "D264", "b0": b0, "swings": swing_level(pa), "bunts_vs_regular_season": bunt_level_check(pa), "memories": {}}
    print("bunts", out["bunts_vs_regular_season"])
    print("swings", out["swings"], flush=True)
    al = pa[(pa["group"] == "postseason") & pa["alignment"].notna() & pa["speed"].notna() & pa["xwoba"].notna()].reset_index(drop=True)
    pt = pd.read_parquet(config.PITCH_TABLE_FILE, filters=[("group", "==", "postseason")], columns=PA_KEY + ["pitch_number", "count", "zone"])
    pt = pt[pt["zone"].notna()].merge(al.drop(columns=["bunt_class"]), on=PA_KEY).reset_index(drop=True)
    y, yz = (al["alignment"] == "Strategic").to_numpy(float), pd.Categorical(pt["zone"], categories=config.ZONES).codes
    s, sz = al["season"].to_numpy(), pt["season"].to_numpy()
    for n in (*config.SERIES_MEMORIES, config.SERIES_MEMORY_REF):
        draw, zm = load(pieces_dir(n) / "alignment_model_recent_2026.pkl"), load(pieces_dir(n) / "zone_mix_one_belief_2023_2025.pkl")
        assert abs(draw.b0 - b0) < 1e-12
        # alignment
        off = draw.model.design(draw.inputs(al.assign(b_f=al[f"b_{n}"], b_s=b0))) @ draw.model.params
        d = al[f"b_{n}"].to_numpy() - b0
        x = np.c_[np.ones(len(d)), d / d.std()]
        ll = lambda k, u: np.logaddexp(0, np.where(y[k] == 1, -1, 1) * (off[k] + x[k] @ u)).sum()
        g = list(itertools.product((0.0, *config.SERIES_LOGIT_PRIOR_SDS), repeat=2))
        best, tot = choose(g, s, lambda k, sd: fit_logit(x[k], y[k], off[k], np.array(sd))[0], ll)
        u, se = fit_logit(x, y, off, np.array(best))
        new = copy.deepcopy(draw)
        j = new.model.names.index(GAP)
        new.model.params = new.model.params.copy()
        new.model.params[0] += u[0]
        new.model.params[j] += u[1] / d.std()
        assert new.model.names[0] == "intercept"
        p = new.p_strategic(al.assign(b_f=al[f"b_{n}"], b_s=b0))
        assert np.allclose(p, 1 / (1 + np.exp(-(off + x @ u))))
        save(new, playoff_dir(n) / "alignment_playoff.pkl")
        # zones
        oz = zm.logits(pt.assign(b=pt[f"b_{n}"] - b0))
        lz = lambda k, v: -log_softmax(oz[k] + v, axis=1)[np.arange(k.sum()), yz[k]].sum()
        sdz, totz = choose((0.0, *config.SERIES_LOGIT_PRIOR_SDS), sz, lambda k, sd: fit_zone(oz[k], yz[k], sd), lz)
        v = fit_zone(oz, yz, sdz)
        zn = copy.deepcopy(zm)
        zn.model.intercept_ = zn.model.intercept_ + v
        assert np.allclose(zn.logits(pt.assign(b=pt[f"b_{n}"] - b0)), oz + v)
        save(zn, playoff_dir(n) / "zone_mix_playoff.pkl")
        share = lambda a: dict(zip(config.ZONES, np.exp(log_softmax(a, axis=1)).mean(axis=0)))
        out["memories"][n] = {
            "alignment": {"pas": len(al), "prior_sds": best, "u0": u[0], "u0_se": se[0], "u1_per_sd": u[1], "u1_se": se[1], "sd_d": float(d.std()),
                          "slope_change_per_unit": u[1] / d.std(), "regular_slope_at_mean_speed": float(draw.model.params[j]),
                          "actual": float(y.mean()), "regular_model": float((1 / (1 + np.exp(-off))).mean()), "blended_model": float(p.mean()),
                          "loo_log_loss_regular": sum(tot[(0.0, 0.0)]), "loo_log_loss_chosen": sum(tot[best]),
                          "loo_by_postseason_gain": dict(zip(YEARS, np.subtract(tot[(0.0, 0.0)], tot[best]))),
                          "at_grid_edge": config.SERIES_LOGIT_PRIOR_SDS[-1] in best},
            "zones": {"pitches": len(pt), "prior_sd": sdz, "shifts": dict(zip(config.ZONES, v)),
                      "actual": pd.Series(yz).map(dict(enumerate(config.ZONES))).value_counts(normalize=True).to_dict(),
                      "regular_model": share(oz), "blended_model": share(oz + v), "loo_log_loss_regular": sum(totz[0.0]), "loo_log_loss_chosen": sum(totz[sdz]),
                      "loo_by_postseason_gain": dict(zip(YEARS, np.subtract(totz[0.0], totz[sdz])))}}
        print(n, json.dumps(jsonable(out["memories"][n])), flush=True)
    (config.PHASE7_RESULTS_DIR / "postseason_fits.json").write_text(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
