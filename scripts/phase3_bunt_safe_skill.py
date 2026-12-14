"""Phase 3, D240 (Thomas): bunt-for-a-hit safe skill, on top of depth35_safe's third-base depth.

A fair bunt for a hit by batter b is safe with log-odds = depth35_safe's speed, Strategic and depth terms + theta_b.
theta_b ~ Normal(mu, tau^2), mu and tau by maximum marginal likelihood (phase3_bunt_skill.Skill), 2023-25 fair bunts for a hit.
tau says how much hitters really differ once speed and reputation are accounted for. Check: fit 2023-24, score 2025; and the
2023-25 fit scored on 2026 (log loss per bunt, common level vs. personal skill).
Two versions for the MDP:
  depth35_full   every hitter gets the observed level (average safe 0.506 over the real bunts): all of the edge is skill.
  depth35_skill  the prior's mean is depth35_safe's level (half the edge, D227); each hitter's own 2023-25 safe record moves
                 him from there (posterior mean, prior SD tau). A hitter with no bunts stays at depth35_safe's level.
Sacrifices keep their level. Writes results/phase3/bunt_safe_skill.json / .csv and bunt_depth35_full_safe.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_corner_depth as cd  # noqa: E402
from buntrl import config  # noqa: E402
from buntrl.bunt_model import third_base_depth  # noqa: E402
from buntrl.bunts import bunt_class  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402
from phase3_bunt_skill import Skill  # noqa: E402


def posterior(s: Skill, a: pd.DataFrame, mu: float, tau: float) -> pd.Series:
    ll, cats = s._per_batter_ll(a, mu, tau)
    p = ll + s.lw[None, :]
    p = np.exp(p - logsumexp(p, axis=1, keepdims=True))
    return pd.Series(p @ (mu + tau * s.x), index=cats)


def loss_gain(s: Skill, d: pd.DataFrame) -> dict:
    y = d["fair"].to_numpy()
    ll = lambda z: y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z)
    g = ll(d["eta"].to_numpy() + s.mu) - ll(d["eta"].to_numpy() + s.theta(d["batter"]))
    by = pd.Series(g).groupby(d["batter"].to_numpy()).sum()
    return dict(bunts=len(d), gain_per_bunt=float(g.mean()), se=float(np.sqrt(by.size * by.var(ddof=1)) / len(d)))


def main() -> None:
    js = json.loads(config.BUNT_DEPTH35_SAFE_JSON.read_text())
    adj = js["adjustment"]
    dep = adj["depth"]
    feats, _ = cd.load_pas()
    bt = pd.read_parquet(config.DERIVED_DIR / "bunt_table.parquet").dropna(subset=["speed", "alignment"])
    f = bt[(bt["situation"] == "bunt_for_hit") & (bt["bunt_class"] == "bunt_in_play")].drop(columns="xwoba")
    f = f.merge(feats[PA_KEY + ["xwoba", "b_f"]], on=PA_KEY)
    f["fair"] = (bunt_class(f["events"].to_numpy()) == "safe").astype(int)         # Skill's outcome column: here, safe
    f["eta"] = (adj["strategic"] * (f["alignment"] == "Strategic") + adj["beta"] * (f["speed"] - adj["mean_speed"]) + dep["per_ft"]
                * np.array([third_base_depth(s, v, x, b, dep) for s, v, x, b in zip(f["base_out_start"], f["speed"], f["xwoba"], f["b_f"])]))
    f = f.reset_index(drop=True)
    early, y25, fit, y26 = (f[f["season"].isin(q)].reset_index(drop=True) for q in (cd.FIT[:-1], cd.FIT[-1:], cd.FIT, [cd.TEST]))
    e, m = Skill().fit(early), Skill().fit(fit)
    base = adj["level_by_situation"]["bunt_for_hit"]
    own = posterior(m, fit, base, m.tau)
    full = brentq(lambda a: expit(a + fit["eta"]).mean() - fit["fair"].mean(), -4, 4)
    t = fit.groupby("batter").agg(fair_bunts=("fair", "size"), safe=("fair", "sum"))
    t["theta_safe"] = own.reindex(t.index) - base
    t["skill_vs_observed_mean"] = m.skill.reindex(t.index) - m.mu
    t.reset_index().to_csv(config.BUNT_SAFE_SKILL_CSV, index=False)
    grid = {f"tau {v}": -float(logsumexp(m._per_batter_ll(fit, m.mu, v)[0] + m.lw[None, :], axis=1).sum()) for v in (0.01, 0.2, 0.4, 0.6, 0.8)}
    out = {"decision": "D240", "bunts": len(fit), "batters": int(fit["batter"].nunique()), "mu": m.mu, "tau": m.tau, "converged": m.converged,
           "nll": m.nll, "nll_by_tau": grid, "tau_2023_24": e.tau, "score_2025": loss_gain(e, y25), "score_2026": loss_gain(m, y26),
           "depth35_level": base, "full_level": float(full), "theta_safe_quantiles": t["theta_safe"].quantile([0, .05, .5, .95, 1]).to_dict()}
    config.BUNT_SAFE_SKILL_JSON.write_text(json.dumps(jsonable(out), indent=1))
    fa = dict(adj, level_by_situation=dict(adj["level_by_situation"], bunt_for_hit=float(full)))
    config.BUNT_DEPTH35_FULL_SAFE_JSON.write_text(json.dumps(jsonable({"decision": "D240", "adjustment": fa}), indent=1))
    print(json.dumps(jsonable(out), indent=1))
    # GitHub copy: this list of heavy bunters comes from older model versions (phase3_heavy_bunters.py), which a fresh
    # rebuild does not make. It is only printed, so it is skipped when missing.
    heavy = config.PHASE3_RESULTS_DIR / "heavy_bunters_2026.csv"
    if heavy.exists():
        h = pd.read_csv(heavy).set_index("batter")[["name"]].join(t)
        print(h.round(3).to_string())


if __name__ == "__main__":
    main()
