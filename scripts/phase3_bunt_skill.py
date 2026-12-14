"""Phase 3, D217 (Thomas): each batter's bunt skill, P(fair) on an attempt, as a fixed per-batter rate shrunk to the league.

Replaces D212's b_f and speed slopes (Thomas: a higher fair rate among recent bunters is better bunters bunting more,
not bunts getting more fair with use). Model: an attempt by batter b in situation x zone x count cell c is fair with
  P = sigmoid(logit(p_c) + theta_b),   theta_b ~ Normal(mu, tau^2)  (empirical Bayes),
where p_c is the league cell's fair probability (bunt_model, D144) and theta_b the batter's skill on the log-odds
scale. mu and tau are fitted by maximum marginal likelihood across batters (Gauss-Hermite quadrature,
BUNT_SKILL_GH_NODES nodes); each batter's skill is his posterior mean, so few attempts mean a skill near mu (a batter
with none gets mu). P(safe | fair) stays the cells' function of start state, speed tercile and alignment (Thomas).
Check (honest): fit on 2023-24, score 2025 attempts with and without the skills (log loss per attempt, batter-paired SE).
Main fit: all 2023-25 regular-season attempts (squeezes included: skill is skill), giving each hitter's skill entering
2026 (D192). Writes results/phase3/bunt_skill.csv (batter, attempts, fair, skill) and bunt_skill.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.bunt_model import load as load_bunts  # noqa: E402
from buntrl.bunts import ATTEMPT_RESULTS  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.pitch_models import cell_index  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402


def attempts(seasons) -> pd.DataFrame:
    bm = load_bunts()
    pt = pd.read_parquet(config.PITCH_TABLE_FILE, filters=[("group", "==", "regular")],
                         columns=PA_KEY + ["season", "batter", "zone", "count", "result", "base_out_start"])
    a = pt[pt["season"].isin(seasons) & pt["result"].isin(ATTEMPT_RESULTS) & pt["zone"].notna()].copy()
    cells = cell_index(a["zone"].to_numpy(), a["count"].to_numpy())
    j = ATTEMPT_RESULTS.index("fair_bunt")
    a["p_cell"] = [bm.attempt_cells(s)[c, j] for s, c in zip(a["base_out_start"], cells)]
    a["fair"] = (a["result"] == "fair_bunt").astype(int)
    a["eta"] = np.log(np.clip(a["p_cell"], config.PROB_CLIP, 1 - config.PROB_CLIP)
                      / np.clip(1 - a["p_cell"], config.PROB_CLIP, 1))
    return a.reset_index(drop=True)


class Skill:
    """theta_b ~ N(mu, tau^2) on the log-odds of a fair attempt, offset by the cell; fitted by marginal likelihood."""

    def __init__(self, nodes: int = config.BUNT_SKILL_GH_NODES):
        x, w = np.polynomial.hermite_e.hermegauss(nodes)         # probabilists' Hermite: integrates against N(0, 1)
        self.x, self.lw = x, np.log(w / w.sum())

    def _per_batter_ll(self, a: pd.DataFrame, mu: float, tau: float) -> tuple[np.ndarray, np.ndarray]:
        """(batters, nodes): log P(batter's attempts | theta at each node)."""
        theta = mu + tau * self.x
        b = pd.Categorical(a["batter"])
        z = a["eta"].to_numpy()[:, None] + theta[None, :]
        y = a["fair"].to_numpy()[:, None]
        ll = y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z)     # log sigmoid(z), log(1 - sigmoid(z))
        out = np.zeros((len(b.categories), len(theta)))
        np.add.at(out, b.codes, ll)
        return out, np.asarray(b.categories)

    def fit(self, a: pd.DataFrame):
        def nll(p):
            ll, _ = self._per_batter_ll(a, p[0], np.exp(p[1]))
            return -float(logsumexp(ll + self.lw[None, :], axis=1).sum())
        r = minimize(nll, x0=np.array([0.0, np.log(0.3)]), method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-6, maxiter=2000))
        self.mu, self.tau, self.converged, self.nll = float(r.x[0]), float(np.exp(r.x[1])), bool(r.success), float(r.fun)
        ll, cats = self._per_batter_ll(a, self.mu, self.tau)
        post = ll + self.lw[None, :]
        post = np.exp(post - logsumexp(post, axis=1, keepdims=True))
        theta = self.mu + self.tau * self.x
        self.skill = pd.Series(post @ theta, index=cats)
        self.skill_sd = pd.Series(np.sqrt(np.maximum(post @ theta ** 2 - (post @ theta) ** 2, 0)), index=cats)
        return self

    def theta(self, batters) -> np.ndarray:
        """Each batter's skill (posterior mean); mu for a batter with no attempts in the fit."""
        return pd.Series(batters).map(self.skill).fillna(self.mu).to_numpy(float)


def main() -> None:
    sel = attempts(list(config.TEST1_SELECT_FIT_SEASONS) + [config.TEST1_SELECT_SEASON])
    fit, val = sel[sel["season"].isin(config.TEST1_SELECT_FIT_SEASONS)], sel[sel["season"] == config.TEST1_SELECT_SEASON]
    s = Skill().fit(fit)
    y = val["fair"].to_numpy()
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    l_cell = ll(np.clip(val["p_cell"].to_numpy(), config.PROB_CLIP, 1 - config.PROB_CLIP))
    l_skill = ll(np.clip(expit(val["eta"].to_numpy() + s.theta(val["batter"])), config.PROB_CLIP, 1 - config.PROB_CLIP))
    diff = pd.Series(l_cell - l_skill).groupby(val["batter"].to_numpy()).sum()
    n_b = diff.size
    se = float(np.sqrt(n_b * diff.var(ddof=1)) / len(val))
    check = dict(fit_seasons=list(config.TEST1_SELECT_FIT_SEASONS), test_season=config.TEST1_SELECT_SEASON,
                 fit_attempts=len(fit), test_attempts=len(val), mu=s.mu, tau=s.tau, converged=s.converged,
                 log_loss_cells=float(l_cell.mean()), log_loss_with_skill=float(l_skill.mean()),
                 gain_per_attempt=float((l_cell - l_skill).mean()), gain_se_batter_paired=se, test_batters=n_b,
                 test_batters_seen_in_fit=int(val["batter"].isin(s.skill.index).groupby(val["batter"]).first().sum()))

    a = attempts(list(config.SIM_FIT_SEASONS))
    m = Skill().fit(a)
    per = a.groupby("batter").agg(attempts=("fair", "size"), fair=("fair", "sum"), cell_fair=("p_cell", "mean"))
    per["skill"], per["skill_sd"] = m.skill.reindex(per.index), m.skill_sd.reindex(per.index)
    per["raw_fair_rate"] = per["fair"] / per["attempts"]
    per.reset_index().to_csv(config.BUNT_SKILL_CSV, index=False)
    q = per["skill"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
    out = {"decision": "D217", "seasons": list(config.SIM_FIT_SEASONS), "attempts": len(a), "batters": len(per),
           "mu": m.mu, "tau": m.tau, "converged": m.converged, "skill_quantiles": q,
           "fair_rate_league": float(a["fair"].mean()), "holdout_check": check,
           "note": "skill = log-odds shift of a fair attempt from the league cell; batters without attempts get mu"}
    config.BUNT_SKILL_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
