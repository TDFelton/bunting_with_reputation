"""Opponent responses (PLAN Phase 2), and the 2023-2025 zone mix the 1.8 validation needs first (D135-D137).

Belief: the league's perceived bunt rate b for a hitter, entering each of his PAs, from his own regular-season PAs in
MLB's play order (1.3): b <- (1 - rho) b + rho 1[bunt] after each PA, starting at b0 (the league rate, D136 Q21).
These are continuous values; the MDP's grid and stochastic rounding come in Phase 3.

Zone mix (PLAN Test 3): P(zone | b, xwOBA, speed, count, controls), a ridge-penalized multinomial logit over the
four attack zones with b linear (no b x speed or b x xwOBA terms, B5), smooth (spline) xwOBA and speed, and indicator
terms for count, pitcher hand, batter hand, lineup slot, base-out, inning (10+ pooled) and score differential
(clipped to +-ZONE_SCORE_DIFF_CAP). C is tuned on an inner hold-out of batters, as pitch_models.SplineLogit.
Units: b is a share of PAs; probabilities.
"""
import pickle
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from buntrl import config
from buntrl.data import BASE_OUT_STATES
from buntrl.pitch_models import COUNTS, SplineLogit, inner_holdout, pitch_log_loss


def beliefs(batter, bunt, rho: float, b0: float) -> np.ndarray:
    """Belief entering each PA. Rows must be grouped by batter and in each batter's PA order."""
    batter, bunt = np.asarray(batter), np.asarray(bunt, float)
    b = np.empty(len(bunt))
    start = np.r_[True, batter[1:] != batter[:-1]]
    cur = b0
    for i in range(len(bunt)):
        if start[i]:
            cur = b0
        b[i] = cur
        cur = (1 - rho) * cur + rho * bunt[i]
    return b


def window_beliefs(batter, bunt, n: int, b0: float) -> np.ndarray:
    """D207 (Thomas): belief entering each PA = the batter's bunt-attempt share over his previous n PAs, across seasons.
    A batter with k < n earlier PAs (the data start in 2023) has the n - k missing PAs filled at the league rate b0, the
    same start as beliefs() (D136). Rows must be grouped by batter and in each batter's PA order."""
    batter, bunt = np.asarray(batter), np.asarray(bunt, float)
    out = np.empty(len(bunt))
    start = np.r_[0, np.flatnonzero(batter[1:] != batter[:-1]) + 1, len(bunt)]
    for a, z in zip(start[:-1], start[1:]):
        c = np.r_[0.0, np.cumsum(bunt[a:z])]                 # c[i] = bunts in the batter's first i PAs
        i = np.arange(z - a)                                  # PAs before this one
        lo = np.maximum(i - n, 0)
        k = i - lo                                            # earlier PAs inside the window
        out[a:z] = (c[i] - c[lo] + b0 * (n - k)) / n
    return out


def belief_grid(batter, bunt, rhos, b0: float) -> np.ndarray:
    """Beliefs entering each PA at every rho: (rows, len(rhos)). Same row-order rule as beliefs()."""
    return np.column_stack([beliefs(batter, bunt, r, b0) for r in rhos])


class AlignmentModel:
    """Test 1 (D159): an unpenalized logit of P(Strategic on the PA's first pitch).

    Terms: intercept; b and b x (speed - mean speed) unless with_b is False (the no-b baseline); spline bases for speed
    and xwOBA; indicators for batter hand, lineup slot, base-out, inning (10+ pooled), score differential (clipped) and
    season. A season after the last fitting season is coded as that season (D156: 2026 uses 2025's level).
    Rows need b (if with_b), speed (ft/s), xwoba, stand, lineup_slot, base_out, inning, score_diff, season and, to fit,
    strategic (0/1). Units: b is a share of PAs; probabilities.
    """

    def __init__(self, with_b: bool = True, extra: tuple = (), batter_fe: bool = False):
        """extra: names of further belief columns (D163's gap d); each adds the column and column x (speed - mean).
        batter_fe: one dummy per batter but the first (D163 plan B); predictions then exist only for fitted batters."""
        self.with_b = with_b
        self.extra = tuple(extra)
        self.batter_fe = batter_fe

    def _codes(self, d: pd.DataFrame) -> dict:
        inning = np.minimum(d["inning"].to_numpy(int), config.ZONE_INNING_CAP)
        score = np.clip(d["score_diff"].to_numpy(int), -config.ZONE_SCORE_DIFF_CAP, config.ZONE_SCORE_DIFF_CAP)
        season = np.minimum(d["season"].to_numpy(int), max(self.seasons))
        cat = {"stand": (pd.Categorical(d["stand"], ["R", "L"]).codes, 2),
               "lineup_slot": (d["lineup_slot"].to_numpy(int) - 1, 9),
               "base_out": (pd.Categorical(d["base_out"], BASE_OUT_STATES).codes, len(BASE_OUT_STATES)),
               "inning": (inning - 1, config.ZONE_INNING_CAP),
               "score_diff": (score + config.ZONE_SCORE_DIFF_CAP, 2 * config.ZONE_SCORE_DIFF_CAP + 1),
               "season": (pd.Categorical(season, list(self.seasons)).codes, len(self.seasons))}
        for name, (codes, _) in cat.items():
            if (np.asarray(codes) < 0).any():
                raise ValueError(f"unknown {name} value")
        return cat

    def design(self, d: pd.DataFrame) -> np.ndarray:
        """Dense design matrix, columns named in self.names (set at fit)."""
        n = len(d)
        cols = [np.ones((n, 1))]
        if self.with_b:
            b = d["b"].to_numpy(float)
            cols.append(np.column_stack([b, b * (d["speed"].to_numpy(float) - self.speed_mean)]))
        for name in self.extra:
            e = d[name].to_numpy(float)
            cols.append(np.column_stack([e, e * (d["speed"].to_numpy(float) - self.speed_mean)]))
        cols.append(self.speed_basis.transform(d["speed"].to_numpy(float).reshape(-1, 1)).toarray())
        cols.append(self.xwoba_basis.transform(d["xwoba"].to_numpy(float).reshape(-1, 1)).toarray())
        for codes, levels in self._codes(d).values():
            onehot = np.zeros((n, levels))
            onehot[np.arange(n), np.asarray(codes, int)] = 1.0
            cols.append(onehot[:, 1:])
        if self.batter_fe:
            codes = pd.Categorical(d["batter"], self.batters).codes
            if (codes < 0).any():
                raise ValueError("batter not in the fixed-effects fit")
            fe = np.zeros((n, len(self.batters)))
            fe[np.arange(n), codes] = 1.0
            cols.append(fe[:, 1:])
        return np.hstack(cols)

    def _names(self) -> list:
        names = ["intercept"] + (["b", "b_x_speed_c"] if self.with_b else [])
        for name in self.extra:
            names += [name, f"{name}_x_speed_c"]
        names += [f"speed_s{i}" for i in range(self.speed_basis.n_features_out_)]
        names += [f"xwoba_s{i}" for i in range(self.xwoba_basis.n_features_out_)]
        levels = {"stand": ["R", "L"], "lineup_slot": list(range(1, 10)), "base_out": list(BASE_OUT_STATES),
                  "inning": list(range(1, config.ZONE_INNING_CAP + 1)),
                  "score_diff": list(range(-config.ZONE_SCORE_DIFF_CAP, config.ZONE_SCORE_DIFF_CAP + 1)),
                  "season": list(self.seasons)}
        for k, v in levels.items():
            names += [f"{k}={x}" for x in v[1:]]
        if self.batter_fe:
            names += [f"batter={x}" for x in self.batters[1:]]
        return names

    def fit(self, d: pd.DataFrame, groups=None, weights=None, cov: bool = True):
        """Maximum likelihood (IRLS). groups: batter ids for clustered SEs (needed if cov). weights:
        frequency weights (the batter bootstrap's resample counts); the log likelihood is then the weighted one."""
        import statsmodels.api as sm
        self.seasons = tuple(sorted(d["season"].unique()))
        self.batters = list(np.sort(d["batter"].unique())) if self.batter_fe else []
        self.speed_mean = float(d["speed"].mean()) if weights is None else float(np.average(d["speed"], weights=weights))
        self.speed_basis = SplineLogit._basis(d["speed"].to_numpy(float))
        self.xwoba_basis = SplineLogit._basis(d["xwoba"].to_numpy(float))
        self.names = self._names()
        x, y = self.design(d), d["strategic"].to_numpy(float)
        glm = sm.GLM(y, x, family=sm.families.Binomial(), freq_weights=weights)
        kw = dict(cov_type="cluster", cov_kwds={"groups": np.asarray(groups)}) if cov else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # IRLS is Newton's method for a logit (canonical link); statsmodels records its iterations and convergence.
            self.res = glm.fit(method="IRLS", maxiter=config.TEST1_MAX_ITER, tol=config.LOGIT_TOL, **kw)
        self.params = np.asarray(self.res.params)
        self.llf = float(self.res.llf)
        self.n_iter = int(self.res.fit_history["iteration"])
        self.converged = bool(self.res.converged)
        return self

    def wald(self, names) -> dict:
        """Wald test that the named coefficients are all 0, with the fit's covariance (clustered if fit with groups)."""
        from scipy.stats import chi2
        idx = [self.names.index(n) for n in names]
        beta = self.params[idx]
        v = np.asarray(self.res.cov_params())[np.ix_(idx, idx)]
        stat = float(beta @ np.linalg.solve(v, beta))
        return {"terms": list(names), "chi2": stat, "df": len(idx), "p_value": float(chi2.sf(stat, len(idx)))}

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        """P(Strategic) for each row."""
        return 1.0 / (1.0 + np.exp(-(self.design(d) @ self.params)))

    def log_lik(self, d: pd.DataFrame) -> float:
        """Log likelihood of d's alignments (nats, summed over PAs)."""
        p = np.clip(self.predict_proba(d), config.PROB_CLIP, 1 - config.PROB_CLIP)
        y = d["strategic"].to_numpy(float)
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


class AlignmentDraw:
    """The MDP's alignment piece p(Strategic | b_f, b_s, x, base-out, controls) (Test 1, D171-D174).

    Wraps the center model: an AlignmentModel whose belief terms are b = b_s - b0 and d = b_f - b_s (each with x speed),
    at their DerSimonian-Laird centers. Callers pass raw beliefs (shares of PAs) in columns b_f and b_s; this class
    builds b and d. Seasons after the last fitting season use its level (D156).
    """

    def __init__(self, model: "AlignmentModel", b0: float, rho_f: float, rho_s: float, fit_seasons):
        self.model, self.b0, self.rho_f, self.rho_s, self.fit_seasons = model, b0, rho_f, rho_s, tuple(fit_seasons)

    def inputs(self, d: pd.DataFrame) -> pd.DataFrame:
        return d.assign(b=d["b_s"].to_numpy(float) - self.b0, d=d["b_f"].to_numpy(float) - d["b_s"].to_numpy(float))

    def p_strategic(self, d: pd.DataFrame) -> np.ndarray:
        """P(Strategic on the first pitch) for each row. Rows need b_f, b_s, speed (ft/s), xwoba, stand, lineup_slot,
        base_out, inning, score_diff and season."""
        return self.model.predict_proba(self.inputs(d))


def dl_shrink(est, var) -> dict:
    """DerSimonian-Laird random-effects shrinkage of one coefficient's per-season estimates (D171).

    est, var: the seasons' estimates and their (clustered) sampling variances. tau2 is the method-of-moments
    between-season variance, max(0, (Q - (T - 1)) / (sum w - sum w^2 / sum w)) with w = 1 / var and Q the weighted sum
    of squares about the fixed-effect mean. center = the random-effects mean, weights 1 / (var + tau2). Each season is
    pulled toward it: shrunk_t = center + tau2 / (tau2 + var_t) (est_t - center), so with tau2 = 0 all equal center.
    """
    y, v = np.asarray(est, float), np.asarray(var, float)
    w = 1.0 / v
    mu_fe = np.sum(w * y) / np.sum(w)
    q = float(np.sum(w * (y - mu_fe) ** 2))
    tau2 = max(0.0, (q - (len(y) - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    w_re = 1.0 / (v + tau2)
    center = float(np.sum(w_re * y) / np.sum(w_re))
    return {"tau2": float(tau2), "q": q, "center": center, "center_se": float(np.sqrt(1.0 / np.sum(w_re))),
            "shrunk": (center + tau2 / (tau2 + v) * (y - center)).tolist()}


def _categories(d: pd.DataFrame) -> dict:
    """Each control's integer codes and number of levels."""
    inning = np.minimum(d["inning"].to_numpy(int), config.ZONE_INNING_CAP)
    score = np.clip(d["score_diff"].to_numpy(int), -config.ZONE_SCORE_DIFF_CAP, config.ZONE_SCORE_DIFF_CAP)
    cat = {"count": (pd.Categorical(d["count"], COUNTS).codes, len(COUNTS)),
           "p_throws": (pd.Categorical(d["p_throws"], ["R", "L"]).codes, 2),
           "stand": (pd.Categorical(d["stand"], ["R", "L"]).codes, 2),
           "lineup_slot": (d["lineup_slot"].to_numpy(int) - 1, 9),
           "base_out": (pd.Categorical(d["base_out"], BASE_OUT_STATES).codes, len(BASE_OUT_STATES)),
           "inning": (inning - 1, config.ZONE_INNING_CAP),
           "score_diff": (score + config.ZONE_SCORE_DIFF_CAP, 2 * config.ZONE_SCORE_DIFF_CAP + 1)}
    for name, (codes, _) in cat.items():
        if (np.asarray(codes) < 0).any():
            raise ValueError(f"unknown {name} value")
    return cat


class ZoneMix:
    """The zone-mix logit (see the module docstring). Rows need b, xwoba, speed, count, p_throws, stand, lineup_slot,
    base_out, inning, score_diff and (for fitting) batter and zone."""

    # Class-level defaults, so models pickled before D186 (Phase 1's 1.8a fit) load and behave as before.
    extra: tuple = ()
    season: bool = False
    extra_scale: dict = {}
    seasons: tuple = ()

    def __init__(self, seed: int = config.CV_SEED, extra: tuple = (), season: bool = False):
        """extra: further belief columns (D166's gap d), each divided by its training SD like b, no interactions (B5).
        season: add season dummies (D156); a season after the last fitting season uses that season's level."""
        self.seed, self.extra, self.season = seed, tuple(extra), season

    def design(self, d: pd.DataFrame) -> sp.csr_matrix:
        """b (divided by its training SD), any extra belief columns (likewise), the xwOBA and speed spline bases, then one
        indicator per level of each control but the first (the count's first level stands in for the intercept, which
        the logit fits), then season indicators if requested."""
        n, rows = len(d), np.arange(len(d))
        blocks = [sp.csr_matrix((d["b"].to_numpy(float) / self.b_scale).reshape(-1, 1))]
        blocks += [sp.csr_matrix((d[e].to_numpy(float) / self.extra_scale[e]).reshape(-1, 1)) for e in self.extra]
        blocks += [self.xwoba_basis.transform(d["xwoba"].to_numpy(float).reshape(-1, 1)),
                   self.speed_basis.transform(d["speed"].to_numpy(float).reshape(-1, 1))]
        for codes, levels in _categories(d).values():
            blocks.append(sp.csr_matrix((np.ones(n), (rows, np.asarray(codes))), shape=(n, levels))[:, 1:])
        if self.season:
            s = np.minimum(d["season"].to_numpy(int), max(self.seasons))
            codes = pd.Categorical(s, list(self.seasons)).codes
            if (codes < 0).any():
                raise ValueError("unknown season")
            blocks.append(sp.csr_matrix((np.ones(n), (rows, codes)), shape=(n, len(self.seasons)))[:, 1:])
        return sp.hstack(blocks, format="csr")

    def fit(self, d: pd.DataFrame, c: float | None = None):
        """c: use this ridge setting instead of tuning it (the jackknife refits, D186)."""
        y = pd.Categorical(d["zone"], categories=config.ZONES).codes
        if (y < 0).any():
            raise ValueError("unknown zone")
        # b is mostly near 0.01, so a real effect needs a large raw coefficient, which the ridge penalty would shrink.
        # Dividing b by its SD puts its coefficient on the same footing as the others; b_coefficients undoes it.
        self.b_scale = float(d["b"].std())
        self.extra_scale = {e: float(d[e].std()) for e in self.extra}
        self.seasons = tuple(sorted(d["season"].unique())) if self.season else ()
        self.xwoba_basis = SplineLogit._basis(d["xwoba"].to_numpy(float))
        self.speed_basis = SplineLogit._basis(d["speed"].to_numpy(float))
        x = self.design(d)
        self.tuning = []
        if c is None:
            held = inner_holdout(d["batter"].to_numpy(), self.seed)
            for cc in config.ZONE_C_GRID:
                m = self._fit(x[~held], y[~held], cc)
                self.tuning.append({"C": cc, "held_out_log_loss": float(pitch_log_loss(m.predict_proba(x[held]), y[held]).mean()),
                                    "converged": int(np.max(m.n_iter_)) < config.LOGIT_MAX_ITER})
            c = min(self.tuning, key=lambda t: t["held_out_log_loss"])["C"]
        self.c = c
        self.model = self._fit(x, y, self.c)
        self.n_iter = int(np.max(self.model.n_iter_))
        return self

    @staticmethod
    def _fit(x, y, c: float) -> LogisticRegression:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return LogisticRegression(C=c, max_iter=config.LOGIT_MAX_ITER, tol=config.LOGIT_TOL).fit(x, y)

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        """P(Heart, Fringe, Chase, Waste) for each row (config.ZONES order)."""
        return self.model.predict_proba(self.design(d))

    def logits(self, d: pd.DataFrame) -> np.ndarray:
        """Each row's four zone logits (softmax gives predict_proba). They are additive across b, xwOBA, speed,
        count and each control (no interactions, B5), which average_softmax relies on."""
        return self.model.decision_function(self.design(d))

    def b_coefficients(self) -> dict:
        """Each zone's coefficient on b (log-odds per unit of b; sklearn's symmetric multinomial form)."""
        return dict(zip(config.ZONES, self.model.coef_[:, 0] / self.b_scale))

    def extra_coefficients(self, name: str) -> dict:
        """Each zone's coefficient on an extra belief column (log-odds per unit; symmetric multinomial form)."""
        j = 1 + self.extra.index(name)
        return dict(zip(config.ZONES, self.model.coef_[:, j] / self.extra_scale[name]))

    def summary(self) -> dict:
        return {"C": self.c, "C_at_grid_edge": self.c in (min(config.ZONE_C_GRID), max(config.ZONE_C_GRID)),
                "lbfgs_iterations": self.n_iter, "converged": self.n_iter < config.LOGIT_MAX_ITER, "tuning": self.tuning}


def save(model, path) -> None:
    with open(path, "wb") as f:
        pickle.dump(model, f)


def average_softmax(f: np.ndarray, g: np.ndarray, w: np.ndarray) -> np.ndarray:
    """sum_s w_s softmax(f + g_s) for every row of f, exactly. f: (..., K) logits; g: (S, K) logit offsets (one per
    situation); w: (S,) weights summing to 1. With A = exp(f), B = exp(g): softmax(f + g_s)_k = A_k B_sk / (A . B_s),
    so the average is A_k * sum_s (w_s / (A . B_s)) B_sk: two matrix products instead of a loop over situations.
    Each row is shifted by its maximum first, which leaves a softmax unchanged."""
    shape = f.shape
    a = np.exp(f.reshape(-1, shape[-1]) - f.reshape(-1, shape[-1]).max(axis=1, keepdims=True))
    b = np.exp(g - g.max(axis=1, keepdims=True))
    denom = a @ b.T                                             # (rows, S)
    return (a * ((w / denom) @ b)).reshape(shape)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)
