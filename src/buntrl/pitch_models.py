"""Swing-away pitch models (PLAN 1.5; ASK A2, A3; docs/doc.md D081-D082).

A swing-away PA runs pitch by pitch. Given a pitch's attack zone z, the count and the batter's features
x = (sprint speed in ft/s, xwOBA):
  - swing model:  P(swing | z, count, x)
  - result model: P(whiff, foul, in play | z, count, x), for swings
  - take model:   P(ball, called strike, hit-by-pitch | z, count), zone x count cell rates with no x (1.5c)

A3 compares four candidates for the swing and result models, simplest first (CANDIDATES):
  cells       zone x count cell rates with no x, each shrunk toward its zone's rates (empirical Bayes)
  logit       zone and zone x count cell terms, plus smooth (spline) speed and xwOBA terms; ridge-penalized
  logit_zone  the same with its own speed curve and xwOBA curve in each zone
  boosting    gradient-boosted trees on zone, balls, strikes, speed and xwOBA
They are scored by batter-grouped 5-fold cross-validated log loss, and each model takes the simplest candidate
within one standard error of the best (D082). Log loss is -ln P(what happened), in nats per pitch; lower is better.

Every candidate takes a DataFrame with one row per pitch and columns cell (cell_index), balls, strikes,
speed (ft/s), xwoba and batter, and integer class labels y = 0, 1, ...
"""
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from buntrl import config

COUNTS = [f"{b}-{s}" for b in range(config.MAX_BALLS + 1) for s in range(config.MAX_STRIKES + 1)]
N_CELLS = len(config.ZONES) * len(COUNTS)
CANDIDATES = ("cells", "logit", "logit_zone", "boosting")   # simplest first: the order the one-SE rule walks


def swing_away_pitches(seasons) -> pd.DataFrame:
    """D081's fitting pitches for the given seasons: regular season, in the simulator (located, in a PA with a
    first-pitch alignment), in PAs with no bunt attempt. Each has the validation version of its PA's as-of features
    (D055) and MLB's play order (D078). Pitches with no speed are kept here; callers drop them (D082 assumption 2).
    The same selection as scripts/phase1_pitch_models_cv.py; callers check their counts against its data summary."""
    key = ["game_pk", "at_bat_number"]
    filt = [("season", "in", list(seasons))]
    p = pd.read_parquet(config.PITCH_TABLE_FILE, filters=filt,
                        columns=key + ["pitch_number", "season", "group", "batter", "zone", "count", "balls", "strikes",
                                       "action", "result", "bunt_phase", "in_simulator"])
    p = p[(p["group"] == "regular") & p["in_simulator"] & (p["bunt_phase"] == "no_attempt")].copy()
    f = pd.read_parquet(config.BATTER_FEATURES_FILE, filters=filt, columns=key + ["xwoba", "speed"])
    o = pd.read_parquet(config.PA_TABLE_FILE, filters=filt, columns=key + ["play_date", "game_order"])
    for t in (p, f, o):
        for c in key:
            t[c] = t[c].astype("int64")
    p["batter"] = p["batter"].astype("int64")
    p = p.merge(f, on=key, how="left", validate="many_to_one").merge(o, on=key, how="left", validate="many_to_one")
    return p.reset_index(drop=True)


def cell_index(zone, count) -> np.ndarray:
    """Zone x count cell of each pitch: zone index x 12 + count index, so cell // 12 is the zone."""
    zone, count = np.asarray(zone), np.asarray(count)
    if not (np.isin(zone, config.ZONES).all() and np.isin(count, COUNTS).all()):
        raise ValueError("unknown zone or count label")
    z = pd.Categorical(zone, categories=config.ZONES).codes
    c = pd.Categorical(count, categories=COUNTS).codes
    return z.astype(np.int64) * len(COUNTS) + c


def batter_folds(batters, n_folds: int = config.CV_FOLDS, seed: int = config.CV_SEED) -> np.ndarray:
    """Fold of each pitch. Batters are shuffled with the seed and dealt round-robin, so all of a batter's
    pitches share a fold and no batter is in both a training and a test fold."""
    batters = np.asarray(batters)
    order = np.random.default_rng(seed).permutation(np.unique(batters))
    fold_of = pd.Series(np.arange(len(order)) % n_folds, index=order)
    return fold_of.reindex(batters).to_numpy()


def pitch_log_loss(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each pitch's log loss, -ln P(the class that happened), in nats."""
    return -np.log(np.clip(proba[np.arange(len(y)), y], config.PROB_CLIP, 1.0))


def paired_se(diff, batters) -> float:
    """SE of the mean per-pitch difference in log loss between two models, with batters as the independent units.

    The CV estimate is a ratio: the summed difference over all N pitches, divided by N. Its batter-clustered SE is
    sqrt(G / (G - 1) * sum_g (D_g - n_g * dbar)^2) / N, where D_g is batter g's summed difference over his n_g
    pitches and G the number of batters. One batter's pitches aren't independent, so a pitch-level SE would be
    too small.
    """
    g = pd.DataFrame({"b": np.asarray(batters), "d": np.asarray(diff, dtype=float)}).groupby("b")["d"].agg(["sum", "size"])
    n, n_groups = g["size"].sum(), len(g)
    dbar = g["sum"].sum() / n
    return float(np.sqrt(n_groups / (n_groups - 1) * ((g["sum"] - g["size"] * dbar) ** 2).sum()) / n)


def one_se_choice(mean_loss: dict, se_vs_best: dict, order=CANDIDATES) -> str:
    """The simplest candidate whose mean log loss is within ONE_SE_MULTIPLIER SEs of the best (D082).

    se_vs_best[c] is the paired SE of c's difference from the best candidate (0 for the best itself).
    """
    best = min(mean_loss, key=mean_loss.get)
    for c in order:
        if c in mean_loss and mean_loss[c] - mean_loss[best] <= config.ONE_SE_MULTIPLIER * se_vs_best[c]:
            return c
    return best


def dirichlet_strength(counts, prior_means) -> tuple[float, bool]:
    """Prior strength k that maximizes the Dirichlet-multinomial marginal likelihood of the cell counts.

    Model: each cell's true rates ~ Dirichlet(k x its parent's rates). counts is (cells, classes); prior_means
    gives each cell's parent rates. A large k means cells barely differ from their parent. Returns k and whether it
    sits at a search bound (EB_LOG_K_BOUNDS, on log k).

    A parent rate of 0 marks a class that never happened anywhere in that parent, such as a hit-by-pitch on a Heart
    take (D102). It is treated as impossible: the class drops out of those cells' likelihood, and the posterior rate
    (n + k x 0) / (N + k) stays exactly 0.
    """
    counts, prior_means = np.asarray(counts, float), np.asarray(prior_means, float)
    if (prior_means < 0).any() or (counts[prior_means == 0] > 0).any():
        raise ValueError("a parent rate is 0 for a class its cells contain")
    n = counts.sum(axis=1)
    possible = prior_means > 0

    def neg_log_ml(log_k):
        k = np.exp(log_k)
        a = np.where(possible, k * prior_means, 1.0)     # placeholder 1.0 where impossible; masked below
        terms = np.where(possible, gammaln(a + counts) - gammaln(a), 0.0)
        return -(gammaln(k) - gammaln(k + n) + terms.sum(axis=1)).sum()

    lo, hi = config.EB_LOG_K_BOUNDS
    r = minimize_scalar(neg_log_ml, bounds=(lo, hi), method="bounded")
    return float(np.exp(r.x)), bool(min(r.x - lo, hi - r.x) < 1e-3)


def shrink(counts: np.ndarray, parent_rates: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Posterior mean rates (n + k m) / (N + k) of each row of counts (rows, classes) toward its parent rates m,
    with k by maximum marginal likelihood (dirichlet_strength). Returns the rates, k and whether k hit a bound."""
    k, at_bound = dirichlet_strength(counts, parent_rates)
    return (counts + k * parent_rates) / (counts.sum(axis=1, keepdims=True) + k), k, at_bound


def nested_rates(counts: np.ndarray, group_of_row) -> dict:
    """Two-level shrinkage (B2): each group's pooled rates shrunk toward the league's, then each row toward its
    group's. counts is (rows, classes); group_of_row gives each row's group index. A class the league never saw
    gets exactly 0 everywhere (dirichlet_strength). Returns the row rates, group rates, league rates and both k."""
    counts = np.asarray(counts, float)
    group_of_row = np.asarray(group_of_row, int)
    league = counts.sum(axis=0) / counts.sum()
    by_group = np.vstack([counts[group_of_row == g].sum(axis=0) for g in range(group_of_row.max() + 1)])
    group_rates, k_group, group_at_bound = shrink(by_group, np.tile(league, (len(by_group), 1)))
    rates, k_row, row_at_bound = shrink(counts, group_rates[group_of_row])
    return {"rates": rates, "group_rates": group_rates, "league": league, "k_group": k_group,
            "k_group_at_bound": group_at_bound, "k_row": k_row, "k_row_at_bound": row_at_bound}


def chain_rates(counts: np.ndarray, parents: list, allowed=None) -> dict:
    """Shrinkage down a chain of levels (B2): the top level toward the league, then each level toward its parent.

    counts: (cells, classes). parents: index arrays, parents[0][cell] = the cell's level-1 row, parents[1][level-1
    row] = its level-2 row, and so on; the last level shrinks toward the league. allowed (cells, classes), optional:
    classes impossible in a cell get 0 there, its parent's rates being renormalized over the allowed ones before
    the last shrink. Returns the cell rates, every level's rates (top first) and each level's k and bound flag."""
    counts = np.asarray(counts, float)
    level_counts, maps = [counts], []
    for p in parents:
        p = np.asarray(p, int)
        up = np.vstack([level_counts[-1][p == r].sum(axis=0) for r in range(p.max() + 1)])
        level_counts.append(up)
        maps.append(p)
    league = counts.sum(axis=0) / counts.sum()
    rates, out = np.tile(league, (len(level_counts[-1]), 1)), {"league": league, "levels": [], "k": [], "k_at_bound": []}
    for depth in range(len(level_counts) - 1, -1, -1):
        parent = rates if depth == len(level_counts) - 1 else rates[maps[depth]]
        if depth == 0 and allowed is not None:
            parent = np.where(allowed, parent, 0.0)
            parent = parent / parent.sum(axis=1, keepdims=True)
        rates, k, at_bound = shrink(level_counts[depth], parent)
        out["levels"].append(rates)
        out["k"].append(k)
        out["k_at_bound"].append(at_bound)
    out["rates"] = rates
    return out


class CellRates:
    """Candidate 'cells': each zone x count cell's class rates, shrunk toward its zone's pooled rates.

    Posterior mean (n_cj + k m_zj) / (n_c + k), with the strength k fitted by maximum marginal likelihood: the same
    empirical Bayes idea as 1.2 and A6. A large cell keeps its own rates; a sparse one (3 swings at 3-0 in Waste)
    leans on its zone. No batter features.
    """

    def __init__(self, n_classes: int):
        self.n_classes = n_classes

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        """Count classes per cell, fit the shrinkage strength k, and store each cell's shrunk rates."""
        counts = np.zeros((N_CELLS, self.n_classes))
        np.add.at(counts, (d["cell"].to_numpy(), y), 1)
        zone = np.arange(N_CELLS) // len(COUNTS)
        by_zone = np.vstack([counts[zone == z].sum(axis=0) for z in range(len(config.ZONES))])
        parent = (by_zone / by_zone.sum(axis=1, keepdims=True))[zone]
        self.k, self.k_at_bound = dirichlet_strength(counts, parent)
        self.counts = counts
        self.rates = (counts + self.k * parent) / (counts.sum(axis=1, keepdims=True) + self.k)
        return self

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        """Each pitch's class probabilities: its cell's shrunk rates, (pitches, classes)."""
        return self.rates[d["cell"].to_numpy()]

    def summary(self) -> dict:
        """The fitted strength k and whether it hit a search bound."""
        return {"prior_strength_k": round(self.k, 2), "k_at_search_bound": self.k_at_bound}


def inner_holdout(batters: np.ndarray, seed: int) -> np.ndarray:
    """True for the pitches of a random INNER_VALID_SHARE of the batters. A candidate's settings are tuned on this
    inner hold-out inside a training fold, so the outer test fold never informs them (D082 assumption 5)."""
    u = np.unique(batters)
    rng = np.random.default_rng(seed)
    return np.isin(batters, rng.choice(u, size=int(round(len(u) * config.INNER_VALID_SHARE)), replace=False))


class SplineLogit:
    """Candidates 'logit' (by_zone=False) and 'logit_zone' (by_zone=True).

    Columns: one indicator per zone and one per zone x count cell (no separate intercept), then cubic B-spline bases
    of speed and xwOBA with knots at quantiles of the training data. With by_zone, each zone gets its own speed and
    xwOBA curves, which is the same as adding zone x speed and zone x xwOBA terms. One basis per spline is dropped
    (the full set sums to 1). Beyond the training range the curves stay flat, so a batter faster or slower than
    anyone in training doesn't get an extrapolated extreme.

    A ridge penalty (half the sum of squared coefficients, against C x the summed log loss) keeps every estimate
    finite. It matters only where data are thin: a cell's own column is pulled toward 0, so a sparse cell (3 swings
    at 3-0 in Waste) leans on its zone's column, the same idea as the cells candidate's shrinkage (D082 assumption 4).
    Without it, a cell missing a class drives that class's probability to 0 and the fit doesn't converge (seen in
    the 1.5a trial run). C comes from LOGIT_C_GRID, chosen on an inner hold-out of batters like boosting's settings.
    """

    def __init__(self, by_zone: bool, seed: int):
        self.by_zone, self.seed = by_zone, seed

    @staticmethod
    def _basis(v: np.ndarray) -> SplineTransformer:
        return SplineTransformer(n_knots=config.SPLINE_N_KNOTS, degree=config.SPLINE_DEGREE, knots="quantile",
                                 extrapolation="constant", include_bias=False, sparse_output=True).fit(v.reshape(-1, 1))

    def design(self, d: pd.DataFrame) -> sp.csr_matrix:
        """Sparse design matrix (pitches, columns): zone and cell indicators, then the speed and xwOBA spline bases
        (one copy per zone with by_zone). Needs the bases fitted in fit()."""
        cell = d["cell"].to_numpy()
        zone = cell // len(COUNTS)
        n, rows, ones = len(cell), np.arange(len(cell)), np.ones(len(cell))
        zones = sp.csr_matrix((ones, (rows, zone)), shape=(n, len(config.ZONES)))
        cells = sp.csr_matrix((ones, (rows, cell)), shape=(n, N_CELLS))
        curves = sp.hstack([self.speed_basis.transform(d["speed"].to_numpy(float).reshape(-1, 1)),
                            self.xwoba_basis.transform(d["xwoba"].to_numpy(float).reshape(-1, 1))], format="csr")
        if not self.by_zone:
            return sp.hstack([zones, cells, curves], format="csr")
        return sp.hstack([zones, cells] + [sp.diags((zone == z).astype(float)) @ curves for z in range(len(config.ZONES))],
                         format="csr")

    @staticmethod
    def _fit(x, y, c: float) -> LogisticRegression:
        """One ridge-penalized multinomial logit at penalty setting C (smaller C = stronger penalty)."""
        with warnings.catch_warnings():
            # Convergence is recorded in summary() instead of printed.
            warnings.simplefilter("ignore", ConvergenceWarning)
            return LogisticRegression(C=c, fit_intercept=False, max_iter=config.LOGIT_MAX_ITER, tol=config.LOGIT_TOL).fit(x, y)

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        """Fit the spline knots, pick C from LOGIT_C_GRID on the inner hold-out, then refit on all of d."""
        self.speed_basis = self._basis(d["speed"].to_numpy(float))
        self.xwoba_basis = self._basis(d["xwoba"].to_numpy(float))
        x = self.design(d)
        held = inner_holdout(d["batter"].to_numpy(), self.seed)
        self.tuning = []
        for c in config.LOGIT_C_GRID:
            m = self._fit(x[~held], y[~held], c)
            self.tuning.append({"C": c, "held_out_log_loss": round(float(pitch_log_loss(m.predict_proba(x[held]), y[held]).mean()), 6),
                                "converged": int(np.max(m.n_iter_)) < config.LOGIT_MAX_ITER})
        self.c = min(self.tuning, key=lambda t: t["held_out_log_loss"])["C"]
        self.model = self._fit(x, y, self.c)
        self.n_columns = x.shape[1]
        self.n_iter = int(np.max(self.model.n_iter_))
        return self

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.design(d))

    def summary(self) -> dict:
        return {"columns": self.n_columns, "C": self.c, "C_at_grid_edge": self.c in (min(config.LOGIT_C_GRID), max(config.LOGIT_C_GRID)),
                "lbfgs_iterations": self.n_iter, "converged": self.n_iter < config.LOGIT_MAX_ITER, "tuning": self.tuning}


class Boosting:
    """Candidate 'boosting': gradient-boosted trees (HistGradientBoostingClassifier) on zone (categorical),
    balls, strikes, speed and xwOBA.

    Leaves and the number of trees are tuned inside the training data: a share of its batters is held out, each
    leaf setting is grown to HGB_MAX_ITER trees, and the (leaves, trees) with the lowest held-out log loss is then
    refitted on all the training data. The outer test fold never informs the choice (D082 assumption 5).
    """

    categorical = [0]   # columns of features() that are categories (zone)
    leaf_grid = config.HGB_LEAF_GRID   # leaf settings the grid search tries

    def __init__(self, seed: int):
        self.seed = seed

    @staticmethod
    def features(d: pd.DataFrame) -> np.ndarray:
        return np.column_stack([d["cell"].to_numpy() // len(COUNTS), d["balls"], d["strikes"], d["speed"],
                                d["xwoba"]]).astype(float)

    def adjust(self, proba: np.ndarray, d: pd.DataFrame) -> np.ndarray:
        """Hook for a subclass to change predicted probabilities (bip_models masks impossible classes); here none."""
        return proba

    def _model(self, leaves: int, trees: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(learning_rate=config.HGB_LEARNING_RATE, max_iter=trees,
                                              max_leaf_nodes=leaves, early_stopping=False,
                                              categorical_features=self.categorical, random_state=self.seed)

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        """Pick (leaves, trees) on the inner hold-out, then refit with them on all of d."""
        x = self.features(d)
        held = inner_holdout(d["batter"].to_numpy(), self.seed)
        d_held = d[held]
        self.tuning = []
        for leaves in self.leaf_grid:
            m = self._model(leaves, config.HGB_MAX_ITER).fit(x[~held], y[~held])
            losses = [pitch_log_loss(self.adjust(p, d_held), y[held]).mean() for p in m.staged_predict_proba(x[held])]
            i = int(np.argmin(losses))
            self.tuning.append({"leaves": leaves, "trees": i + 1, "held_out_log_loss": round(float(losses[i]), 6)})
        best = min(self.tuning, key=lambda t: t["held_out_log_loss"])
        self.leaves, self.trees = best["leaves"], best["trees"]
        self.model = self._model(self.leaves, self.trees).fit(x, y)
        return self

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        return self.adjust(self.model.predict_proba(self.features(d)), d)

    def summary(self) -> dict:
        return {"leaves": self.leaves, "trees": self.trees, "trees_at_cap": self.trees == config.HGB_MAX_ITER,
                "leaves_at_grid_edge": self.leaves in (min(self.leaf_grid), max(self.leaf_grid)),
                "tuning": self.tuning}


def make_candidate(name: str, n_classes: int, seed: int):
    """An unfitted model for one of CANDIDATES, by name."""
    if name == "cells":
        return CellRates(n_classes)
    if name in ("logit", "logit_zone"):
        return SplineLogit(by_zone=name == "logit_zone", seed=seed)
    if name == "boosting":
        return Boosting(seed)
    raise ValueError(f"unknown candidate {name}")


def cross_validate(d: pd.DataFrame, y: np.ndarray, n_classes: int, candidates=CANDIDATES, log=print,
                   make=make_candidate):
    """Out-of-fold class probabilities of each candidate, and a record of every fit.

    d also needs a fold column (batter_folds). Each candidate is fitted on the other folds and predicts the
    held-out fold, so every pitch gets a prediction from a model that never saw its batter. make(name, n_classes,
    seed) builds an unfitted candidate (bip_models.make_candidate for balls in play).
    """
    oof = {c: np.full((len(d), n_classes), np.nan) for c in candidates}
    fits = []
    for k in sorted(d["fold"].unique()):
        test = (d["fold"] == k).to_numpy()
        for c in candidates:
            t0 = time.perf_counter()
            m = make(c, n_classes, config.CV_SEED + int(k)).fit(d[~test], y[~test])
            oof[c][test] = m.predict_proba(d[test])
            fits.append({"fold": int(k), "candidate": c, "seconds": round(time.perf_counter() - t0, 1), **m.summary()})
            log(f"fold {k} {c}: {fits[-1]['seconds']} s, held-out log loss {pitch_log_loss(oof[c][test], y[test]).mean():.5f}")
    return oof, fits


def compare(oof: dict, y: np.ndarray, batters, order=CANDIDATES) -> dict:
    """Mean out-of-fold log loss of each candidate, its gap to the best with a batter-paired SE, and the one-SE choice."""
    loss = {c: pitch_log_loss(p, y) for c, p in oof.items()}
    mean = {c: float(v.mean()) for c, v in loss.items()}
    best = min(mean, key=mean.get)
    se = {c: 0.0 if c == best else paired_se(loss[c] - loss[best], batters) for c in loss}
    return {"mean_log_loss": {c: round(v, 6) for c, v in mean.items()}, "best": best,
            "gap_to_best": {c: round(mean[c] - mean[best], 6) for c in mean},
            "se_of_gap": {c: round(v, 6) for c, v in se.items()},
            "choice": one_se_choice(mean, se, order)}


def grid_end_fits(fits: list) -> list:
    """Fits whose tuned setting (C for the logits, leaves for boosting) is at an end of the grid it searched.

    Each comes with the inner hold-out log loss it gained over the neighboring grid value. A gain near 0 means the
    loss curve was flat at that end; a larger gain means it was still falling, so a value past the end might do
    better (D085). The grid is read from the fit's own tuning record, so this works on any run's fits.
    """
    out = []
    for f in fits:
        if f["candidate"] in ("logit", "logit_zone"):
            key = "C"
        elif f["candidate"] == "boosting":
            key = "leaves"
        else:
            continue
        grid = sorted(f["tuning"], key=lambda t: t[key])
        values = [t[key] for t in grid]
        i = values.index(f[key])
        if len(values) < 2 or i not in (0, len(values) - 1):
            continue
        neighbor = grid[1] if i == 0 else grid[-2]
        out.append({"fold": f["fold"], "candidate": f["candidate"], key: f[key], "end": "low" if i == 0 else "high",
                    "neighbor": neighbor[key],
                    "gain_over_neighbor": round(neighbor["held_out_log_loss"] - grid[i]["held_out_log_loss"], 6)})
    return out


def _setting(fit: dict) -> dict:
    """The tuned setting a fit chose: the prior strength k for cells, C for the logits, (leaves, trees) for boosting."""
    if fit["candidate"] == "cells":
        return {"k": fit["prior_strength_k"]}
    if fit["candidate"] == "boosting":
        return {"leaves": fit["leaves"], "trees": fit["trees"]}
    return {"C": fit["C"]}


def compare_runs(first: dict, second: dict) -> dict:
    """Fit by fit, a second CV run against a first one, both in the layout the CV script writes (D087).

    Folds, seeds and inner hold-outs are fixed, so a fit that chooses the same setting in both runs should score
    the same held-out log loss, and only fits that move to a new setting should change. Per model: each fit's
    setting and held-out log loss in both runs, how many fits kept their setting, the largest loss change among
    those (expected 0), the change in each candidate's mean log loss, and both runs' choices.
    """
    out = {}
    for m, run2 in second["models"].items():
        run1 = first["models"][m]
        by1 = {c: {str(k): v for k, v in f.items()} for c, f in run1["by_fold"].items()}
        by2 = {c: {str(k): v for k, v in f.items()} for c, f in run2["by_fold"].items()}
        fits1 = {(int(f["fold"]), f["candidate"]): f for f in run1["fits"]}
        rows = []
        for f2 in run2["fits"]:
            fold, cand = int(f2["fold"]), f2["candidate"]
            s1, s2 = _setting(fits1[(fold, cand)]), _setting(f2)
            l1, l2 = by1[cand][str(fold)], by2[cand][str(fold)]
            rows.append({"fold": fold, "candidate": cand, "first_setting": s1, "second_setting": s2,
                         "same_setting": s1 == s2, "first_loss": l1, "second_loss": l2, "loss_change": round(l2 - l1, 6)})
        same = [r for r in rows if r["same_setting"]]
        out[m] = {"same_setting_fits": len(same), "changed_setting_fits": len(rows) - len(same),
                  "largest_abs_loss_change_same_setting": max((abs(r["loss_change"]) for r in same), default=0.0),
                  "mean_log_loss_change": {c: round(run2["mean_log_loss"][c] - run1["mean_log_loss"][c], 6)
                                           for c in run2["mean_log_loss"]},
                  "choice": {"first": run1["choice"], "second": run2["choice"]},
                  "fits": rows}
    return out
