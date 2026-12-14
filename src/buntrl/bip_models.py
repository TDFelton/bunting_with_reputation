"""Swing-away ball-in-play outcome models compared in 1.6b, and the chosen one saved for the simulator (PLAN 1.6;
docs/doc.md D113, D115, D119).

P(class | zone, f, base-out, speed, xwOBA) over D110's 8 classes, simplest first (CANDIDATES):
  cells   zone x alignment x base-out cell rates with no batter features. Shrinkage is hierarchical (B2): each
          base-out x alignment parent is shrunk toward its base-out's rates, and each cell toward its parent, each
          strength fitted by maximum marginal likelihood (pitch_models.dirichlet_strength).
  logit   a ridge-penalized multinomial logit with base-out, zone and alignment indicators and smooth (spline) speed
          and xwOBA terms; C tuned on an inner hold-out of batters, as pitch_models.SplineLogit.
  logit_inter  logit plus zone x xwOBA and alignment x speed terms (D115)
  boosting     gradient-boosted trees, leaves and trees grid-searched on an inner hold-out (pitch_models.Boosting)
A class never seen in a base-out state in the training data is impossible there in every candidate: its rate is
exactly 0 and the others are rescaled (D113, as D102). Rows need the columns 'base_out_bip', 'zone', 'alignment',
'speed', 'xwoba' and 'batter'. Units: probabilities.
"""
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp

from buntrl import config
from buntrl.data import BASE_OUT_STATES
from buntrl.pitch_models import Boosting, SplineLogit, inner_holdout, pitch_log_loss, shrink

CANDIDATES = ("cells", "logit", "logit_inter", "boosting")   # simplest first: the order the one-SE rule walks (D115)
ALIGNMENTS = ("Normal", "Strategic")
N_STATES, N_ALIGN, N_ZONES = len(BASE_OUT_STATES), len(ALIGNMENTS), len(config.ZONES)
N_PARENTS = N_STATES * N_ALIGN
N_CELLS = N_PARENTS * N_ZONES


def indices(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each row's base-out state, base-out x alignment parent and cell index (parent x zones + zone)."""
    # .codes are int8; widen them so parent x zones can't overflow.
    state = pd.Categorical(d["base_out_bip"], categories=BASE_OUT_STATES).codes.astype(np.int64)
    align = pd.Categorical(d["alignment"], categories=ALIGNMENTS).codes.astype(np.int64)
    zone = pd.Categorical(d["zone"], categories=config.ZONES).codes.astype(np.int64)
    if min(state.min(), align.min(), zone.min()) < 0:
        raise ValueError("unknown base-out state, alignment or zone")
    parent = state * N_ALIGN + align
    return state, parent, parent * N_ZONES + zone


def possible_classes(state: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """(states, classes): True where the class happened at least once in that base-out state."""
    seen = np.zeros((N_STATES, n_classes), bool)
    seen[state, y] = True
    if not seen.any(axis=1).all():
        raise ValueError("a base-out state has no balls in play in the training data")
    return seen


def mask(proba: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Zero the classes a row's state doesn't allow and rescale the rest to sum to 1. Allowed classes are floored at
    PROB_CLIP first: an overfit model can put all its mass on an impossible class (boosting gave a sac fly with the
    bases empty probability 1.0, D116), which would otherwise leave 0 / 0."""
    p = np.where(allowed, np.maximum(proba, config.PROB_CLIP), 0.0)
    return p / p.sum(axis=1, keepdims=True)


class BipCells:
    """Candidate 'cells' (see the module docstring)."""

    def __init__(self, n_classes: int):
        self.n_classes = n_classes

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        state, parent, cell = indices(d)
        self.allowed = possible_classes(state, y, self.n_classes)
        by_state = np.zeros((N_STATES, self.n_classes))
        np.add.at(by_state, (state, y), 1)
        state_rates = by_state / by_state.sum(axis=1, keepdims=True)    # zero exactly where a class is impossible
        by_parent = np.zeros((N_PARENTS, self.n_classes))
        np.add.at(by_parent, (parent, y), 1)
        parent_rates, self.k_parent, self.k_parent_at_bound = shrink(by_parent, state_rates[np.arange(N_PARENTS) // N_ALIGN])
        counts = np.zeros((N_CELLS, self.n_classes))
        np.add.at(counts, (cell, y), 1)
        self.rates, self.k_cell, self.k_cell_at_bound = shrink(counts, parent_rates[np.arange(N_CELLS) // N_ZONES])
        return self

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        state, _, cell = indices(d)
        return mask(self.rates[cell], self.allowed[state])     # rates already 0 where impossible; mask is a no-op

    def summary(self) -> dict:
        return {"k_parent": round(self.k_parent, 2), "k_parent_at_search_bound": self.k_parent_at_bound,
                "k_cell": round(self.k_cell, 2), "k_cell_at_search_bound": self.k_cell_at_bound}


class BipLogit:
    """Candidates 'logit' (interactions=False) and 'logit_inter' (interactions=True); see the module docstring.
    The splines and ridge penalty work as in SplineLogit."""

    def __init__(self, n_classes: int, seed: int, interactions: bool = False):
        self.n_classes, self.seed, self.interactions = n_classes, seed, interactions

    def design(self, d: pd.DataFrame) -> sp.csr_matrix:
        """Base-out indicators (24, standing in for the intercept), zone indicators but the first (3), a Strategic
        indicator (1), then the speed and xwOBA spline bases. With interactions, xwOBA gets one curve per zone
        (zone x xwOBA) and speed gets an extra curve under Strategic (alignment x speed)."""
        state, parent, cell = indices(d)
        n, rows, ones = len(d), np.arange(len(d)), np.ones(len(d))
        zone, is_strategic = cell % N_ZONES, (parent % N_ALIGN).astype(float)
        states = sp.csr_matrix((ones, (rows, state)), shape=(n, N_STATES))
        zones = sp.csr_matrix((ones, (rows, zone)), shape=(n, N_ZONES))[:, 1:]
        strategic = sp.csr_matrix(is_strategic.reshape(-1, 1))
        speed = self.speed_basis.transform(d["speed"].to_numpy(float).reshape(-1, 1))
        xwoba = self.xwoba_basis.transform(d["xwoba"].to_numpy(float).reshape(-1, 1))
        if not self.interactions:
            return sp.hstack([states, zones, strategic, speed, xwoba], format="csr")
        by_zone = [sp.diags((zone == z).astype(float)) @ xwoba for z in range(N_ZONES)]
        return sp.hstack([states, zones, strategic, speed, sp.diags(is_strategic) @ speed] + by_zone, format="csr")

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        state, _, _ = indices(d)
        self.allowed = possible_classes(state, y, self.n_classes)
        if not self.allowed.any(axis=0).all():     # the logit's columns of probabilities would not line up
            raise ValueError("a class is missing from the training data")
        self.speed_basis = SplineLogit._basis(d["speed"].to_numpy(float))
        self.xwoba_basis = SplineLogit._basis(d["xwoba"].to_numpy(float))
        x = self.design(d)
        held = inner_holdout(d["batter"].to_numpy(), self.seed)
        self.tuning = []
        for c in config.LOGIT_C_GRID:
            m = SplineLogit._fit(x[~held], y[~held], c)
            p = mask(m.predict_proba(x[held]), self.allowed[state[held]])
            self.tuning.append({"C": c, "held_out_log_loss": round(float(pitch_log_loss(p, y[held]).mean()), 6),
                                "converged": int(np.max(m.n_iter_)) < config.LOGIT_MAX_ITER})
        self.c = min(self.tuning, key=lambda t: t["held_out_log_loss"])["C"]
        self.model = SplineLogit._fit(x, y, self.c)
        self.n_columns, self.n_iter = x.shape[1], int(np.max(self.model.n_iter_))
        return self

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        state, _, _ = indices(d)
        return mask(self.model.predict_proba(self.design(d)), self.allowed[state])

    def summary(self) -> dict:
        return {"columns": self.n_columns, "C": self.c,
                "C_at_grid_edge": self.c in (min(config.LOGIT_C_GRID), max(config.LOGIT_C_GRID)),
                "lbfgs_iterations": self.n_iter, "converged": self.n_iter < config.LOGIT_MAX_ITER, "tuning": self.tuning}


class BipBoosting(Boosting):
    """Candidate 'boosting': pitch_models.Boosting's grid search over leaves and trees (inner hold-out of batters),
    on base-out state and zone (categorical), a Strategic indicator, speed and xwOBA. Impossible classes are masked
    while tuning and when predicting."""

    categorical = [0, 1]
    leaf_grid = config.BIP_HGB_LEAF_GRID   # wider at the low end than 1.5a's (D117)

    def __init__(self, n_classes: int, seed: int):
        super().__init__(seed)
        self.n_classes = n_classes

    @staticmethod
    def features(d: pd.DataFrame) -> np.ndarray:
        state, parent, cell = indices(d)
        return np.column_stack([state, cell % N_ZONES, parent % N_ALIGN, d["speed"], d["xwoba"]]).astype(float)

    def adjust(self, proba: np.ndarray, d: pd.DataFrame) -> np.ndarray:
        return mask(proba, self.allowed[indices(d)[0]])

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        self.allowed = possible_classes(indices(d)[0], y, self.n_classes)
        if not self.allowed.any(axis=0).all():
            raise ValueError("a class is missing from the training data")
        return super().fit(d, y)


def make_candidate(name: str, n_classes: int, seed: int):
    """An unfitted model for one of CANDIDATES, by name (the `make` argument of pitch_models.cross_validate)."""
    if name == "cells":
        return BipCells(n_classes)
    if name in ("logit", "logit_inter"):
        return BipLogit(n_classes, seed, interactions=name == "logit_inter")
    if name == "boosting":
        return BipBoosting(n_classes, seed)
    raise ValueError(f"unknown candidate {name}")


def save_model(model: BipLogit, path=config.BIP_MODEL_FILE) -> None:
    """Save the fitted ball-in-play model (1.6e) for the simulator."""
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path=config.BIP_MODEL_FILE) -> BipLogit:
    """The fitted ball-in-play model (D119): call predict_proba on rows with base_out_bip, zone, alignment, speed
    and xwoba to get P(class) in bip.BIP_CLASSES order. Written by scripts/phase1_bip_model.py."""
    with open(path, "rb") as f:
        return pickle.load(f)
