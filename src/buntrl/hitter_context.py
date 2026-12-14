"""Power and lineup context in the PA simulator (Thomas, 2026-12-03; docs/doc.md D250, D254, D255).

Power: the ball-in-play class model gets a spline of the hitter's as-of barrel rate (PowerBip).
Lineup: the run value of a base-out state depends on who bats next. A hitter's RE24 table is the league's plus, per state,
slope x (mean xwOBA of the 3 hitters behind him - league mean) (lineup_re24). Runs are measured against that table, so for any
one hitter it shifts the swing and bunt rewards only through where the PA ends.
Both are fixed within a hitter's MDP. SimModels.for_hitter puts them in place; everything downstream (exact chains, the
pitch-by-pitch simulator, the learners' environment) then reads the hitter's own ball-in-play model and run values.
"""
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp

from buntrl import config
from buntrl.bip_models import BipLogit, indices, possible_classes
from buntrl.pitch_models import SplineLogit


class PowerBip(BipLogit):
    """BipLogit plus a spline per extra feature column, with a fixed penalty C (the main fit's, D124)."""

    def __init__(self, n_classes: int, extra: tuple, c: float = 1.0):
        super().__init__(n_classes, config.CV_SEED)
        self.extra, self.c = tuple(extra), c

    def design(self, d: pd.DataFrame) -> sp.csr_matrix:
        x = super().design(d)
        if not self.extra:
            return x
        return sp.hstack([x] + [self.bases[c].transform(d[c].to_numpy(float).reshape(-1, 1)) for c in self.extra], format="csr")

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        self.allowed = possible_classes(indices(d)[0], y, self.n_classes)
        self.speed_basis, self.xwoba_basis = (SplineLogit._basis(d[c].to_numpy(float)) for c in ("speed", "xwoba"))
        self.bases = {c: SplineLogit._basis(d[c].to_numpy(float)) for c in self.extra}
        self.model = SplineLogit._fit(self.design(d), y, self.c)
        self.n_iter = int(np.max(self.model.n_iter_))
        return self


class HitterBip:
    """The power model with one hitter's barrel rate filled in: callers pass the same columns as before."""

    def __init__(self, model: PowerBip, barrel: float):
        self.model, self.barrel = model, float(barrel)

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(d.assign(barrel=self.barrel))


def load_pieces() -> dict:
    """The fitted pieces (scripts/phase3_power_lineup.py --save): bip (PowerBip), slope (runs per 1.000 of xwOBA, by base-out
    state), mean (league mean xwOBA of three consecutive hitters), barrel and lineup (per batter), barrel_mu (league barrel rate)."""
    with open(config.POWER_LINEUP_PKL, "rb") as f:
        return pickle.load(f)


def add_columns(hitters: pd.DataFrame, pieces: dict) -> pd.DataFrame:
    """Each hitter's barrel rate (the league's if he has no earlier ball in play) and the mean xwOBA of the 3 hitters behind him."""
    return hitters.assign(barrel=hitters["batter"].map(pieces["barrel"]).fillna(pieces["barrel_mu"]).to_numpy(float),
                          lineup_xwoba=hitters["batter"].map(pieces["lineup"]).fillna(pieces["mean"]).to_numpy(float))


def lineup_re24(re24: pd.Series, pieces: dict, lineup_xwoba: float) -> pd.Series:
    """The league RE24 table (runs) moved to this hitter's lineup."""
    return re24 + pieces["slope"].reindex(re24.index) * (lineup_xwoba - pieces["mean"])
