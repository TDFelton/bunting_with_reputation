"""Swing-away pitch probabilities for the PA simulator (PLAN 1.5; docs/doc.md D101-D107).

For one pitch in a zone x count cell (pitch_models.cell_index: zone x 12 + count):
  P(swing)                             swing model: cell rates moved by the batter's by-zone shift
                                       (log-odds of swinging against taking)
  take  -> P(ball, called strike, HBP) take model: cell rates, no batter term (D082, D102); Heart HBP is exactly 0
  swing -> P(whiff, foul, in play)     result model: cell rates moved by the batter's by-zone shifts
                                       (log-odds of a whiff, and of a foul, against a ball in play)
Shift parameter d moves class d % J in zone d // J (batter_shifts.design), J = classes - 1.
This module reads the tables 1.5c-1 to 1.5c-3 wrote and copies nothing (D107 Q7). Units: probabilities; shifts in
log-odds.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from buntrl import config
from buntrl.batter_shifts import base_logits, design, log_probs, shifts
from buntrl.pitch_models import COUNTS, N_CELLS

CLASSES = {"swing": ("swing", "take"), "result": tuple(config.SWING_RESULT_CLASSES)}   # reference class last
TAKE_CLASSES = tuple(config.TAKE_RESULT_CLASSES)


def param_names(model: str, target: str) -> list[str]:
    """Column names of a model's shift parameters in batter_shifts_2026.parquet, in parameter order."""
    classes = CLASSES[model]
    j = len(classes) - 1
    return [f"{model}_{target}_{config.ZONES[d // j]}_{classes[d % j]}" for d in range(len(config.ZONES) * j)]


def _design(model: str) -> np.ndarray:
    return design(np.arange(N_CELLS) // len(COUNTS), len(config.ZONES), len(CLASSES[model]) - 1)


def _rates(table: pd.DataFrame, classes) -> np.ndarray:
    """A cell table's rates (cells x classes) in cell order, after checking the rows are in that order."""
    assert table["zone"].tolist() == list(np.repeat(config.ZONES, len(COUNTS)))
    assert table["count"].tolist() == COUNTS * len(config.ZONES)
    return table[[f"p_{c}" for c in classes]].to_numpy(float)


@dataclass(frozen=True)
class SwingAwayModel:
    swing_rates: np.ndarray    # (cells, 2): swing, take
    result_rates: np.ndarray   # (cells, 3): whiff, foul, in play
    take_rates: np.ndarray     # (cells, 3): ball, called strike, hit-by-pitch

    def probs(self, theta_swing, theta_result) -> dict:
        """Shifts theta_swing (..., 4) and theta_result (..., 8) -> P(swing) (..., cells), P(take result)
        (cells, 3) and P(swing result) (..., cells, 3). Zero shifts give the cell tables."""
        p_swing = np.exp(log_probs(base_logits(self.swing_rates), shifts(_design("swing"), np.asarray(theta_swing, float))))
        p_result = np.exp(log_probs(base_logits(self.result_rates), shifts(_design("result"), np.asarray(theta_result, float))))
        return {"swing": p_swing[..., 0], "take": self.take_rates, "result": p_result}


def load() -> SwingAwayModel:
    """The 2023-2025 cell tables (1.5c-1, 1.5c-2)."""
    cells = pd.read_csv(config.SHIFT_MODELS_CELL_RATES_FILE)
    return SwingAwayModel(swing_rates=_rates(cells[cells["model"] == "swing"].reset_index(drop=True), CLASSES["swing"]),
                          result_rates=_rates(cells[cells["model"] == "result"].reset_index(drop=True), CLASSES["result"]),
                          take_rates=_rates(pd.read_csv(config.TAKE_MODEL_RATES_FILE), TAKE_CLASSES))


def batter_thetas(target: str = "similar") -> dict[str, pd.DataFrame]:
    """Each 2023-2025 hitter's posterior shifts (batter x parameter), per model (1.5c-2)."""
    est = pd.read_csv(config.SHIFT_MODELS_ESTIMATES_FILE)
    est = est[est["target"] == target]
    return {m: est[est["model"] == m].pivot(index="batter", columns="param", values="shift") for m in CLASSES}


def thetas_2026(target: str = "similar") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Every 2026 regular-season PA's ids and source, and its swing (n, 4) and result (n, 8) shifts (1.5c-3).
    PAs with source 'new_no_speed' have NaN shifts and are left out of 1.8 (D105 Q6)."""
    t = pd.read_parquet(config.SHIFTS_2026_FILE)
    ids = t[["game_pk", "at_bat_number", "play_date", "batter", "source"]]
    return ids, t[param_names("swing", target)].to_numpy(), t[param_names("result", target)].to_numpy()
