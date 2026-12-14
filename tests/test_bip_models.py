"""Tests for buntrl.bip_models: the 1.6b ball-in-play candidates (D113)."""
import numpy as np
import pandas as pd
import pytest

from buntrl import config
from buntrl.bip_models import N_CELLS, BipCells, BipLogit, indices, load_model, make_candidate, mask, save_model
from buntrl.data import BASE_OUT_STATES


def toy(n=12000, seed=0):
    """3 classes; class 2 (think 'double play') never happens with the bases empty; class 1 rises with speed."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"base_out_bip": rng.choice(BASE_OUT_STATES, n), "zone": rng.choice(config.ZONES, n),
                      "alignment": rng.choice(["Normal", "Strategic"], n, p=[0.8, 0.2]),
                      "speed": rng.normal(27, 1.5, n), "xwoba": rng.normal(0.32, 0.03, n),
                      "batter": rng.integers(0, 300, n)})
    logits = np.column_stack([np.zeros(n), 0.8 * (d["speed"] - 27), np.full(n, -1.0)])
    logits[d["base_out_bip"] == "___ 0", 2] = -np.inf
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in p])
    return d, y


def test_indices_and_unknown_labels():
    d = pd.DataFrame({"base_out_bip": ["___ 0", "123 2"], "zone": ["Heart", "Waste"], "alignment": ["Normal", "Strategic"]})
    state, parent, cell = indices(d)
    assert state.tolist() == [0, 23] and parent.tolist() == [0, 47] and cell.tolist() == [0, N_CELLS - 1]
    with pytest.raises(ValueError):
        indices(d.assign(alignment=["Normal", None]))


def test_mask_zeroes_impossible_classes_and_rescales():
    p = mask(np.array([[0.2, 0.3, 0.5]]), np.array([[True, True, False]]))
    assert np.allclose(p, [[0.4, 0.6, 0.0]]) and p[0, 2] == 0
    # All the mass on the impossible class (an overfit model): still finite, split over the allowed classes.
    p = mask(np.array([[0.0, 0.0, 1.0]]), np.array([[True, True, False]]))
    assert np.isfinite(p).all() and np.allclose(p, [[0.5, 0.5, 0.0]])


@pytest.mark.parametrize("name", ["cells", "logit", "logit_inter", "boosting"])
def test_a_class_never_seen_in_a_state_gets_exactly_zero(name):
    d, y = toy()
    m = make_candidate(name, 3, seed=1).fit(d, y)
    p = m.predict_proba(d)
    empty = (d["base_out_bip"] == "___ 0").to_numpy()
    assert (p[empty, 2] == 0).all() and (p[~empty, 2] > 0).all()
    assert np.allclose(p.sum(axis=1), 1)


def test_logit_finds_the_speed_effect_and_cells_do_not():
    d, y = toy()
    fast, slow = d.assign(speed=30.0).iloc[:50], d.assign(speed=24.0).iloc[:50]
    logit = BipLogit(3, seed=1).fit(d, y)
    assert (logit.predict_proba(fast)[:, 1] - logit.predict_proba(slow)[:, 1]).mean() > 0.2
    cells = BipCells(3).fit(d, y)
    assert np.allclose(cells.predict_proba(fast), cells.predict_proba(slow))


def test_interactions_add_a_strategic_speed_curve_and_per_zone_xwoba_curves():
    d, y = toy()
    plain = BipLogit(3, seed=1).fit(d, y)
    inter = BipLogit(3, seed=1, interactions=True).fit(d, y)
    n_basis = plain.speed_basis.transform(d[["speed"]].to_numpy()[:1]).shape[1]
    assert inter.n_columns - plain.n_columns == n_basis * (1 + len(config.ZONES) - 1)


def test_boosting_finds_the_speed_effect():
    d, y = toy()
    fast, slow = d.assign(speed=30.0).iloc[:50], d.assign(speed=24.0).iloc[:50]
    m = make_candidate("boosting", 3, seed=1).fit(d, y)
    assert (m.predict_proba(fast)[:, 1] - m.predict_proba(slow)[:, 1]).mean() > 0.2


def test_a_saved_model_loads_and_predicts_the_same(tmp_path):
    d, y = toy()
    m = BipLogit(3, seed=1).fit(d, y)
    save_model(m, tmp_path / "m.pkl")
    assert np.array_equal(load_model(tmp_path / "m.pkl").predict_proba(d), m.predict_proba(d))
