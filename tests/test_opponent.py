"""Tests for buntrl.opponent: beliefs and the zone-mix logit (1.8a, D136)."""
import numpy as np
import pandas as pd

from buntrl import config
from buntrl.data import BASE_OUT_STATES
from buntrl.opponent import AlignmentDraw, AlignmentModel, ZoneMix, average_softmax, belief_grid, beliefs, dl_shrink
from buntrl.pitch_models import COUNTS


def test_beliefs_follow_the_update_and_restart_for_each_batter():
    b = beliefs([1, 1, 1, 2, 2], [0, 1, 0, 1, 0], rho=0.5, b0=0.1)
    # Entering values: b0, then (1 - rho) b + rho 1[bunt] after each PA; batter 2 starts again at b0.
    assert np.allclose(b, [0.1, 0.05, 0.525, 0.1, 0.55])


def test_zone_mix_recovers_a_heart_shift_with_b():
    rng = np.random.default_rng(3)
    n = 20000
    d = pd.DataFrame({"b": rng.uniform(0, 0.4, n), "xwoba": rng.normal(0.32, 0.03, n), "speed": rng.normal(27, 1.5, n),
                      "count": rng.choice(COUNTS, n), "p_throws": rng.choice(["R", "L"], n), "stand": rng.choice(["R", "L"], n),
                      "lineup_slot": rng.integers(1, 10, n), "base_out": rng.choice(BASE_OUT_STATES, n),
                      "inning": rng.integers(1, 13, n), "score_diff": rng.integers(-8, 9, n), "batter": rng.integers(0, 400, n)})
    logits = np.column_stack([2.0 * d["b"], np.zeros(n), np.zeros(n), np.zeros(n)])   # Heart rises with b
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    d["zone"] = np.array(config.ZONES)[[rng.choice(4, p=row) for row in p]]
    m = ZoneMix().fit(d)
    heart = lambda b: m.predict_proba(d.assign(b=b))[:, 0].mean()
    assert heart(0.4) - heart(0.0) > 0.1
    coef = m.b_coefficients()
    # True slope of Heart's log-odds against each other zone is 2 per unit of b; the standardized ridge keeps it.
    assert abs(coef["Heart"] - np.mean([coef[z] for z in config.ZONES[1:]]) - 2.0) < 0.5


def test_average_softmax_equals_the_loop_over_situations():
    rng = np.random.default_rng(0)
    f, g = rng.normal(0, 2, (5, 12, 4)), rng.normal(0, 3, (30, 4))
    w = rng.random(30)
    w /= w.sum()
    soft = lambda x: np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True)
    loop = sum(w[s] * soft(f + g[s]) for s in range(30))
    assert np.allclose(average_softmax(f, g, w), loop)


def test_fitted_zone_logits_split_into_batter_and_control_parts():
    """1.8d-2 averages the zone mix over situations by adding control offsets to a PA's logits; that is exact only
    if the fitted logits are additive and softmax(logits) is predict_proba. Checked on the saved 2023-2025 fit."""
    import pytest
    if not config.ZONE_MIX_VALIDATION_FILE.exists():
        pytest.skip("1.8a zone fit not built")
    from buntrl.opponent import load
    zm = load(config.ZONE_MIX_VALIDATION_FILE)
    rng = np.random.default_rng(1)
    n = 50
    d = pd.DataFrame({"b": rng.uniform(0, 0.3, n), "xwoba": rng.normal(0.32, 0.03, n), "speed": rng.normal(27.5, 1.2, n),
                      "count": rng.choice(COUNTS, n), "p_throws": rng.choice(["R", "L"], n), "stand": rng.choice(["R", "L"], n),
                      "lineup_slot": rng.integers(1, 10, n), "base_out": rng.choice(BASE_OUT_STATES, n),
                      "inning": rng.integers(1, 13, n), "score_diff": rng.integers(-8, 9, n)})
    controls = ["p_throws", "stand", "lineup_slot", "base_out", "inning", "score_diff"]
    ref = d.iloc[[0]][controls]
    batter_part = zm.logits(d.assign(**{c: ref[c].iloc[0] for c in controls}))          # PA features, reference controls
    ref_batter = d.iloc[[0]].drop(columns=controls)
    rows = pd.concat([ref_batter] * n, ignore_index=True).assign(**{c: d[c].to_numpy() for c in controls})
    offset = zm.logits(rows) - zm.logits(pd.concat([ref_batter, ref], axis=1))           # controls minus reference
    p = np.exp(batter_part + offset)
    assert np.allclose(p / p.sum(axis=1, keepdims=True), zm.predict_proba(d), atol=1e-10)


def _alignment_rows(n, rng):
    return pd.DataFrame({"b": rng.uniform(0, 0.3, n), "speed": rng.normal(27, 1.5, n), "xwoba": rng.normal(0.32, 0.03, n),
                         "stand": rng.choice(["R", "L"], n), "lineup_slot": rng.integers(1, 10, n),
                         "base_out": rng.choice(BASE_OUT_STATES, n), "inning": rng.integers(1, 13, n),
                         "score_diff": rng.integers(-8, 9, n), "season": rng.choice([2023, 2024, 2025], n),
                         "batter": rng.integers(0, 500, n)})


def test_belief_grid_matches_beliefs_at_each_rho():
    batter, bunt = [1, 1, 1, 2, 2], [0, 1, 0, 1, 0]
    g = belief_grid(batter, bunt, [0.1, 0.5], b0=0.1)
    assert g.shape == (5, 2)
    assert np.allclose(g[:, 1], beliefs(batter, bunt, rho=0.5, b0=0.1))


def test_alignment_model_recovers_b_effect_and_maps_later_seasons():
    rng = np.random.default_rng(7)
    d = _alignment_rows(40000, rng)
    eta = -2.5 + 6.0 * d["b"] + 0.3 * (d["season"] == 2025)
    d["strategic"] = (rng.uniform(size=len(d)) < 1 / (1 + np.exp(-eta))).astype(int)
    m = AlignmentModel().fit(d, groups=d["batter"])
    assert m.converged
    i = m.names.index("b")
    se = float(np.sqrt(np.diag(m.res.cov_params()))[i])
    assert abs(m.params[i] - 6.0) < 3 * se
    # A 2026 row is coded as 2025 (D156).
    row = d.iloc[[0]].assign(season=2025)
    assert np.allclose(m.predict_proba(row.assign(season=2026)), m.predict_proba(row))
    # The baseline without b has no b terms and fits worse here.
    base = AlignmentModel(with_b=False).fit(d, cov=False)
    assert "b" not in base.names and base.llf < m.llf
    # log_lik on the fitting rows equals statsmodels' llf.
    assert np.isclose(m.log_lik(d), m.llf)


def test_belief_limit_as_rho_goes_to_zero_is_the_running_count():
    # (b - b0) / rho -> (bunts so far - b0 x PAs so far) as rho -> 0 (D162's limit model).
    rng = np.random.default_rng(11)
    bunt = (rng.uniform(size=300) < 0.05).astype(int)
    b0, rho = 0.013, 1e-7
    b = beliefs(np.zeros(300, int), bunt, rho=rho, b0=b0)
    count = np.cumsum(bunt) - bunt - b0 * np.arange(300)
    assert np.allclose((b - b0) / rho, count, atol=1e-4)


def test_alignment_model_extra_belief_terms_and_wald():
    rng = np.random.default_rng(5)
    d = _alignment_rows(30000, rng)
    d["d"] = rng.normal(0, 0.05, len(d))
    eta = -2.5 + 4.0 * d["b"] + 8.0 * d["d"]
    d["strategic"] = (rng.uniform(size=len(d)) < 1 / (1 + np.exp(-eta))).astype(int)
    m = AlignmentModel(extra=("d",)).fit(d, groups=d["batter"])
    assert m.names[1:5] == ["b", "b_x_speed_c", "d", "d_x_speed_c"]
    assert m.wald(["d", "d_x_speed_c"])["p_value"] < 1e-6
    # An irrelevant extra term should usually not be significant (seeded; true effect 0).
    d["noise"] = rng.normal(0, 0.05, len(d))
    m0 = AlignmentModel(extra=("noise",)).fit(d, groups=d["batter"])
    assert m0.wald(["noise", "noise_x_speed_c"])["p_value"] > 0.01


def test_alignment_model_batter_fixed_effects_absorb_batter_level_confounding():
    # b is high for batters with a high baseline Strategic rate but has no within-batter effect: the pooled fit
    # finds a b effect, the fixed-effects fit does not.
    rng = np.random.default_rng(9)
    n_b, per = 200, 150
    d = _alignment_rows(n_b * per, rng)
    d["batter"] = np.repeat(np.arange(n_b), per)
    alpha = rng.normal(-2.5, 0.8, n_b)
    d["b"] = np.repeat(0.02 + 0.02 * (alpha - alpha.mean()), per) + rng.normal(0, 0.005, len(d))
    eta = np.repeat(alpha, per)
    d["strategic"] = (rng.uniform(size=len(d)) < 1 / (1 + np.exp(-eta))).astype(int)
    pooled = AlignmentModel().fit(d, groups=d["batter"])
    fe = AlignmentModel(batter_fe=True).fit(d, groups=d["batter"])
    assert pooled.wald(["b"])["p_value"] < 0.01
    assert fe.wald(["b"])["p_value"] > 0.01
    assert len(fe.batters) == n_b and fe.names[-1] == f"batter={n_b - 1}"


def test_dl_shrink_matches_a_hand_computed_case():
    # est (1, 3), var (1, 1): fixed-effect mean 2, Q = 2, tau2 = (2 - 1) / (2 - 1) = 1; RE weights equal, center 2;
    # each season moves halfway to the center: 1.5 and 2.5; center SE = sqrt(1 / (0.5 + 0.5)) = 1.
    r = dl_shrink([1.0, 3.0], [1.0, 1.0])
    assert np.isclose(r["tau2"], 1.0) and np.isclose(r["center"], 2.0) and np.isclose(r["center_se"], 1.0)
    assert np.allclose(r["shrunk"], [1.5, 2.5])
    # No between-season spread beyond noise: tau2 = 0 and every season equals the center.
    r0 = dl_shrink([2.0, 2.1, 1.9], [1.0, 1.0, 1.0])
    assert r0["tau2"] == 0.0 and np.allclose(r0["shrunk"], r0["center"])


def test_alignment_draw_builds_centered_slow_belief_and_gap():
    rng = np.random.default_rng(13)
    d = _alignment_rows(5000, rng)
    d["b_s"] = rng.uniform(0, 0.05, len(d))
    d["b_f"] = d["b_s"] + rng.normal(0, 0.02, len(d))
    b0 = 0.013
    x = d.assign(b=d["b_s"] - b0, d=d["b_f"] - d["b_s"])
    x["strategic"] = (rng.uniform(size=len(d)) < 0.1).astype(int)
    m = AlignmentModel(extra=("d",)).fit(x, cov=False)
    draw = AlignmentDraw(m, b0=b0, rho_f=0.03, rho_s=0.0005, fit_seasons=(2023, 2024, 2025))
    # The wrapper takes raw beliefs and must match the model fed b = b_s - b0 and d = b_f - b_s by hand.
    assert np.allclose(draw.p_strategic(d), m.predict_proba(x))


def test_zone_mix_extra_belief_and_season_and_fixed_c():
    rng = np.random.default_rng(17)
    n = 20000
    d = pd.DataFrame({"b": rng.normal(0, 0.01, n), "d": rng.normal(0, 0.05, n), "xwoba": rng.normal(0.32, 0.03, n),
                      "speed": rng.normal(27, 1.5, n), "count": rng.choice(COUNTS, n), "p_throws": rng.choice(["R", "L"], n),
                      "stand": rng.choice(["R", "L"], n), "lineup_slot": rng.integers(1, 10, n),
                      "base_out": rng.choice(BASE_OUT_STATES, n), "inning": rng.integers(1, 13, n),
                      "score_diff": rng.integers(-8, 9, n), "batter": rng.integers(0, 400, n),
                      "season": rng.choice([2023, 2024, 2025], n)})
    logits = np.column_stack([4.0 * d["d"], np.zeros(n), np.zeros(n), np.zeros(n)])   # Heart rises with the gap d
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    d["zone"] = np.array(config.ZONES)[[rng.choice(4, p=row) for row in p]]
    m = ZoneMix(extra=("d",), season=True).fit(d, c=1.0)
    assert m.c == 1.0 and m.tuning == []
    coef = m.extra_coefficients("d")
    assert coef["Heart"] > max(coef["Fringe"], coef["Chase"], coef["Waste"])
    # A later season is coded as the last fitting season.
    row = d.iloc[[0]].assign(season=2025)
    assert np.allclose(m.predict_proba(row.assign(season=2026)), m.predict_proba(row))


def test_window_beliefs_match_a_direct_count():
    """D207: the windowed belief is the share of bunts in the previous n PAs, padded with b0 before the data start."""
    from buntrl.opponent import window_beliefs
    rng = np.random.default_rng(0)
    batter = np.repeat([1, 2], [30, 7])
    bunt = (rng.uniform(size=37) < 0.2).astype(float)
    n, b0 = 5, 0.01
    got = window_beliefs(batter, bunt, n, b0)
    for j in range(37):
        a = 0 if batter[j] == 1 else 30
        prev = bunt[max(a, j - n):j]
        assert np.isclose(got[j], (prev.sum() + b0 * (n - len(prev))) / n)
    assert got[0] == b0 and got[30] == b0
