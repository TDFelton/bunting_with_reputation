"""Logic tests for per-batter shifts (buntrl.batter_shifts, PLAN 1.5b, D091).

Synthetic batters with known shifts; they test the code, not Statcast's data.
"""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from buntrl import config
from buntrl.batter_shifts import (FullCov, SharedPlusGroupCov, aghq, base_logits, design, fit_prior, fit_to_convergence,
                                  laplace, log_probs, neighbor_shifts, numerical_hessian, posterior_modes,
                                  similar_hitters, similar_prior_means, wald_interval)

RATES = np.array([[0.2, 0.8], [0.5, 0.5], [0.7, 0.3], [0.35, 0.65]])   # 4 cells, (swing, take): take is the reference


def simulate(true_shift, rates=RATES, n_range=(50, 800), seed=0):
    """Pitch counts (B, C, 2) for batters whose log-odds of class 0 are the cells' plus their own shift."""
    rng = np.random.default_rng(seed)
    eta = base_logits(rates)
    counts = np.zeros((len(true_shift), len(rates), 2))
    for b, s in enumerate(true_shift):
        n = rng.integers(*n_range, size=len(rates))
        p = expit(eta[:, 0] + s)
        k = rng.binomial(n, p)
        counts[b, :, 0], counts[b, :, 1] = k, n - k
    return counts, eta


def test_design_and_zero_shift_reproduce_the_cell_rates():
    a = design([0, 1, 1], n_groups=2, n_shifted=2)
    assert a.shape == (3, 2, 4) and a[1, 1, 3] == 1 and a[0, 0, 0] == 1 and a.sum() == 6
    rates = np.array([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]])
    assert np.allclose(np.exp(log_probs(base_logits(rates), np.zeros((2, 2)))), rates)
    with pytest.raises(ValueError):
        design([0, 2], n_groups=2, n_shifted=1)


def test_covariance_models():
    full = FullCov(2)
    assert np.allclose(full.matrix(full.start(0.1)), 0.01 * np.eye(2))
    m = SharedPlusGroupCov(4, 2)
    q = np.concatenate([[np.log(0.3), 0.05, np.log(0.2)], np.log(np.linspace(0.05, 0.4, 8))])
    s = m.matrix(q)
    so = m.overall_part(q)
    assert s.shape == (8, 8) and np.all(np.linalg.eigvalsh(s) > 0)
    assert np.allclose(s[0:2, 4:6], so)                       # zones 0 and 2 share only the overall part
    assert np.allclose(np.diag(s)[2:4] - np.diag(so), np.linspace(0.05, 0.4, 8)[2:4] ** 2)


def test_params_rebuild_q_from_a_stored_covariance():
    full = FullCov(2)
    q = np.array([np.log(0.4), -0.1, np.log(0.25)])
    assert np.allclose(full.params(full.matrix(q)), q)
    m = SharedPlusGroupCov(4, 2)
    q = np.concatenate([[np.log(0.3), 0.05, np.log(0.2)], np.log(np.linspace(0.05, 0.4, 8))])
    assert np.allclose(m.params(m.matrix(q)), q)
    q[-1] = np.log(config.SHIFT_MIN_SD / 2)                  # a deviation below the floor comes back on it
    assert m.params(m.matrix(q))[-1] == pytest.approx(np.log(config.SHIFT_MIN_SD))


def test_restart_loop_runs_until_the_gradient_meets_the_target():
    rng = np.random.default_rng(7)
    counts, eta = simulate(rng.normal(0.2, 0.3, 300), seed=8)
    a = design(np.zeros(len(RATES), int), 1, 1)
    full = fit_prior(counts, eta, a, FullCov(1), "aghq")
    # Two iterations per round can't converge in one round, so the loop has to restart from its own answer.
    fit = fit_to_convergence(counts, eta, a, FullCov(1), "aghq", max_iter=2, max_rounds=50)
    assert len(fit["rounds"]) > 1 and fit["rounds"][0]["max_abs_gradient"] > config.SHIFT_FIT_GTOL
    assert fit["converged"] and fit["max_abs_gradient"] <= config.SHIFT_FIT_GTOL
    assert all(r2["logml"] >= r1["logml"] - 1e-9 for r1, r2 in zip(fit["rounds"], fit["rounds"][1:]))
    assert fit["logml"] == pytest.approx(full["logml"], abs=1e-3) and np.allclose(fit["mu"], full["mu"], atol=1e-3)
    # Out of rounds: reported as not converged rather than passed off as a fit.
    short = fit_to_convergence(counts, eta, a, FullCov(1), "aghq", max_iter=1, max_rounds=1)
    assert not short["converged"] and len(short["rounds"]) == 1


def test_posterior_mode_is_the_mle_under_a_flat_prior():
    counts = np.array([[[300.0, 700.0]]])                     # one batter, one cell
    eta = base_logits(np.array([[0.5, 0.5]]))
    a = design([0], 1, 1)
    theta, _, hess = posterior_modes(counts, eta, a, np.zeros((1, 1)), np.array([[1e-12]]))
    assert theta[0, 0] == pytest.approx(np.log(300 / 700), abs=1e-8)
    assert -hess[0, 0, 0] == pytest.approx(1000 * 0.3 * 0.7, rel=1e-6)


def test_aghq_matches_direct_integration_and_laplace_is_close():
    counts, eta = simulate([0.4], n_range=(3, 12), seed=1)     # few pitches: the posterior isn't quite normal
    a = design(np.zeros(len(RATES), int), 1, 1)
    mean, cov = np.array([[0.1]]), np.array([[0.3 ** 2]])
    logml, post, _ = aghq(counts, eta, a, mean, cov)

    def joint(t):
        lp = log_probs(eta, np.full((1, len(RATES), 1), t))[0]
        prior = -0.5 * (t - 0.1) ** 2 / 0.09 - 0.5 * np.log(2 * np.pi * 0.09)
        return np.exp((counts[0] * lp).sum() + prior)
    z = quad(joint, -5, 5, epsabs=0, epsrel=1e-12)[0]
    m = quad(lambda t: t * joint(t), -5, 5, epsabs=0, epsrel=1e-12)[0] / z
    assert logml[0] == pytest.approx(np.log(z), abs=1e-9) and post[0, 0] == pytest.approx(m, abs=1e-9)
    lap, _, _ = laplace(counts, eta, a, mean, cov)
    assert abs(lap[0] - np.log(z)) < 0.05


def test_fit_prior_recovers_the_spread_of_batters_shifts():
    rng = np.random.default_rng(2)
    truth = rng.normal(0.2, 0.3, 400)
    counts, eta = simulate(truth, seed=3)
    a = design(np.zeros(len(RATES), int), 1, 1)
    fit = fit_prior(counts, eta, a, FullCov(1), "aghq")
    assert fit["success"]
    assert fit["mu"][0] == pytest.approx(0.2, abs=0.05) and np.sqrt(fit["cov"][0, 0]) == pytest.approx(0.3, abs=0.05)
    assert np.corrcoef(fit["post"][:, 0], truth)[0, 1] > 0.9
    est, lo, hi, se = wald_interval(lambda p: 0.5 * np.log(fit["unpack"](p)[1][0, 0]), fit["x"],
                                    numerical_hessian(fit["objective"], fit["x"]))
    assert lo < est < hi and est == pytest.approx(np.log(np.sqrt(fit["cov"][0, 0]))) and 0 < se < 0.2


def test_no_real_spread_ends_on_the_sd_floor_and_is_reported():
    counts, eta = simulate(np.zeros(200), seed=6)            # every batter has the league's rates
    a = design(np.zeros(len(RATES), int), 1, 1)
    fit = fit_prior(counts, eta, a, FullCov(1), "aghq")
    assert fit["success"] and fit["max_abs_gradient"] <= config.SHIFT_FIT_GTOL
    if fit["params_on_sd_floor"]:                            # the fitted SD is either on the floor or close to it
        assert fit["params_on_sd_floor"] == [1] and np.sqrt(fit["cov"][0, 0]) == pytest.approx(config.SHIFT_MIN_SD)
    assert np.sqrt(fit["cov"][0, 0]) < 0.05


def test_similar_hitters_never_include_the_batter_himself():
    feats = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [0.05, 0.0]])
    idx = similar_hitters(feats, self_pos=[0, 1, 2, -1], train_features=feats[:3], k=1)
    assert idx[:, 0].tolist() == [1, 0, 1, 0]
    with pytest.raises(ValueError):                     # k = 3 would have to include the batter himself
        similar_hitters(feats, self_pos=[0, 1, 2, -1], train_features=feats[:3], k=3)


def test_similar_target_is_trusted_when_shifts_follow_the_features_and_not_otherwise():
    rng = np.random.default_rng(4)
    feat = rng.normal(size=(300, 2))
    a = design(np.zeros(len(RATES), int), 1, 1)
    results = {}
    for name, truth in {"follows": 0.4 * feat[:, 0] + rng.normal(0, 0.1, 300),
                        "unrelated": rng.normal(0, 0.3, 300)}.items():
        counts, eta = simulate(truth, n_range=(5, 60), seed=5)
        league = fit_prior(counts, eta, a, FullCov(1), "aghq")
        nbr = neighbor_shifts(counts, similar_hitters(feat, np.arange(300), feat, k=10), eta, a, league["mu"], league["cov"])
        similar = fit_prior(counts, eta, a, FullCov(1), "aghq", nbr=nbr)
        results[name] = (similar["beta"], similar["logml"] - league["logml"])
        # The fit must not depend on where beta starts (the first full 1.5b run's early stop, D093).
        for b0 in (0.1, 0.9):
            again = fit_prior(counts, eta, a, FullCov(1), "aghq", nbr=nbr,
                              p0=np.concatenate([league["x"], [np.log(b0 / (1 - b0))]]))
            assert again["beta"] == pytest.approx(similar["beta"], abs=0.01)
            assert again["logml"] == pytest.approx(similar["logml"], abs=0.01)
        assert similar["success"] and similar["max_abs_gradient"] <= config.SHIFT_FIT_GTOL
    assert results["follows"][0] > 0.5 and results["follows"][1] > 10
    assert results["unrelated"][0] < results["follows"][0] and results["unrelated"][1] < results["follows"][1]


def test_new_hitter_prior_mean_follows_his_neighbors_and_beta():
    rng = np.random.default_rng(6)
    feat = rng.normal(size=(200, 2))
    counts, eta = simulate(0.5 * feat[:, 0], n_range=(20, 80), seed=7)
    a = design(np.zeros(len(RATES), int), 1, 1)
    mu, cov = np.array([0.05]), np.array([[0.09]])
    new = np.array([[2.0, 0.0], [-2.0, 0.0]])            # a fast hitter and a slow one, neither a training batter
    args = (new, feat, counts, eta, a, 10, mu, cov)
    assert np.allclose(similar_prior_means(*args, mu=mu, beta=0.0), mu)
    full = similar_prior_means(*args, mu=mu, beta=1.0)
    assert full[0, 0] > 0.3 and full[1, 0] < -0.3        # the neighbors' shifts carry the feature's sign
    assert np.allclose(similar_prior_means(*args, mu=mu, beta=0.4), mu + 0.4 * (full - mu))
    # A training batter's row, given his own position, matches the fit's construction (he is not his own neighbor).
    nbr = neighbor_shifts(counts, similar_hitters(feat[:3], [0, 1, 2], feat, k=10), eta, a, mu, cov)
    assert np.allclose(similar_prior_means(feat[:3], feat, counts, eta, a, 10, mu, cov, mu=mu, beta=0.7,
                                           self_pos=[0, 1, 2]), mu + 0.7 * (nbr - mu))
