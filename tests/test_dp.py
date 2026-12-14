"""Tests for buntrl.dp (PLAN 3.3 and 3.7's logic checks)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from buntrl.dp import HitterMDP, kernel
from buntrl.mdp import b_grid

G = b_grid()


def random_mdp(seed=0, rho=0.03, gamma=0.99, belief_matters=True):
    rng = np.random.default_rng(seed)
    R = rng.normal(0, 0.1, (24, len(G), 2, 2))
    if belief_matters:
        R[..., 1] += 0.3 * G[None, :, None]          # bunting pays more at high belief
    q = rng.dirichlet(np.ones(24))
    ps = 0.05 + 0.5 * G[:, None] * rng.uniform(0.5, 1.5, (1, 24)) if belief_matters else np.full((len(G), 24), 0.1)
    return HitterMDP(R, q, ps, G, rho, gamma)


def test_kernel_rows_sum_to_one_and_keep_the_mean():
    K0, K1, cap = kernel(G, 0.03)
    for a, K in ((0, K0), (1, K1)):
        assert np.allclose(np.asarray(K.sum(axis=1)).ravel(), 1.0)
        target = np.minimum((1 - 0.03) * G + 0.03 * a, G[-1])
        assert np.allclose(K @ G, target)
    assert cap[0] == 0


def test_reduced_solve_matches_full_state_solve():
    m = random_mdp(1)
    pi = (np.random.default_rng(2).uniform(size=m.R.shape[:3]) < 0.3).astype(float)
    ev = m.evaluate(pi)
    # Full 4,848-state system: index (s, k, f); next state (s', k', f') with prob K_a(k'|k) q(s') P(f'|k', s').
    S, Kn = 24, len(G)
    idx = lambda s, k, f: (s * Kn + k) * 2 + f
    rows, cols, vals, r = [], [], [], np.zeros(S * Kn * 2)
    for s in range(S):
        for k in range(Kn):
            for f in range(2):
                a = int(pi[s, k, f])
                r[idx(s, k, f)] = m.R[s, k, f, a]
                Krow = (m.K1 if a else m.K0).getrow(k)
                for k2, pk in zip(Krow.indices, Krow.data):
                    for s2 in range(S):
                        for f2 in range(2):
                            pf = m.ps[k2, s2] if f2 else 1 - m.ps[k2, s2]
                            rows.append(idx(s, k, f)); cols.append(idx(s2, k2, f2)); vals.append(pk * m.q[s2] * pf)
    P = sp.csr_matrix((vals, (rows, cols)), shape=(S * Kn * 2,) * 2)
    V = spla.spsolve((sp.identity(S * Kn * 2) - m.gamma * P).tocsc(), r)
    assert np.allclose(V.reshape(S, Kn, 2), ev["V"], atol=1e-9)


def test_policy_and_value_iteration_agree():
    m = random_mdp(3)
    pi = m.policy_iteration()
    vi = m.value_iteration(eps=1e-8)
    assert np.allclose(pi["W"], vi["W"], atol=1e-6)
    assert (pi["pi"] == vi["pi"]).mean() > 0.999


def test_no_memory_or_no_response_gives_myopic():
    m0 = random_mdp(4, rho=0.0)
    assert np.array_equal(m0.policy_iteration()["pi"], m0.myopic())
    m1 = random_mdp(5, belief_matters=False)
    m1.R[:] = m1.R[:, :1]                              # rewards don't depend on the belief either
    assert np.array_equal(m1.policy_iteration()["pi"], m1.myopic())


def test_frozen_value_and_season_basics():
    m = random_mdp(6, rho=0.0)
    opt = m.policy_iteration()
    assert np.allclose(opt["W"], m.frozen_optimal_W(), atol=1e-9)    # with rho = 0, optimal = frozen
    s = m.season(m.never(), b_start=0.0123, pas=10)
    assert s["bunts"] == 0.0 and np.isclose(s["end_distribution"].sum(), 1.0)


def _rollouts(m, pi, k0, n, horizon, gamma, seed):
    """Simulate n trajectories from belief index k0 (first (s, f) drawn fresh, as in W). The belief update and stochastic
    rounding are redone here from the formula, not read from kernel(), so this also checks the kernel.
    Returns the per-trajectory discounted return with discount `gamma` (gamma = 1: undiscounted sum)."""
    rng = np.random.default_rng(seed)
    G_, step = m.grid, m.grid[1] - m.grid[0]
    k = np.full(n, k0)
    ret, disc = np.zeros(n), 1.0
    for _ in range(horizon):
        s = rng.choice(24, size=n, p=m.q)
        f = (rng.uniform(size=n) < m.ps[k, s]).astype(int)
        a = (rng.uniform(size=n) < pi[s, k, f]).astype(int)
        ret += disc * m.R[s, k, f, a]
        disc *= gamma
        b = np.minimum((1 - m.rho) * G_[k] + m.rho * a, G_[-1])
        lo = np.minimum(np.floor(b / step + 1e-9).astype(int), len(G_) - 1)
        up = (rng.uniform(size=n) < (b - G_[lo]) / step) & (lo < len(G_) - 1)
        k = lo + up
    return ret


def test_exact_evaluation_matches_monte_carlo_rollouts():
    """PLAN 3.7: exact policy evaluation (discounted W and the season sum) vs. Monte Carlo rollouts, within 4 SE.
    gamma = 0.95 so that 300 steps leave a truncation of 0.95^300 (about 2e-7) of the value."""
    m = random_mdp(8, rho=0.10, gamma=0.95)
    pi = np.random.default_rng(9).uniform(size=m.R.shape[:3])        # a stochastic policy
    k0 = 20
    ev = m.evaluate(pi)
    r = _rollouts(m, pi, k0, n=20_000, horizon=300, gamma=m.gamma, seed=10)
    assert abs(r.mean() - ev["W"][k0]) < 4 * r.std(ddof=1) / np.sqrt(len(r))
    pas = 40
    se = m.season(pi, b_start=m.grid[k0], pas=pas)
    r2 = _rollouts(m, pi, k0, n=20_000, horizon=pas, gamma=1.0, seed=11)
    assert abs(r2.mean() - se["runs"]) < 4 * r2.std(ddof=1) / np.sqrt(len(r2))


G21 = np.round(np.arange(21) * 0.025, 10)          # a coarser 0-0.5 grid keeps the two-belief tests fast


def random_two(seed, rho_s, depends_on_s=True):
    rng = np.random.default_rng(seed)
    n = len(G21)
    R2 = rng.normal(0, 0.1, (24, n, n, 2, 2))
    R2[..., 1] += 0.3 * G21[None, None, :, None]
    ps2 = 0.05 + 0.5 * G21[None, :, None] * rng.uniform(0.5, 1.5, (n, 1, 24))
    if not depends_on_s:
        R2[:] = R2[:, :1]
        ps2[:] = ps2[:1]
    q = rng.dirichlet(np.ones(24))
    return R2, q, ps2


def test_both_beliefs_kernel_keeps_both_means():
    from buntrl.dp import BothBeliefsMDP
    R2, q, ps2 = random_two(20, 0.05)
    m = BothBeliefsMDP(R2, q, ps2, G21, rho_f=0.1, rho_s=0.05, gamma=0.9)
    bs, bf = np.repeat(G21, len(G21)), np.tile(G21, len(G21))       # flat index n = j * len + k
    for a, K in ((0, m.K0), (1, m.K1)):
        assert np.allclose(np.asarray(K.sum(axis=1)).ravel(), 1.0)
        assert np.allclose(K @ bf, np.minimum(0.9 * bf + 0.1 * a, G21[-1]))
        assert np.allclose(K @ bs, np.minimum(0.95 * bs + 0.05 * a, G21[-1]))


def test_both_beliefs_reduces_to_one_belief():
    """rho_s = 0: b_s never moves, so each b_s slice is its own one-belief MDP. And if nothing depends on b_s, letting
    it move changes nothing (the lifted one-belief optimum stays optimal, with the same values)."""
    from buntrl.dp import BothBeliefsMDP
    n = len(G21)
    R2, q, ps2 = random_two(21, 0.0)
    W2 = BothBeliefsMDP(R2, q, ps2, G21, rho_f=0.1, rho_s=0.0, gamma=0.95).policy_iteration()["W"].reshape(n, n)
    for j in (0, 7, n - 1):
        assert np.allclose(W2[j], HitterMDP(R2[:, j], q, ps2[j], G21, 0.1, 0.95).policy_iteration()["W"], atol=1e-9)
    R2, q, ps2 = random_two(22, 0.05, depends_on_s=False)
    m2 = BothBeliefsMDP(R2, q, ps2, G21, rho_f=0.1, rho_s=0.05, gamma=0.95)
    one = HitterMDP(R2[:, 0], q, ps2[0], G21, 0.1, 0.95).policy_iteration()
    opt2 = m2.policy_iteration()
    assert np.allclose(opt2["W"].reshape(n, n), one["W"][None, :], atol=1e-9)
    assert np.allclose(m2.evaluate(m2.lift(one["pi"]))["W"], opt2["W"], atol=1e-9)
    d0 = m2.start_distribution((0.1, 0.3))
    assert np.isclose(d0.sum(), 1) and np.isclose(d0 @ np.tile(G21, n), 0.1) and np.isclose(d0 @ np.repeat(G21, n), 0.3)


def test_bunt_mask_is_respected():
    m = random_mdp(7)
    allowed = np.ones(24, bool)
    allowed[[6, 7, 14, 15]] = False
    m2 = HitterMDP(m.R, m.q, m.ps, G, 0.03, m.gamma, bunt_allowed=allowed)
    for pi in (m2.policy_iteration()["pi"], m2.value_iteration(eps=1e-6)["pi"], m2.myopic(), m2.constant_rate(0.5)):
        assert (pi[~allowed] == 0).all()
    # Masking can only lower the optimal value.
    assert (m2.policy_iteration()["W"] <= m.policy_iteration()["W"] + 1e-9).all()


def test_constrained_optimum_meets_the_cap():
    """D205: the bunt-price solution meets the cap; its mix hits the cap exactly; a constant-rate policy that also
    meets the cap does no better; a cap that does not bind leaves the optimum unchanged."""
    from buntrl.dp import constrained_optimum
    m = random_mdp(12, rho=0.03, gamma=0.95)
    m.R[..., 1] += 0.2                                   # make bunting attractive, so the cap binds
    d0 = m.start_distribution(0.02)
    free = m.policy_iteration()
    r_free = m.discounted_bunt_rate(free["pi"], d0)
    cap = r_free / 3
    c = constrained_optimum(m, d0, cap, tol=1e-7)
    assert c["binding"] and c["rate"] <= cap + 1e-12 and abs(c["rate_mix"] - cap) < 1e-9
    assert c["v_mix"] <= float(d0 @ free["W"]) + 1e-12
    p = cap / m.discounted_bunt_rate(m.constant_rate(1.0), d0)  # a constant rate with exactly the cap's bunt rate
    assert c["v_mix"] >= float(d0 @ m.evaluate(m.constant_rate(p))["W"]) - 1e-9
    loose = constrained_optimum(m, d0, 1.0)
    assert not loose["binding"] and loose["lam"] == 0.0 and np.array_equal(loose["pi"], free["pi"])


def test_constrained_optimum_both_rates():
    """D218: with the cap on both rates, the chosen policy and its mix keep the discounted AND long-run bunt rates at
    or below the cap, and the mix makes at least one of them equal to it."""
    from buntrl.dp import capped_rates, constrained_optimum_both
    m = random_mdp(13, rho=0.03, gamma=0.95)
    m.R[..., 1] += 0.2
    d0 = m.start_distribution(0.02)
    free = capped_rates(m, m.policy_iteration()["pi"], d0)
    cap = max(free.values()) / 3
    c = constrained_optimum_both(m, d0, cap, tol=1e-7)
    assert c["binding"] and max(c["rates"].values()) <= cap + 1e-12
    assert max(c["rates_mix"].values()) <= cap + 1e-9 and abs(max(c["rates_mix"].values()) - cap) < 1e-6
    loose = constrained_optimum_both(m, d0, 1.0)
    assert not loose["binding"] and loose["lam"] == 0.0


def test_best_capped_search_beats_both_bisections_and_meets_the_cap():
    """D233: the searched capped policy meets both caps, and is worth at least as much as the bisection's answer and
    the capped myopic rule (both are among its candidates)."""
    from buntrl.dp import best_capped_search, capped_rates, constrained_optimum_both
    m = random_mdp(13, rho=0.03, gamma=0.95)
    m.R[..., 1] += 0.2
    d0 = m.start_distribution(0.02)
    free = capped_rates(m, m.policy_iteration()["pi"], d0)
    cap = max(free.values()) / 3
    c = constrained_optimum_both(m, d0, cap, tol=1e-7)
    cm = constrained_optimum_both(m, d0, cap, tol=1e-7, planner="myopic")
    s = best_capped_search(m, d0, cap, extra=[c["pi"], c["pi_over"], cm["pi"], cm["pi_over"]], n_prices=20)
    assert max(s["rates_mix"].values()) <= cap + 1e-9 and max(s["rates"].values()) <= cap + 1e-12
    assert s["v_mix"] >= c["v_mix"] - 1e-12 and s["v_mix"] >= cm["v_mix"] - 1e-12
    assert s["v_mix"] <= float(d0 @ m.policy_iteration()["W"]) + 1e-12      # never above the free optimum


def test_long_run_from_the_start_with_two_closed_classes():
    """D218: a policy that bunts only at high belief has two closed classes (b_f decays to 0 below, stays high above);
    long_run gives each start its own limit, and a single-class chain matches stationary()."""
    m = random_mdp(14, rho=0.03, gamma=0.95)
    pi = np.zeros(m.R.shape[:3])
    pi[:, 60:, :] = 1.0                                   # bunt always once b_f >= 0.3: b_f then stays near 1 (capped 0.5)
    low, high = m.long_run(pi, m.start_distribution(0.02)), m.long_run(pi, m.start_distribution(0.45))
    assert low["bunt_rate"] < 1e-3 and high["bunt_rate"] > 0.99
    one = m.constant_rate(0.3)                            # irreducible: one class
    assert abs(m.long_run(one, m.start_distribution(0.02))["bunt_rate"] - m.stationary(one)["bunt_rate"]) < 1e-4
