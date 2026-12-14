"""Phase 4: the Q-learning update, exploration and the belief-blind table."""
import numpy as np
import pandas as pd
import pytest

from buntrl import config
from buntrl.agents import QLearner
from buntrl.data import BASE_OUT_STATES
from buntrl.env import BatchEnv, HitterEnv

VERSION = config.PHASE4_VERSION
if not config.MDP_INPUTS_FILE[VERSION].exists():
    pytest.skip(f"{VERSION} inputs not built", allow_module_level=True)


@pytest.fixture(scope="module")
def hitter():
    return HitterEnv(VERSION, config.PILOT_HITTER)


def test_the_thirty_hitters():
    h = pd.read_parquet(config.MDP_HITTERS_FILE[VERSION]).set_index("batter")["name"]
    assert len(set(config.PHASE4_HITTERS)) == 30 and h.loc[list(config.PHASE4_HITTERS)].notna().all()
    last = {h[b].split(",")[0] for b in config.PHASE4_HITTERS}
    assert last == {"Simpson", "Caballero", "DeLuca", "Wood", "Bohm", "Hamilton", "Young", "Abrams", "García Jr.", "Turang",
                    "Crow-Armstrong", "Basallo", "Jeffers", "Wells", "Walls", "Friedl", "Heineman", "Mangum", "McCarthy", "Hill",
                    "Fermin", "Turner", "Rodríguez", "Buxton", "Witt Jr.", "Rafaela", "Donovan", "Altuve", "Raley", "Judge"}


def test_gamma_zero_learns_the_dp_rewards(hitter):
    """With gamma = 0 and alpha = 1/n, Q(s, a) is the average sampled reward, so it must match R[s, k, f, a]."""
    env = BatchEnv([hitter], np.zeros(200, int))
    q = QLearner(env, np.ones(200, bool), omega=1.0, eps=1.0, gamma=0.0)
    q.train(6000, np.random.default_rng(1))
    N, Q = q.N.reshape(200, *q.shape), q.Q.reshape(200, *q.shape)
    n, mean = N.sum(axis=0), (N * Q).sum(axis=0) / np.maximum(N.sum(axis=0), 1)
    assert n.sum() == 200 * 6000
    for a in (0, 1):
        w = n[..., a]
        err, se = (w * (mean[..., a] - hitter.mdp.R[..., a])).sum() / w.sum(), 0.6 / np.sqrt(w.sum())
        assert abs(err) < 4 * se
        big = w >= 500
        z = (mean[..., a] - hitter.mdp.R[..., a])[big] * np.sqrt(w[big]) / 0.6
        assert big.sum() > 5 and np.abs(z).max() < 5
    off = [s for s, st in enumerate(BASE_OUT_STATES) if st in config.no_bunt_states(VERSION)]
    assert n[off][..., 1].sum() == 0


def test_one_update_by_hand_including_at_the_time_limit(hitter):
    """One-PA episodes: each update bootstraps from the next state although the episode is cut there."""
    env = BatchEnv([hitter], np.zeros(1, int))
    seen = []
    step = env.step
    env.step = lambda x, a, rng: seen.append((x, a, step(x, a, rng))) or seen[-1][2]
    rng0 = np.random.default_rng(0)
    q0 = rng0.normal(size=(1, 24, 101, 2, 2))
    q = QLearner(env, [True], q0=q0, omega=0.8, eps=0.5)
    Q, N = q0[0].copy(), np.zeros(q0[0].shape)
    q.train(300, np.random.default_rng(2), episode=1)
    for (s, k, f), a, (r, (s2, k2, f2)) in seen:
        i, nxt = (s[0], k[0], f[0], int(a[0])), Q[s2[0], k2[0], f2[0]]
        N[i] += 1
        best = nxt.max() if hitter.bunt_allowed[s2[0]] else nxt[0]
        Q[i] += (r[0] + config.GAMMA * best - Q[i]) / N[i] ** 0.8
    assert len(seen) == 300 and np.allclose(q.table(0), Q, atol=1e-12)


@pytest.mark.parametrize("sees", [True, False])
def test_one_run_loop_updates_by_hand(hitter, sees):
    """The single-run learner (the pilot's) makes the same update, and bootstraps at the 1-PA time limit."""
    from buntrl.agents import OneRun
    seen, step = [], hitter.step
    hitter.step = lambda x, a, rng: seen.append((x, a, step(x, a, rng))) or seen[-1][2]
    try:
        q0 = np.random.default_rng(0).normal(size=(24, 101, 2, 2))
        one = OneRun(hitter, sees, q0=q0, omega=0.8, eps=0.5)
        one.train(300, np.random.default_rng(2), episode=1)
    finally:
        del hitter.step
    Q, N = q0.copy(), np.zeros(q0.shape)
    for (s, k, f), a, (r, (s2, k2, f2)) in seen:
        i, nxt = (s, k * sees, f, a), Q[s2, k2 * sees, f2]
        N[i] += 1
        best = nxt.max() if hitter.bunt_allowed[s2] else nxt[0]
        Q[i] += (r + config.GAMMA * best - Q[i]) / N[i] ** 0.8
    assert len(seen) == 300 and np.allclose(one.table(), Q if sees else np.broadcast_to(Q[:, :1], Q.shape), atol=1e-12)


def test_one_run_and_batch_learners_agree_on_average(hitter):
    """Same algorithm, different code: the average value learned in the most visited states matches."""
    from buntrl.agents import OneRun
    env = BatchEnv([hitter], np.zeros(60, int))
    q = QLearner(env, np.zeros(60, bool))
    q.train(6000, np.random.default_rng(4))
    batch = np.array([q.table(i)[0, 0, 0, 0] for i in range(60)])
    one = []
    for i in range(60):
        o = OneRun(hitter, False)
        o.train(6000, np.random.default_rng(1000 + i))
        one.append(o.table()[0, 0, 0, 0])
    se = np.sqrt(batch.var(ddof=1) / 60 + np.var(one, ddof=1) / 60)
    assert abs(batch.mean() - np.mean(one)) < 4 * se


def test_exploration_rate_and_blind_table(hitter):
    env = BatchEnv([hitter], np.zeros(400, int))
    sees = np.arange(400) < 200
    q0 = np.zeros((1, 24, 101, 2, 2))
    q0[..., 0] = 1e6                                         # swinging always looks best: every bunt is exploration
    q = QLearner(env, sees, q0=q0, eps=0.1)
    q.N += 10 ** 15                                          # learning rate about 0, so the values stay put
    start = q.N.copy()
    q.train(600, np.random.default_rng(3))
    N = (q.N - start).reshape(400, *q.shape)
    on = hitter.bunt_allowed
    share = N[:, on][..., 1].sum() / N[:, on].sum()
    assert abs(share - 0.05) < 0.002
    assert N[200:, :, 1:].sum() == 0 and N[:200, :, 1:].sum() > 0
    pi = q.greedy(399)
    assert pi.shape == (24, 101, 2) and (pi == pi[:, :1]).all()      # the blind policy doesn't depend on the belief


def test_coarse_table_by_hand(hitter):
    """Beliefs of one range share one row; with the full map or the zero map it is exactly the full or the blind learner."""
    from buntrl.agents import ranges
    edges = (0, 0.02, 0.1, 0.3)
    row = ranges(hitter.grid, edges)
    assert len(set(row)) == 4 and (row[row] == row).all() and (np.diff(row) >= 0).all()
    for k, b in enumerate(hitter.grid):
        of = lambda x: sum(x >= e - 1e-9 for e in edges)
        assert of(b) == of(hitter.grid[row[k]])
    env, seen = BatchEnv([hitter], np.zeros(1, int)), []
    step = env.step
    env.step = lambda x, a, rng: seen.append((x, a, step(x, a, rng))) or seen[-1][2]
    q0 = np.random.default_rng(0).normal(size=(1, 24, 101, 2, 2))
    q = QLearner(env, row[None], q0=q0, omega=0.8, eps=0.5)
    Q, N = q0[0].copy(), np.zeros(q0[0].shape)
    q.train(600, np.random.default_rng(2))
    for (s, k, f), a, (r, (s2, k2, f2)) in seen:
        i, nxt = (s[0], row[k[0]], f[0], int(a[0])), Q[s2[0], row[k2[0]], f2[0]]
        N[i] += 1
        Q[i] += (r[0] + config.GAMMA * (nxt.max() if hitter.bunt_allowed[s2[0]] else nxt[0]) - Q[i]) / N[i] ** 0.8
    assert np.allclose(q.table(0), Q[:, row], atol=1e-12)
    for flag in (True, False):
        both = [QLearner(BatchEnv([hitter], np.zeros(3, int)), m) for m in (np.full(3, flag), np.tile(np.arange(101) * flag, (3, 1)))]
        for x in both:
            x.train(600, np.random.default_rng(4))
        assert np.array_equal(both[0].Q, both[1].Q)


def test_bunt_price_is_charged_on_bunts_only(hitter):
    """With gamma = 0 and the same random actions, the price lowers every bunt value by exactly the price."""
    def run(price):
        q = QLearner(BatchEnv([hitter], np.zeros(50, int)), np.ones(50, bool), omega=1.0, eps=1.0, gamma=0.0, price=price)
        q.train(600, np.random.default_rng(5))
        return q.Q.reshape(50, *q.shape), q.N.reshape(50, *q.shape)
    (free, n), (priced, n2) = run(0.0), run(np.r_[np.zeros(25), np.full(25, 0.02)])
    assert np.array_equal(n, n2) and np.allclose(free[:25], priced[:25]) and np.allclose(free[..., 0], priced[..., 0])
    tried = n[25:, ..., 1] > 0
    assert tried.any() and np.allclose((free - priced)[25:, ..., 1][tried], 0.02)


def test_same_seed_same_tables(hitter):
    def run(seed):
        q = QLearner(BatchEnv([hitter], np.zeros(5, int)), np.ones(5, bool))
        q.train(1200, np.random.default_rng(seed))
        return q.Q
    assert np.array_equal(run(1), run(1)) and not np.array_equal(run(1), run(2))
