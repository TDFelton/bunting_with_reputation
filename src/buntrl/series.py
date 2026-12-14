"""Phase 7: one hitter's playoff series as a finite-horizon MDP, solved exactly by backward induction (D263-D264).

State (h, s, k, f): h = PAs remaining in the series, base-out s, belief index k, alignment f. Rewards, transitions and the bunt mask are
those of a dp.HitterMDP `m`; only the horizon differs. With V_0 = 0,
  V_h(s, k, f) = max_a R[s, k, f, a] + gamma (K_a W_{h-1})(k),   W_h(k) = sum_{s, f} q(s) P(f | k, s) V_h(s, k, f).
A plan is pi[h - 1, s, k, f] = P(bunt) with h PAs remaining; a stationary policy pi[s, k, f] is the same at every h.
Units: runs (RE24) over the series.
"""
import numpy as np

from buntrl import config


def _at(pi: np.ndarray, h: int) -> np.ndarray:
    """The policy used with h PAs remaining."""
    return pi[h - 1] if pi.ndim == 4 else pi


def solve(m, horizon: int = config.SERIES_PAS, gamma: float = config.SERIES_GAMMA) -> dict:
    """The optimal plan: pi (horizon, s, k, f), W (horizon + 1, k) and gain (horizon, s, k, f), bunt minus swing in total value.
    Ties go to swinging, as in dp."""
    W = np.zeros((horizon + 1, len(m.grid)))
    pi, gain = np.zeros((horizon, *m.R.shape[:3])), np.zeros((horizon, *m.R.shape[:3]))
    for h in range(1, horizon + 1):
        q = m.R + gamma * np.stack([m.K0 @ W[h - 1], m.K1 @ W[h - 1]], axis=-1)[None, :, None, :]
        gain[h - 1] = q[..., 1] - q[..., 0]
        pi[h - 1] = (gain[h - 1] > config.DP_TIE_TOL) * m.allow
        v = np.where(pi[h - 1] > 0, q[..., 1], q[..., 0])
        W[h] = (np.transpose(v, (1, 0, 2)) * m.w).sum(axis=(1, 2))
    return {"pi": pi, "W": W, "gain": gain}


def follow(m, pi: np.ndarray, d0: np.ndarray, horizon: int = config.SERIES_PAS, gamma: float = config.SERIES_GAMMA) -> dict:
    """Exact results of following pi from the belief distribution d0: total runs, P(bunt) and mean belief at each PA (first to last)."""
    d, runs, bunts, belief = d0.copy(), 0.0, np.zeros(horizon), np.zeros(horizon)
    for t in range(horizon):
        rbar, pbar, bunt = m._pbar(_at(pi, horizon - t))
        belief[t] = d @ m.grid
        runs += gamma ** t * float(d @ rbar)
        bunts[t] = d @ bunt
        d = pbar.T @ d
    return {"runs": runs, "bunt_by_pa": bunts, "belief_by_pa": belief, "bunts": float(bunts.sum())}


def window_index(m, n: int) -> np.ndarray:
    """For each history of the last n actions (bit i = the action i PAs ago), the grid index of its bunt share."""
    share = np.array([bin(x).count("1") / n for x in range(2 ** n)])
    k = np.rint((share - m.grid[0]) / (m.grid[1] - m.grid[0])).astype(int)
    assert np.allclose(m.grid[k], share), "the grid must contain every multiple of 1 / n"
    return k


def solve_window(m, n: int, horizon: int = config.SERIES_PAS, gamma: float = config.SERIES_GAMMA) -> dict:
    """D267 (Thomas): the series with the opponent's exact memory: the state holds the last n actions, b_f = their bunt share.
    pi (horizon, 2^n, s, f), W (horizon + 1, 2^n). Same rewards, P(Strategic) and base-out draw as m."""
    k, mask = window_index(m, n), 2 ** n - 1
    nxt = [((np.arange(2 ** n) << 1) | a) & mask for a in (0, 1)]
    R, w = m.R[:, k], m.w[k]                                                        # (s, hist, f, a), (hist, s, f)
    W, pi = np.zeros((horizon + 1, 2 ** n)), np.zeros((horizon, 2 ** n, *m.R.shape[0:1], 2))
    for h in range(1, horizon + 1):
        q = np.transpose(R, (1, 0, 2, 3)) + gamma * np.stack([W[h - 1][nxt[0]], W[h - 1][nxt[1]]], axis=-1)[:, None, None, :]
        bunt = (q[..., 1] - q[..., 0] > config.DP_TIE_TOL) * m.allowed[None, :, None]
        pi[h - 1] = bunt
        W[h] = (np.where(bunt, q[..., 1], q[..., 0]) * w).sum(axis=(1, 2))
    return {"pi": pi, "W": W, "k": k}


def follow_window(m, n: int, pi_hist, hist0: int, horizon: int = config.SERIES_PAS, gamma: float = config.SERIES_GAMMA) -> dict:
    """Exact results of a plan in the true last-n world, from the starting history hist0. pi_hist(h) gives P(bunt) as (2^n, s, f)."""
    k, mask = window_index(m, n), 2 ** n - 1
    R, w = np.transpose(m.R[:, k], (1, 0, 2, 3)), m.w[k]
    d, runs, bunts, belief = np.zeros(2 ** n), 0.0, np.zeros(horizon), np.zeros(horizon)
    d[hist0] = 1.0
    for t in range(horizon):
        p = pi_hist(horizon - t)
        pb = (p * w).sum(axis=(1, 2))                                                # P(bunt | history)
        runs += gamma ** t * float(d @ (((1 - p) * R[..., 0] + p * R[..., 1]) * w).sum(axis=(1, 2)))
        bunts[t], belief[t] = d @ pb, d @ m.grid[k]
        new = np.zeros_like(d)
        np.add.at(new, ((np.arange(2 ** n) << 1) & mask), d * (1 - pb))
        np.add.at(new, (((np.arange(2 ** n) << 1) | 1) & mask), d * pb)
        d = new
    return {"runs": runs, "bunt_by_pa": bunts, "belief_by_pa": belief, "bunts": float(bunts.sum())}


def history_code(last: np.ndarray) -> int:
    """The bit code of a real history, oldest first (bit 0 = the most recent PA)."""
    return int(sum(int(round(a)) << i for i, a in enumerate(np.asarray(last)[::-1])))


def simulate_window(m, pi: np.ndarray, history: np.ndarray, n: int, seed: int, series: int, horizon: int = config.SERIES_PAS) -> dict:
    """The same policy when the opponent's belief is the true share of bunts in the last n PAs (the MDP uses b' = b + (1[bunt] - b) / n).
    history: the hitter's last n PAs before the series, oldest first (1 = bunt). Rewards are the model's expected RE24.
    Returns mean runs and bunts per series with Monte Carlo SEs."""
    rng = np.random.default_rng(seed)
    last = np.tile(np.asarray(history, float), (series, 1))
    assert last.shape[1] == n
    step, runs, bunts = m.grid[1] - m.grid[0], np.zeros(series), np.zeros(series)
    cum = np.cumsum(m.q / m.q.sum())
    for t in range(horizon):
        x = (last.mean(axis=1) - m.grid[0]) / step                 # stochastic rounding to the grid, as in the kernel
        k = np.floor(x + 1e-9).astype(int)
        k = np.minimum(k + (rng.random(series) < x - k), len(m.grid) - 1)
        s = np.minimum(np.searchsorted(cum, rng.random(series)), len(cum) - 1)
        f = (rng.random(series) < m.ps[k, s]).astype(int)
        a = (rng.random(series) < _at(pi, horizon - t)[s, k, f]).astype(int)
        runs += m.R[s, k, f, a]
        bunts += a
        last = np.c_[last[:, 1:], a]
    se = lambda v: float(v.std(ddof=1) / np.sqrt(series))
    return {"runs": float(runs.mean()), "runs_se": se(runs), "bunts": float(bunts.mean()), "bunts_se": se(bunts)}
