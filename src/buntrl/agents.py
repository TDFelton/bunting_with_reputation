"""Phase 4 (PLAN 4.3-4.4): tabular Q-learning and belief-blind Q-learning, for many independent runs at once.

Update after each PA, from (state, a, r, state'):   Q(state, a) += alpha [r + gamma max_a' Q(state', a') - Q(state, a)]
- alpha = 1 / n^omega, n = how often this run has tried this action in this state, this time included.
- Behavior: epsilon-greedy over the allowed actions; ties between the two actions go to swinging away.
- The belief-blind learner is the same, but its table has no belief: it sees only (base-out, alignment) (D4).
- The coarse learner (D278) sees which range of b_f it is in: all grid points of a range share one table row (state aggregation).
- 600-PA episodes: each starts at a belief drawn uniformly from the grid up to START_B_MAX. The cut is a time limit, not an
  ending, so the update at the cut bootstraps from the next state like any other.
Q tables are in runs (discounted). Nothing here sees the DP solution, except through the starting values if those are given.
"""
import numpy as np

from buntrl import config
from buntrl.env import BatchEnv


def ranges(grid, edges) -> np.ndarray:
    """Belief index -> the index whose table row it uses. edges: the lower ends of the b_f ranges, the first one 0. A range's
    row is the one of its middle grid point, so its starting values are typical for the range."""
    r = np.searchsorted(np.asarray(edges) - 1e-9, grid, side="right") - 1
    if r.min() < 0:
        raise ValueError("the first range must start at 0")
    return np.array([int(np.median(np.flatnonzero(r == x))) for x in r])


class QLearner:
    """One table per run. sees_belief: per run, False for the belief-blind learner, or (runs, belief grid) the belief index whose
    row each belief uses: ranges() for the coarse learner, 0..100 for the full one, all 0 for the blind one. q0: starting values, (hitters, 24, 101,
    2, 2) indexed by the batch's hitters, or None for zeros. price: runs charged per bunt, per run (D273: DP's bunt price for
    the hitters the cap binds; 0 for a plain learner). Q is then in priced runs."""

    def __init__(self, env: BatchEnv, sees_belief, q0=None, omega=config.Q_OMEGA, eps=config.Q_EPSILON, gamma=config.GAMMA,
                 price=0.0):
        self.price = np.broadcast_to(np.asarray(price, float), env.n)
        self.env, self.omega, self.eps, self.gamma = env, omega, eps, gamma
        sees = np.asarray(sees_belief)
        self.row = (sees if sees.ndim == 2 else sees[:, None] * np.arange(env.nk)).astype(np.intp)
        if self.row.shape != (env.n, env.nk):
            raise ValueError("sees_belief must be one flag, or one row of belief indices, per run")
        self._flat, self._run = self.row.ravel(), np.arange(env.n) * env.nk
        self.shape = (env.S, env.nk, 2, 2)
        self.size = env.S * env.nk * 2                                             # states per run
        self.Q = np.zeros(env.n * self.size * 2) if q0 is None else np.array(q0[env.h], float).ravel()
        self.N = np.zeros(env.n * self.size * 2, np.int64)
        self.base = np.arange(env.n) * self.size
        self.allowed = env.bunt_allowed[env.h]

    def _index(self, state):
        s, k, f = state
        return (self.base + (s * self.env.nk + self._flat[self._run + k]) * 2 + f) * 2

    def train(self, pas: int, rng, episode: int = config.SEASON_PAS) -> None:
        """pas more PAs in every run, a whole number of episodes."""
        if pas % episode:
            raise ValueError("pas must be a whole number of episodes")
        env, Q, N, rows = self.env, self.Q, self.N, np.arange(self.env.n)
        n_start = int(np.searchsorted(env.envs[0].grid, config.PHASE4_START_B_MAX + 1e-9))
        for _ in range(pas // episode):
            x = env.reset(rng.integers(n_start, size=env.n), rng)
            i = self._index(x)
            can = self.allowed[rows, x[0]]
            q0, q1 = Q[i], Q[i + 1]
            for _ in range(episode):
                u = rng.random(env.n)                                                  # < eps/2: random bunt; < eps: random swing
                a = can & np.where(u < self.eps, u < self.eps / 2, q1 > q0)
                r, x = env.step(x, a, rng)
                r = r - self.price * a
                j = i + a
                N[j] += 1
                i = self._index(x)
                can = self.allowed[rows, x[0]]
                q0, q1 = Q[i], Q[i + 1]
                target = r + self.gamma * np.where(can & (q1 > q0), q1, q0)
                Q[j] += (target - Q[j]) / N[j] ** self.omega
                q0, q1 = Q[i], Q[i + 1]                                              # the update may have changed this state

    def table(self, run: int) -> np.ndarray:
        """Q[s, k, f, a] of one run; beliefs that share a row (blind and coarse learners) show the same values."""
        q = self.Q[run * self.size * 2:(run + 1) * self.size * 2].reshape(self.shape)
        return q[:, self.row[run]]

    def greedy(self, run: int) -> np.ndarray:
        """The learned policy pi[s, k, f] = P(bunt), 0 or 1, as dp.HitterMDP takes it. Ties: swing."""
        q = self.table(run)
        return (q[..., 1] > q[..., 0]).astype(float) * self.env.bunt_allowed[self.env.h[run]][:, None, None]


class OneRun:
    """The same learner for a single run, on HitterEnv with plain Python lists: faster than a small batch. q0: (24, 101, 2, 2)
    starting values or None for zeros."""

    def __init__(self, env, sees_belief: bool, q0=None, omega=config.Q_OMEGA, eps=config.Q_EPSILON, gamma=config.GAMMA):
        self.env, self.sees, self.omega, self.eps, self.gamma = env, int(sees_belief), omega, eps, gamma
        self.shape = (len(env.bunt_allowed), len(env.grid), 2, 2)
        self.Q = [0.0] * int(np.prod(self.shape)) if q0 is None else np.asarray(q0, float).ravel().tolist()
        self.N = [0] * len(self.Q)

    def train(self, pas: int, rng, episode: int = config.SEASON_PAS) -> None:
        """pas more PAs, a whole number of episodes."""
        if pas % episode:
            raise ValueError("pas must be a whole number of episodes")
        env, Q, N, omega, gamma, half, eps = self.env, self.Q, self.N, self.omega, self.gamma, self.eps / 2, self.eps
        step, random, can, sees, nk = env.step, rng.random, env.bunt_allowed.tolist(), self.sees, len(env.grid)
        starts = env.grid[env.grid <= config.PHASE4_START_B_MAX + 1e-9]
        for _ in range(pas // episode):
            x = env.reset(rng, b_start=float(starts[rng.integers(len(starts))]))
            i = ((x[0] * nk + x[1] * sees) * 2 + x[2]) * 2
            for _ in range(episode):
                a = 0
                if can[x[0]]:
                    u = random()
                    a = int(u < half if u < eps else Q[i + 1] > Q[i])
                r, x = step(x, a, rng)
                j = i + a
                i = ((x[0] * nk + x[1] * sees) * 2 + x[2]) * 2
                best = Q[i + 1] if can[x[0]] and Q[i + 1] > Q[i] else Q[i]
                N[j] += 1
                Q[j] += (r + gamma * best - Q[j]) * N[j] ** -omega

    def table(self) -> np.ndarray:
        q = np.array(self.Q).reshape(self.shape)
        return q if self.sees else np.broadcast_to(q[:, :1], self.shape)

    def greedy(self) -> np.ndarray:
        """The learned policy pi[s, k, f] = P(bunt), 0 or 1. Ties: swing."""
        q = self.table()
        return (q[..., 1] > q[..., 0]).astype(float) * self.env.bunt_allowed[:, None, None]
