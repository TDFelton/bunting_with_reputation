"""Phase 3 (PLAN 3.2-3.6): the transition kernel, exact policy evaluation, policy and value iteration, baselines.

One hitter's MDP. State (s, k, f): base-out s (24), belief index k on the b_f grid (101), alignment f (0 Normal,
1 Strategic). Action a: 0 swing away, 1 bunt. Inputs:
  R[s, k, f, a]  expected RE24 of the PA (runs)
  q[s]           P(next base-out = s), the hitter's lineup slot's 2026 distribution
  ps[k, s]       P(Strategic | next b_f = grid[k], next base-out s)
Transition: b_f' = (1 - rho) b_f + rho 1[bunt], capped at B_MAX, then stochastic rounding to the two neighboring grid
points with the mean kept exactly (K_a). Base-out and f are drawn fresh given b_f', so the future depends on k' only:
  W(k) = sum_{s, f} q(s) P(f | k, s) V(s, k, f),   V(s, k, f) = max_a R[s, k, f, a] + gamma (K_a W)(k).
For a fixed policy this is a 101-state linear system (I - gamma Pbar) W = rbar; tests check it against the full
4,848-state solve. Policies are arrays pi[s, k, f] = P(bunt) (0 or 1 for deterministic ones).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from buntrl import config


def kernel(grid: np.ndarray, rho: float) -> tuple[sp.csr_matrix, sp.csr_matrix, dict]:
    """K_0 and K_1 (101 x 101, rows sum to 1): the belief update after a swing (0) and a bunt (1), with stochastic
    rounding. Also how often the cap binds (rows whose unrounded b' exceeds the grid's top)."""
    out, cap = [], {}
    step = grid[1] - grid[0]
    for a in (0, 1):
        b = (1 - rho) * grid + rho * a
        capped = b > grid[-1] + 1e-12
        b = np.minimum(b, grid[-1])
        lo = np.clip(np.floor((b - grid[0]) / step + 1e-9).astype(int), 0, len(grid) - 1)
        hi = np.minimum(lo + 1, len(grid) - 1)
        w_hi = np.where(hi > lo, (b - grid[lo]) / step, 0.0)
        rows = np.r_[np.arange(len(grid)), np.arange(len(grid))]
        m = sp.csr_matrix((np.r_[1 - w_hi, w_hi], (rows, np.r_[lo, hi])), shape=(len(grid), len(grid)))
        out.append(m)
        cap[a] = int(capped.sum())
    return out[0], out[1], cap


class HitterMDP:
    """One hitter's MDP (see the module docstring). gamma defaults to config.GAMMA."""

    def __init__(self, R, q, ps, grid, rho, gamma=config.GAMMA, bunt_allowed=None):
        """bunt_allowed: (24,) bools; where False only swinging away is possible (D194). Default: allowed everywhere."""
        self.R, self.q, self.ps, self.grid, self.rho, self.gamma = (np.asarray(R, float), np.asarray(q, float),
                                                                    np.asarray(ps, float), grid, rho, gamma)
        self.allowed = (np.ones(self.R.shape[0], bool) if bunt_allowed is None else np.asarray(bunt_allowed, bool))
        self.allow = self.allowed[:, None, None].astype(float)            # broadcast over (s, k, f)
        self.K0, self.K1, self.cap_rows = kernel(grid, rho)
        # Weight of (s, f) given next k: w[k, s, f] = q(s) P(f | k, s).
        self.w = np.stack([self.q[None, :] * (1 - self.ps), self.q[None, :] * self.ps], axis=-1)

    def _pbar(self, pi: np.ndarray):
        """rbar (101,) and Pbar (101 x 101) of a policy pi[s, k, f] = P(bunt)."""
        piw = np.transpose(pi, (1, 0, 2)) * self.w                      # (k, s, f): weight on bunting
        bunt = piw.sum(axis=(1, 2))                                       # P(bunt | k), averaged over (s, f)
        rk = np.transpose(self.R, (1, 0, 2, 3))                           # (k, s, f, a)
        rbar = (self.w * ((1 - np.transpose(pi, (1, 0, 2))) * rk[..., 0] + np.transpose(pi, (1, 0, 2)) * rk[..., 1])).sum(axis=(1, 2))
        pbar = sp.diags(1 - bunt) @ self.K0 + sp.diags(bunt) @ self.K1
        return rbar, pbar.tocsr(), bunt

    def evaluate(self, pi: np.ndarray) -> dict:
        """Exact discounted values of policy pi: W[k], V[s, k, f] (runs)."""
        rbar, pbar, bunt = self._pbar(pi)
        W = spla.spsolve((sp.identity(self.K0.shape[0]) - self.gamma * pbar).tocsc(), rbar)
        cont = np.stack([self.K0 @ W, self.K1 @ W], axis=-1)              # (k, a)
        Q = self.R + self.gamma * cont[None, :, None, :]                  # (s, k, f, a)
        V = (1 - pi) * Q[..., 0] + pi * Q[..., 1]
        return {"W": W, "V": V, "Q": Q, "rbar": rbar, "pbar": pbar, "bunt_given_k": bunt}

    def policy_iteration(self, max_iter: int = 100) -> dict:
        """Howard's policy iteration from never-bunt. Ties keep the current action (no flip-flopping)."""
        pi = np.zeros(self.R.shape[:3])
        for it in range(1, max_iter + 1):
            ev = self.evaluate(pi)
            gain = ev["Q"][..., 1] - ev["Q"][..., 0]
            new = np.where(gain > config.DP_TIE_TOL, 1.0, np.where(gain < -config.DP_TIE_TOL, 0.0, pi)) * self.allow
            if np.array_equal(new, pi):
                return {"pi": pi, "iterations": it, **ev}
            pi = new
        raise RuntimeError("policy iteration did not converge")

    def value_iteration(self, eps: float = None, max_iter: int = 10_000_000) -> dict:
        """Value iteration on W (the cross-check). Stops when the largest change in W is below eps (1 - gamma) / (2 gamma),
        so the greedy policy is eps-optimal (Puterman 1994, ch. 6)."""
        eps = config.DP_VI_EPS if eps is None else eps
        tol = eps * (1 - self.gamma) / (2 * self.gamma)
        W = np.zeros(self.K0.shape[0])
        for it in range(1, max_iter + 1):
            Q = self.R + self.gamma * np.stack([self.K0 @ W, self.K1 @ W], axis=-1)[None, :, None, :]
            V = np.where(self.allow > 0, Q.max(axis=-1), Q[..., 0])
            W_new = (np.transpose(V, (1, 0, 2)) * self.w).sum(axis=(1, 2))
            delta = np.abs(W_new - W).max()
            W = W_new
            if delta < tol:
                Q = self.R + self.gamma * np.stack([self.K0 @ W, self.K1 @ W], axis=-1)[None, :, None, :]
                return {"W": W, "pi": (Q[..., 1] > Q[..., 0] + config.DP_TIE_TOL).astype(float) * self.allow, "iterations": it,
                        "last_change": float(delta)}
        raise RuntimeError("value iteration did not converge")

    # --- Baselines and summaries -------------------------------------------------------------------------------
    def never(self) -> np.ndarray:
        return np.zeros(self.R.shape[:3])

    def myopic(self) -> np.ndarray:
        """Bunt iff its immediate expected RE24 is higher (ties: swing)."""
        return (self.R[..., 1] > self.R[..., 0] + config.DP_TIE_TOL).astype(float) * self.allow

    def constant_rate(self, p: float) -> np.ndarray:
        """Bunt with probability p in every state where bunting is allowed."""
        return np.full(self.R.shape[:3], float(p)) * self.allow

    def frozen_optimal_W(self) -> np.ndarray:
        """V*_frozen: the optimal value when b_f never updates (K = identity); the myopic policy is then optimal, and
        W(k) = rbar_myopic(k) / (1 - gamma)."""
        rbar, _, _ = self._pbar(self.myopic())
        return rbar / (1 - self.gamma)

    def start_distribution(self, b_start: float) -> np.ndarray:
        """Stochastic rounding of a starting b_f onto the grid (mean kept)."""
        g = self.grid
        b = min(max(b_start, g[0]), g[-1])
        lo = int(np.clip(np.floor((b - g[0]) / (g[1] - g[0]) + 1e-9), 0, len(g) - 1))
        hi = min(lo + 1, len(g) - 1)
        d = np.zeros(len(g))
        w_hi = (b - g[lo]) / (g[1] - g[0]) if hi > lo else 0.0
        d[lo] += 1 - w_hi
        d[hi] += w_hi
        return d

    def season(self, pi: np.ndarray, b_start: float, pas: int = config.SEASON_PAS) -> dict:
        """Expected runs (RE24 sum, undiscounted) and bunts over `pas` PAs from b_start, by forward propagation of the
        distribution of k (the next PA's (s, f) are drawn fresh)."""
        rbar, pbar, bunt = self._pbar(pi)
        d = self.start_distribution(b_start)
        runs = bunts = 0.0
        pt = pbar.T.tocsr()
        for _ in range(pas):
            runs += float(d @ rbar)
            bunts += float(d @ bunt)
            d = pt @ d
        return {"runs": runs, "bunts": bunts, "end_distribution": d}

    def stationary(self, pi: np.ndarray) -> dict:
        """Long-run distribution of k under pi, its bunt rate and its mass at the grid's top (the cap)."""
        rbar, pbar, bunt = self._pbar(pi)
        vals, vecs = spla.eigs(pbar.T.tocsc(), k=1, which="LM")
        mu = np.abs(np.real(vecs[:, 0]))
        mu = mu / mu.sum()
        return {"mu": mu, "bunt_rate": float(mu @ bunt), "mass_at_cap": float(mu[-1]), "mean_b_f": float(mu @ self.grid)}

    def long_run(self, pi: np.ndarray, d0: np.ndarray, eps: float = config.LONG_RUN_EPS) -> dict:
        """D218: where the belief settles under pi STARTING FROM d0: mu = eps d0 (I - (1 - eps) Pbar)^-1, the Abel
        limit of the time-averaged distribution, which tends to the start-specific long-run distribution as eps -> 0.
        Unlike stationary(), it is well defined when the chain has several closed classes (e.g. a policy that stops
        bunting at low b_f, so b_f decays there, but keeps bunting at high b_f)."""
        rbar, pbar, bunt = self._pbar(pi)
        mu = eps * spla.spsolve((sp.identity(self.K0.shape[0]) - (1 - eps) * pbar).T.tocsc(), d0)
        mu = np.maximum(mu, 0.0)
        mu = mu / mu.sum()
        g = self.grid if len(self.grid) == len(mu) else np.tile(self.grid, len(mu) // len(self.grid))
        return {"mu": mu, "bunt_rate": float(mu @ bunt), "mass_at_cap": float(mu[-1]) if len(mu) == len(self.grid) else np.nan,
                "mean_b_f": float(mu @ g)}

    def discounted_bunt_rate(self, pi: np.ndarray, d0: np.ndarray) -> float:
        """(1 - gamma) sum_t gamma^t P(bunt at PA t) from start distribution d0: the bunt rate weighted the way the
        discounted value weights PAs. Exact (a linear solve with P(bunt | belief) as the 'reward')."""
        _, pbar, bunt = self._pbar(pi)
        x = spla.spsolve((sp.identity(self.K0.shape[0]) - self.gamma * pbar).tocsc(), bunt)
        return float((1 - self.gamma) * d0 @ x)


def capped_rates(m: HitterMDP, pi: np.ndarray, d0: np.ndarray) -> dict:
    """The two bunt rates D218's cap limits: discounted from d0, and long-run (stationary)."""
    return {"discounted": m.discounted_bunt_rate(pi, d0), "long_run": m.long_run(pi, d0)["bunt_rate"]}


def constrained_optimum_both(m: HitterMDP, d0: np.ndarray, cap: float, tol: float = config.BUNT_CAP_TOL,
                             planner: str = "optimal") -> dict:
    """D218 (Thomas, option 3): as constrained_optimum, but the price must keep BOTH the discounted rate from d0 and
    the long-run (stationary) rate at or below the cap. Bisection on max(discounted, long-run); at the end the mix of
    the two bracketing policies uses the largest q that keeps both rates at or below the cap (each rate is an average
    over runs, so it mixes linearly). Values in true runs, without the price.
    planner "myopic" (D232): the same cap on the myopic rule, bunt iff R(s, 1) - lam > R(s, 0), so the planning value
    (optimal - myopic) of a capped hitter compares two policies that both obey the cap."""
    def solve(lam):
        mp = HitterMDP(m.R - np.array([0.0, lam]), m.q, m.ps, m.grid, m.rho, m.gamma, m.allowed)
        mp.K0, mp.K1, mp.cap_rows = m.K0, m.K1, m.cap_rows
        pi = mp.myopic() if planner == "myopic" else mp.policy_iteration()["pi"]
        return pi, capped_rates(m, pi, d0)
    worst = lambda r: max(r.values())
    pi0, r0 = solve(0.0)
    if worst(r0) <= cap:
        W = m.evaluate(pi0)["W"]
        return dict(lam=0.0, binding=False, pi=pi0, pi_over=pi0, rates=r0, rates_over=r0, q=0.0, W=W,
                    v=float(d0 @ W), v_mix=float(d0 @ W), rates_mix=r0, unconstrained_rates=r0)
    lo, hi = 0.0, float(np.abs(m.R).max() * 2 + 1.0)
    pi_hi, r_hi = solve(hi)
    pi_lo, r_lo = pi0, r0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        pi_m, r_m = solve(mid)
        if worst(r_m) <= cap:
            hi, pi_hi, r_hi = mid, pi_m, r_m
        else:
            lo, pi_lo, r_lo = mid, pi_m, r_m
    qs = [(cap - r_hi[k]) / (r_lo[k] - r_hi[k]) for k in r_hi if r_lo[k] > cap and r_lo[k] > r_hi[k]]
    q = max(0.0, min(qs)) if qs else 0.0
    v_hi, v_lo = (float(d0 @ m.evaluate(p)["W"]) for p in (pi_hi, pi_lo))
    return dict(lam=hi, binding=True, pi=pi_hi, pi_over=pi_lo, rates=r_hi, rates_over=r_lo, q=q, W=m.evaluate(pi_hi)["W"],
                v=v_hi, v_mix=q * v_lo + (1 - q) * v_hi, rates_mix={k: q * r_lo[k] + (1 - q) * r_hi[k] for k in r_hi},
                unconstrained_rates=r0)


def best_capped_search(m: HitterMDP, d0: np.ndarray, cap: float, extra=(), n_prices: int = config.CAP_SEARCH_PRICES) -> dict:
    """D233 (Thomas, option 1): the best policy found that keeps BOTH bunt rates (discounted from d0, long-run from d0)
    at or below `cap`, for hitters where one bunt price is not enough (D232: the long-run rate is not a discounted
    quantity, so the Lagrangian bisection of constrained_optimum_both can miss better capped policies).

    Candidates: the optimal and the myopic policies of the priced MDP (reward - lam per bunt) at lam = 0 and
    n_prices prices spaced geometrically up to a price no bunt can pay, plus `extra` policies (e.g. both bisections'
    bracketing policies). Each candidate is scored exactly (value and both rates). The answer is the best single
    candidate or mix of two (follow pi_over with probability q for the whole run, else pi) that meets the cap; values
    and rates mix linearly. This is the best found, not a proven optimum. Values in true runs, without any price."""
    hi = float(np.abs(m.R).max() * 2 + 1.0)
    lams = np.concatenate([[0.0], np.geomspace(config.CAP_SEARCH_MIN_PRICE, hi, n_prices)])
    pols = list(extra)
    for lam in lams:
        mp = HitterMDP(m.R - np.array([0.0, lam]), m.q, m.ps, m.grid, m.rho, m.gamma, m.allowed)
        mp.K0, mp.K1, mp.cap_rows = m.K0, m.K1, m.cap_rows
        pols += [mp.policy_iteration()["pi"], mp.myopic()]
    seen, cand = set(), []
    for pi in pols:
        key = np.asarray(pi, float).tobytes()
        if key in seen:
            continue
        seen.add(key)
        W = m.evaluate(pi)["W"]
        r = capped_rates(m, pi, d0)
        cand.append((float(d0 @ W), np.array([r["discounted"], r["long_run"]]), pi, W))
    best = None
    for vb, rb, pb, Wb in cand:                     # pb: the part that meets the cap on its own
        if rb.max() > cap:
            continue
        if best is None or vb > best["v_mix"]:
            best = dict(pi=pb, pi_over=pb, q=0.0, v_mix=vb, rb=rb, ra=rb, W=Wb)
        for va, ra, pa, _ in cand:
            if va <= vb:
                continue                              # mixing in a lower-value policy never helps
            up = ra > rb + 1e-15
            q = min([1.0] + [float((cap - rb[k]) / (ra[k] - rb[k])) for k in range(2) if up[k]])
            q = max(0.0, q)
            v = q * va + (1 - q) * vb
            if v > best["v_mix"] + 1e-15:
                best = dict(pi=pb, pi_over=pa, q=q, v_mix=v, rb=rb, ra=ra, W=Wb)
    if best is None:                                  # cannot happen: never bunting meets any cap >= 0
        raise ValueError("no candidate meets the cap")
    rm = best["q"] * best["ra"] + (1 - best["q"]) * best["rb"]
    return dict(pi=best["pi"], pi_over=best["pi_over"], q=best["q"], v_mix=best["v_mix"], W=best["W"],
                v=float(d0 @ best["W"]), rates=dict(discounted=float(best["rb"][0]), long_run=float(best["rb"][1])),
                rates_mix=dict(discounted=float(rm[0]), long_run=float(rm[1])), candidates=len(cand))


def constrained_optimum(m: HitterMDP, d0: np.ndarray, cap: float, tol: float = config.BUNT_CAP_TOL) -> dict:
    """D205: the best policy whose discounted bunt rate from start distribution d0 is at most `cap`.

    Lagrangian method for a constrained MDP: charge a price lam (runs) per bunt, R[..., 1] - lam, and solve the priced
    MDP by policy iteration. The optimal bunt rate falls as lam rises, so bisection finds the smallest lam whose optimum
    meets the cap. Returns the deterministic policy at the upper end of the final bracket (rate <= cap, `pi`), the one
    at the lower end (rate > cap, `pi_over`), and the mix of the two that meets the cap exactly when the rate jumps
    across it: follow pi_over with probability q for the whole run, else pi (values and rates mix linearly, so this
    mix is the constrained optimum's value, Altman 1999). Values (`W`, `v`) are in true runs, without the price.
    If the unconstrained optimum already meets the cap, lam = 0 and q = 0."""
    def solve(lam):
        mp = HitterMDP(m.R - np.array([0.0, lam]), m.q, m.ps, m.grid, m.rho, m.gamma, m.allowed)
        mp.K0, mp.K1, mp.cap_rows = m.K0, m.K1, m.cap_rows           # same kernel (BothBeliefsMDP too)
        pi = mp.policy_iteration()["pi"]
        return pi, m.discounted_bunt_rate(pi, d0)
    pi0, r0 = solve(0.0)
    if r0 <= cap:
        W = m.evaluate(pi0)["W"]
        return dict(lam=0.0, binding=False, pi=pi0, pi_over=pi0, rate=r0, rate_over=r0, q=0.0, W=W,
                    v=float(d0 @ W), v_mix=float(d0 @ W), rate_mix=r0, unconstrained_rate=r0)
    lo, hi = 0.0, float(np.abs(m.R).max() * 2 + 1.0)                 # at hi a bunt costs more than any PA is worth
    pi_hi, r_hi = solve(hi)
    pi_lo, r_lo = pi0, r0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        pi_m, r_m = solve(mid)
        if r_m <= cap:
            hi, pi_hi, r_hi = mid, pi_m, r_m
        else:
            lo, pi_lo, r_lo = mid, pi_m, r_m
    v_hi, v_lo = (float(d0 @ m.evaluate(p)["W"]) for p in (pi_hi, pi_lo))
    q = (cap - r_hi) / (r_lo - r_hi) if r_lo > r_hi else 0.0
    return dict(lam=hi, binding=True, pi=pi_hi, pi_over=pi_lo, rate=r_hi, rate_over=r_lo, q=q, W=m.evaluate(pi_hi)["W"],
                v=v_hi, v_mix=q * v_lo + (1 - q) * v_hi, rate_mix=q * r_lo + (1 - q) * r_hi, unconstrained_rate=r0)


class BothBeliefsMDP(HitterMDP):
    """D171 / D195 bias check of design (c): both beliefs in the state. b_s moves at rho_s as b_f does at rho_f, each
    with its own stochastic rounding on the same grid (independent roundings, so the joint kernel is K_a^s (x) K_a^f).
    The belief pair (b_s = grid[j], b_f = grid[k]) is flattened to n = j * len(grid) + k, so every HitterMDP method
    (evaluation, policy and value iteration, baselines, frozen value, season) applies unchanged.
      R2[s, j, k, f, a]  expected RE24 (runs);  ps2[j, k, s]  P(Strategic | next beliefs, next base-out)."""

    def __init__(self, R2, q, ps2, grid, rho_f, rho_s, gamma=config.GAMMA, bunt_allowed=None):
        n = len(grid)
        R2, ps2 = np.asarray(R2, float), np.asarray(ps2, float)
        super().__init__(R2.reshape(R2.shape[0], n * n, 2, 2), q, ps2.reshape(n * n, R2.shape[0]), grid, rho_f, gamma,
                         bunt_allowed)
        Kf0, Kf1, cap_f = kernel(grid, rho_f)
        Ks0, Ks1, cap_s = kernel(grid, rho_s)
        self.rho_s = rho_s
        self.K0, self.K1 = sp.kron(Ks0, Kf0).tocsr(), sp.kron(Ks1, Kf1).tocsr()
        self.cap_rows = {"b_f": cap_f, "b_s": cap_s}

    def start_distribution(self, b_start) -> np.ndarray:
        """b_start = (b_f, b_s): each rounded stochastically onto the grid (means kept), joint = outer product."""
        b_f, b_s = b_start
        one = super().start_distribution
        return np.outer(one(b_s), one(b_f)).ravel()

    def stationary(self, pi):
        raise NotImplementedError("b_s mixes over ~1/rho_s PAs; use season() or discounted_bunt_rate() instead")

    def lift(self, pi_one: np.ndarray) -> np.ndarray:
        """A one-belief policy pi[s, k, f] as a policy here: it ignores b_s (the same action at every j)."""
        n = len(self.grid)
        return np.broadcast_to(pi_one[:, None, :, :], (pi_one.shape[0], n, n, 2)).reshape(pi_one.shape[0], n * n, 2)
