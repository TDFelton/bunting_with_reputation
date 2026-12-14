"""Phase 4 (PLAN 4.1): the environment the learners sample from. One hitter, the same MDP that dp.HitterMDP solves.

State (s, k, f): base-out index s (data.BASE_OUT_STATES), belief index k on the b_f grid, alignment f (0 Normal, 1
Strategic). Action a: 0 swing away, 1 bunt. One step is one plate appearance (PA):
  r   the PA's RE24 (runs), simulated pitch by pitch. Its mean is the DP reward R[s, k, f, a].
  k'  the belief update after a, stochastically rounded (the same matrices K0, K1 that DP uses)
  s'  the hitter's lineup-slot base-out distribution q (does not depend on a)
  f'  Strategic with probability ps[k', s'], at the NEW belief and base-out
The process never ends. A learner that cuts it after some number of PAs has hit a time limit, not a terminal state, so
it must still bootstrap from the next state (Pardo et al. 2018).

Speed: SimModels.sample_pa rebuilds the fitted pieces for every PA. Here pa_probs / bunt_probs build them once per hitter
(nothing is re-modeled) and they are stored as cumulative probabilities, so each pitch costs only a few uniform draws.
The draws themselves follow pa_chain.simulate step by step. What the pieces depend on: the zone mix on k and the count;
swing, take and swing result on the hitter; the ball-in-play class on s, f and zone; the bunt pieces on s, and the
fair-bunt class also on f and k.
"""
from bisect import bisect_right

import numpy as np
import pandas as pd

from buntrl import config
from buntrl.bip import BIP_CLASSES
from buntrl.bunts import BUNT_CLASSES
from buntrl.data import BASE_OUT_STATES
from buntrl.dp import HitterMDP
from buntrl.mdp import FS
from buntrl.pa_chain import (BB, BIP0, BUNT0, HBP, K, KB, N_COUNTS, N_ZONES, BuntProbs, PitchProbs, SimModels, _next,
                             count_index, ending_values)

START_COUNT = count_index(0, 0)
AFTER_BALL = [_next(c, True) for c in range(N_COUNTS)]       # next count index; None: a walk
AFTER_STRIKE = [_next(c, False) for c in range(N_COUNTS)]    # None: a strikeout (a two-strike swinging foul stays put)


def _cdf(p) -> list:
    """Cumulative probabilities along the last axis as nested lists, for bisect_right(cdf, u) with u uniform on [0, 1).
    From the last class with positive probability on, the value is exactly 1, so rounding error can't select a class
    that has probability 0."""
    p = np.asarray(p, float)
    if not np.allclose(p.sum(axis=-1), 1.0, atol=1e-6):
        raise ValueError("probabilities do not sum to 1")
    c = np.cumsum(p / p.sum(axis=-1, keepdims=True), axis=-1)
    mass_left = np.flip(np.cumsum(np.flip(p, -1), axis=-1), -1) - p          # probability after each class
    return np.where(mass_left <= 0, 1.0, c).tolist()


def load_sim(version: str) -> SimModels:
    """The fitted simulator of an MDP version, loaded exactly as scripts/phase3_mdp_inputs.py loads it."""
    p = config.MDP_VERSION_PIECES[version]
    return SimModels.load(zone_mix_file=getattr(config, p["zone"]), bunt_success=p["bunt_success"],
                          bunt_speed=p.get("bunt_speed", False), bunt_safe_pooled=p.get("bunt_safe_pooled", False),
                          power_lineup=p.get("power_lineup", False))


class HitterEnv:
    """One hitter's environment. version: an MDP version in config.MDP_VERSION_PIECES; batter: his MLBAM id.
    sim, inputs: load_sim(version) and np.load of the version's inputs, to share between several hitters.
    Every random draw uses the rng (numpy Generator) passed in; the environment itself keeps no state, so one instance
    can serve several independent streams."""

    def __init__(self, version: str, batter: int, sim: SimModels = None, inputs=None):
        pieces = config.MDP_VERSION_PIECES[version]
        if pieces["belief"] != "window" or pieces.get("bunt_situations"):
            raise ValueError(f"version {version} is not supported: window-belief versions with the usual bunt states only")
        self.version = version
        inputs = np.load(config.MDP_INPUTS_FILE[version]) if inputs is None else inputs
        hitters = pd.read_parquet(config.MDP_HITTERS_FILE[version])
        self.row = int(np.flatnonzero(hitters["batter"].to_numpy() == batter)[0])          # his row in inputs and policies
        self.hitter = hitters.iloc[self.row].to_dict()
        self.sim = (sim or load_sim(version)).for_hitter(self.hitter)       # his own power and lineup values, if the version has them
        if pieces.get("safe_skill") and "theta_safe" not in self.hitter:
            raise ValueError(f"version {version} needs theta_safe")
        self.grid, self.zone = inputs["b_grid"], inputs["zone"][self.row]
        q = inputs["q_slot"][list(inputs["slots"]).index(self.hitter["slot"])]
        self.bunt_allowed = np.array([s not in config.no_bunt_states(version) for s in BASE_OUT_STATES])
        # The exact MDP DP solved: used for the transition matrices here and to grade learners.
        self.mdp = HitterMDP(inputs["rewards"][self.row], q, inputs["p_strategic"][self.row], self.grid,
                             1.0 / config.belief_window(version), bunt_allowed=self.bunt_allowed)
        self._build_tables()

    # --- The fitted pieces ----------------------------------------------------------------------------------------
    def _skills(self) -> dict:
        return {k: float(self.hitter[k]) for k in ("theta_fair", "theta_safe") if k in self.hitter}

    def pa_probs(self, s: int, k: int, f: int) -> tuple[PitchProbs, BuntProbs]:
        """The simulator's pieces for one PA in state (s, k, f), with every input this version uses."""
        h = self.hitter
        return self.sim.pa_probs(BASE_OUT_STATES[s], FS[f], self.zone[k], h["speed"], h["xwoba"], h["theta_swing"],
                                 h["theta_result"], b_f=float(self.grid[k]), **self._skills())

    def _build_tables(self) -> None:
        nk, h, m = len(self.grid), self.hitter, self.mdp
        by_count = lambda cells: np.swapaxes(np.reshape(cells, (N_ZONES, N_COUNTS, -1)), 0, 1)      # [count, zone, class]
        self._zone = _cdf(self.zone)                                                               # [k][count]
        self._bip, self._first, self._attempt, self._after, self._fair, self._value = [], [], [], [], [], []
        for s, state in enumerate(BASE_OUT_STATES):
            at_k0 = [self.pa_probs(s, 0, f) for f in (0, 1)]
            pp, bp = at_k0[0]
            if s == 0:                                                           # these don't depend on the state
                self._swing = by_count(pp.swing)[..., 0].tolist()
                self._take, self._result = _cdf(by_count(pp.take)), _cdf(by_count(pp.result))
            self._bip.append([_cdf(p.bip) for p, _ in at_k0])                                      # [s][f][zone]
            self._value.append(self._ending_draws(state))
            if not self.bunt_allowed[s]:
                for t in (self._first, self._attempt, self._after, self._fair):
                    t.append(None)
                continue
            self._first.append(_cdf(bp.first_count))
            self._attempt.append(_cdf(by_count(bp.attempt)))
            self._after.append(_cdf(by_count(bp.after)))
            self._fair.append([[_cdf(self.sim.bunt_probs(state, FS[f], h["speed"], float(self.grid[k]), xwoba=h["xwoba"],
                                                         **self._skills()).fair_class) for k in range(nk)] for f in (0, 1)])
        # Transitions. Each row of K0 / K1 has at most two grid points: (lower k', P(upper)), the upper being lower + 1.
        self._next_k = []
        for M in (m.K0.toarray(), m.K1.toarray()):
            lo = (M > 0).argmax(axis=1)
            p_hi = np.where(lo + 1 < nk, M[np.arange(nk), np.minimum(lo + 1, nk - 1)], 0.0)
            if not np.allclose(M[np.arange(nk), lo] + p_hi, 1.0):
                raise ValueError("a belief update reaches more than two neighboring grid points")
            self._next_k.append(list(zip(lo.tolist(), p_hi.tolist())))
        self._q, self._ps = _cdf(m.q), m.ps.tolist()

    def _ending_draws(self, state: str) -> list:
        """Per ending (pa_chain.ENDINGS order): a run value (runs) if it is fixed, else (run values, cumulative
        probabilities) of its runner-advancement row. None where the data has no row (the ending can't happen here)."""
        sim = self.sim
        fixed = ending_values(state, sim.re24, sim.bip_values, sim.bunt_values)
        out = [float(fixed[e]) for e in (K, BB, HBP, KB)]
        for rows, classes in ((sim.bip_rows, BIP_CLASSES), (sim.bunt_rows, BUNT_CLASSES)):
            for c in classes:
                row = rows.get((state, c))
                out.append(None if row is None else ((row[0] - sim.re24[state]).tolist(), _cdf(row[1])))
        return out

    # --- Sampling -------------------------------------------------------------------------------------------------
    def sample_ending(self, s: int, k: int, f: int, a: int, rng, log: list = None) -> int:
        """One PA pitch by pitch (the process of pa_chain.simulate): its ending index. log, optional: a list that
        receives each pitch's (count index, zone index)."""
        if a and not self.bunt_allowed[s]:
            raise ValueError(f"no bunt action in {BASE_OUT_STATES[s]}")
        u, zones = rng.random, self._zone[k]
        c = bisect_right(self._first[s], u()) if a else START_COUNT       # a bunt PA starts at its first attempt's count
        attempt, failed_before = bool(a), False
        while True:
            z = bisect_right(zones[c], u())
            if log is not None:
                log.append((c, z))
            if failed_before:                                              # after a failed attempt: bunt, take or swing
                act = bisect_right(self._after[s][c][z], u())
                attempt, swing = act == 0, act == 2
            elif not a:
                swing = u() < self._swing[c][z]
            if attempt:
                if bisect_right(self._attempt[s][c][z], u()) == 0:        # fair; else foul or missed, a strike
                    return BUNT0 + bisect_right(self._fair[s][f][k], u())
                c = AFTER_STRIKE[c]
                if c is None:
                    return KB
                failed_before = True
            elif swing:
                j = bisect_right(self._result[c][z], u())                 # whiff, foul, in play
                if j == 2:
                    return BIP0 + bisect_right(self._bip[s][f][z], u())
                n = AFTER_STRIKE[c]
                if n is not None:
                    c = n
                elif j == 0:
                    return K                                                # a two-strike foul keeps the count
            else:
                j = bisect_right(self._take[c][z], u())                   # ball, called strike, hit-by-pitch
                if j == 2:
                    return HBP
                c = AFTER_STRIKE[c] if j else AFTER_BALL[c]
                if c is None:
                    return K if j else BB

    def run_value(self, s: int, ending: int, rng) -> float:
        """The RE24 (runs) of this ending from base-out s, with runner advancement drawn where it is random."""
        v = self._value[s][ending]
        if type(v) is float:
            return v
        return v[0][bisect_right(v[1], rng.random())]

    def next_state(self, k: int, a: int, rng) -> tuple:
        """(s', k', f') after action a at belief index k."""
        lo, p_hi = self._next_k[a][k]
        k2 = lo + 1 if rng.random() < p_hi else lo
        s2 = bisect_right(self._q, rng.random())
        return s2, k2, int(rng.random() < self._ps[k2][s2])

    def step(self, state: tuple, a: int, rng) -> tuple:
        """One PA: (reward in runs, next state)."""
        s, k, f = state
        return self.run_value(s, self.sample_ending(s, k, f, a, rng), rng), self.next_state(k, a, rng)

    def reset(self, rng, b_start: float = None) -> tuple:
        """A starting state. b_start: the starting b_f (default: his own entering 2026), rounded stochastically onto the
        grid as DP does; base-out and alignment are then drawn as after any PA."""
        d = self.mdp.start_distribution(self.hitter["b_f_start"] if b_start is None else b_start)
        k = bisect_right(_cdf(d), rng.random())
        s = bisect_right(self._q, rng.random())
        return s, k, int(rng.random() < self._ps[k][s])


# --- Many runs at once --------------------------------------------------------------------------------------------------
# Pitch outcomes. A swing-away pitch uses the first six, an attempt the last two, a pitch after a failed attempt all eight.
BALL, CALLED, HIT_BATTER, WHIFF, FOUL, IN_PLAY, FAIR_BUNT, FAILED_BUNT = range(8)
N_OUT = N_ZONES * 8                      # a pitch is one joint draw of (zone, outcome): category = zone x 8 + outcome
# How a PA can end (a pitch's next node, after all the (mode, count) nodes); a ball in play remembers its zone.
END_K, END_BB, END_HBP, END_KB, END_FAIR, END_IN_PLAY = range(6)
N_ENDS = END_IN_PLAY + N_ZONES
END_CODE = np.array([K, BB, HBP, KB] + [0] * (1 + N_ZONES))       # pa_chain.ENDINGS index; fair bunts and balls in play: drawn


def _alias(p) -> tuple[np.ndarray, np.ndarray]:
    """Alias tables (Walker 1977) for categorical draws over the last axis: flattened (rows x classes) keep-probabilities
    and alternative classes. A draw takes one uniform u: j = floor(u n); keep j if the fraction is below keep[row, j],
    else take alt[row, j]. Exactly the same distribution as drawing from p, at a cost that doesn't depend on n."""
    p = np.asarray(p, float)
    n = p.shape[-1]
    if not np.allclose(p.sum(axis=-1), 1.0, atol=1e-6):
        raise ValueError("probabilities do not sum to 1")
    q = (p / p.sum(axis=-1, keepdims=True)).reshape(-1, n) * n
    keep, alt = np.ones_like(q), np.tile(np.arange(n), (len(q), 1))
    rows, done = np.arange(len(q)), np.zeros(q.shape, bool)
    for _ in range(n - 1):              # give the smallest open column its probability, topped up by the largest
        lo = np.where(done, np.inf, q).argmin(axis=1)
        done[rows, lo] = True
        hi = np.where(done, -np.inf, q).argmax(axis=1)
        keep[rows, lo], alt[rows, lo] = np.minimum(q[rows, lo], 1.0), hi
        q[rows, hi] -= 1.0 - np.minimum(q[rows, lo], 1.0)
    return keep.ravel(), alt.ravel()


def _pick(table, row, n, rng):
    keep, alt = table
    u = rng.random(len(row)) * n
    j = u.astype(np.intp)
    i = row * n + j
    return np.where(u - j < keep[i], j, alt[i])


def _transitions(groups: int) -> np.ndarray:
    """(nodes x N_OUT): where each (zone, outcome) leads. Modes: 0 swinging away, 1 + g an attempt, 1 + groups + g a pitch after
    a failed attempt, g = the base-out state's bunt-situation group. The ending nodes lead to themselves."""
    modes = 1 + 2 * groups
    n = modes * N_COUNTS
    t = np.zeros((n + N_ENDS, N_OUT), np.intp)
    for mode in range(modes):
        after = mode if mode == 0 or mode > groups else mode + groups     # a bunt PA is 'after' once an attempt has failed
        for c in range(N_COUNTS):
            node = lambda nxt, end: n + end if nxt is None else after * N_COUNTS + nxt
            b, st = AFTER_BALL[c], AFTER_STRIKE[c]
            for z in range(N_ZONES):
                t[mode * N_COUNTS + c, z * 8:z * 8 + 8] = [node(b, END_BB), node(st, END_K), n + END_HBP, node(st, END_K),
                                                           node(c if st is None else st, None), n + END_IN_PLAY + z,
                                                           n + END_FAIR, node(st, END_KB)]
    t[n:] = np.arange(n, n + N_ENDS)[:, None]
    return t


class BatchEnv:
    """The same environment as HitterEnv for many independent runs side by side (numpy arrays). envs: the hitters' HitterEnv;
    hitter: each run's index into envs. States are three arrays (s, k, f). Every PA is simulated pitch by pitch: each
    pitch is one draw of its zone and result together (their exact joint distribution), until every run's PA has ended.
    One rng serves the whole batch, so results are reproducible for a fixed seed and batch, not run by run."""

    def __init__(self, envs: list, hitter: np.ndarray):
        self.envs, self.h, self.n = envs, np.asarray(hitter, np.intp), len(hitter)
        m, S, nk = [e.mdp for e in envs], len(BASE_OUT_STATES), len(envs[0].grid)
        self.S, self.nk, self.bunt_allowed = S, nk, np.stack([e.bunt_allowed for e in envs])
        diff = lambda t: np.diff(np.asarray(t), axis=-1, prepend=0.0)
        if any(e.version != envs[0].version for e in envs):
            raise ValueError("the hitters of a batch must share one MDP version")
        # Base-out states whose attempt and after-attempt cells are the same share a group (the bunt situations, D144).
        e0, keys, self._group = envs[0], [], np.zeros(S, np.intp)
        for s in np.flatnonzero(e0.bunt_allowed):
            key = (e0._attempt[s], e0._after[s])
            if key not in keys:
                keys.append(key)
            self._group[s] = keys.index(key)
        G = len(keys)
        self._groups, self._live = G, (1 + 2 * G) * N_COUNTS                    # nodes below _live: the PA goes on
        self._nodes = self._live + N_ENDS
        # P(zone, outcome) at [hitter, k, node]; the ending nodes' rows are never left.
        joint = np.zeros((len(envs), nk, self._nodes, N_OUT))
        joint[:, :, self._live:, 0] = 1.0
        bip = np.empty((len(envs), S, 2, N_ZONES, len(BIP_CLASSES)))
        fair = np.zeros((len(envs), S, 2, nk, len(BUNT_CLASSES)))
        fair[..., 0] = 1.0
        first = np.zeros((S, N_COUNTS))
        first[:, 0] = 1.0
        for i, e in enumerate(envs):
            sw, take, res = np.asarray(e._swing)[..., None], diff(e._take), diff(e._result)
            out = np.zeros((1 + 2 * G, N_COUNTS, N_ZONES, 8))
            out[0, ..., :3], out[0, ..., 3:6] = (1 - sw) * take, sw * res
            bip[i] = diff(e._bip)
            for s in np.flatnonzero(e.bunt_allowed):
                at, af, g = diff(e._attempt[s]), diff(e._after[s]), self._group[s]
                new = np.zeros((2, N_COUNTS, N_ZONES, 8))
                new[0, ..., FAIR_BUNT], new[0, ..., FAILED_BUNT] = at[..., 0], at[..., 1] + at[..., 2]
                new[1, ..., :3], new[1, ..., 3:6] = af[..., 1:2] * take, af[..., 2:3] * res
                new[1, ..., 6:] = af[..., :1] * new[0, ..., 6:]
                if out[1 + g].any() and not np.array_equal(out[[1 + g, 1 + G + g]], new):
                    raise ValueError("base-out states of one group have different bunt cells")
                out[1 + g], out[1 + G + g] = new
                if e._first[s] != e0._first[s]:
                    raise ValueError("first-attempt counts differ between hitters")
                fair[i, s], first[s] = diff(e._fair[s]), diff(e._first[s])
            joint[i, :, : self._live] = (e.zone[:, None, :, :, None] * out[None]).reshape(nk, self._live, N_OUT)
        self._pitch, self._bip, self._fair, self._first = _alias(joint), _alias(bip), _alias(fair), _alias(first)
        # Run values [hitter, s, ending, outcome] (per hitter: the lineup behind him, D255); an ending that can't happen has value NaN, so drawing it would show.
        n_end = len(envs[0]._value[0])
        rows = [([v], [1.0]) if isinstance(v, float) else ([np.nan], [1.0]) if v is None else (v[0], diff(v[1]))
                for e in envs for s in range(S) for v in e._value[s]]
        self._width, self._n_end = max(len(v) for v, _ in rows), n_end
        val, p = np.zeros((len(rows), self._width)), np.zeros((len(rows), self._width))
        for i, (v, pr) in enumerate(rows):
            val[i, : len(v)], p[i, : len(v)] = v, pr
        self._val, self._adv = val.ravel(), _alias(p)
        self._next_node = _transitions(G).ravel()
        lo_p = np.array([e._next_k for e in envs])                             # [hitter, action, k, (lower k', P(upper))]
        self._lo, self._p_hi = lo_p[..., 0].astype(np.intp).ravel(), lo_p[..., 1].ravel()
        self._q = _alias(np.stack([x.q for x in m]))
        self._ps = np.stack([x.ps for x in m]).ravel()

    def _situation(self, k2, rng):
        """Base-out and alignment at the new belief."""
        s2 = _pick(self._q, self.h, self.S, rng)
        return s2, k2, (rng.random(self.n) < self._ps[(self.h * self.nk + k2) * self.S + s2]).astype(np.intp)

    def reset(self, k, rng):
        """Starting states at the given belief indices (one per run)."""
        return self._situation(np.asarray(k, np.intp), rng)

    def step(self, state, a, rng, log: list = None):
        """One PA in every run: rewards (runs) and the next state. a: 0/1 per run, 1 only where a bunt is allowed."""
        s, k, f = state
        a = np.asarray(a, np.intp)
        if (a[~self.bunt_allowed[self.h, s]] != 0).any():
            raise ValueError("a bunt was asked for where there is none")
        node = np.full(self.n, START_COUNT, np.intp)
        b = np.flatnonzero(a)
        if len(b):
            node[b] = (1 + self._group[s[b]]) * N_COUNTS + _pick(self._first, s[b], N_COUNTS, rng)
        on, nd, hk, pitch = None, node, (self.h * self.nk + k) * self._nodes, 0
        while True:
            o = _pick(self._pitch, hk + nd, N_OUT, rng)
            if log is not None:
                i = np.flatnonzero(nd < self._live)
                log.append((i if on is None else on[i], nd[i] % N_COUNTS, o[i] // 8))
            nd = self._next_node[nd * N_OUT + o]
            pitch += 1
            if pitch < 4:                                # hardly any batch is done before the fourth pitch: no bookkeeping yet
                continue
            go = np.flatnonzero(nd < self._live)
            if on is None:
                node = nd
            else:
                node[on] = nd
            if not len(go):
                break
            on, nd, hk = go if on is None else on[go], nd[go], hk[go]
        e = node - self._live
        ending = END_CODE[e]
        w = np.flatnonzero(e >= END_IN_PLAY)
        ending[w] = BIP0 + _pick(self._bip, ((self.h[w] * self.S + s[w]) * 2 + f[w]) * N_ZONES + e[w] - END_IN_PLAY,
                                 len(BIP_CLASSES), rng)
        w = np.flatnonzero(e == END_FAIR)
        if len(w):
            ending[w] = BUNT0 + _pick(self._fair, ((self.h[w] * self.S + s[w]) * 2 + f[w]) * self.nk + k[w], len(BUNT_CLASSES), rng)
        row = (self.h * self.S + s) * self._n_end + ending
        r = self._val[row * self._width + _pick(self._adv, row, self._width, rng)]
        i = (self.h * 2 + a) * self.nk + k
        k2 = self._lo[i] + (rng.random(self.n) < self._p_hi[i])
        self.last_ending = ending
        return r, self._situation(k2, rng)
