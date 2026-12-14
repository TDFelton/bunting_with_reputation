"""Phase 4 (PLAN 4.1): env.HitterEnv samples the same MDP that dp.HitterMDP solves."""
import sys

import numpy as np
import pandas as pd
import pytest

from buntrl import config
from buntrl.data import BASE_OUT_STATES
from buntrl.env import HitterEnv, _cdf, load_sim
from buntrl.pa_chain import ENDINGS, bunt, ending_values, expected_re24, swing_away

FULL, OWN = "depth35_full_no3", "depth35_skill_no3"     # full credit (main until D257) and own record (has theta_safe)
MAIN = "depth35_full_pl200_no3"                         # main since D257: power, lineup, 200-PA memory
RALEY, HINDS, HAMILTON = 670042, 677956, 666152     # checked against the hitters file in test_hitters_are_who_we_think
Z = 4.0                                             # Monte Carlo checks allow 4 standard errors

CASES_HITTERS = [(MAIN, RALEY), (MAIN, HINDS), (FULL, RALEY), (FULL, HINDS), (OWN, RALEY)]      # Raley's own-record theta_safe is well away from 0

if not all(p[v].exists() for p in (config.MDP_INPUTS_FILE, config.MDP_HITTERS_FILE) for v in (MAIN, FULL, OWN)):
    pytest.skip("depth35 inputs not built", allow_module_level=True)


@pytest.fixture(scope="module")
def envs():
    shared = {v: dict(sim=load_sim(v), inputs=dict(np.load(config.MDP_INPUTS_FILE[v]))) for v in (MAIN, FULL, OWN)}
    return {(v, b): HitterEnv(v, b, **shared[v]) for v, b in CASES_HITTERS}


def test_hitters_are_who_we_think():
    full, own = (pd.read_parquet(config.MDP_HITTERS_FILE[v]).set_index("batter") for v in (FULL, OWN))
    assert full.loc[RALEY, "name"] == "Raley, Luke" and full.loc[HINDS, "name"] == "Hinds, Rece"
    assert "theta_safe" not in full and own.loc[RALEY, "theta_safe"] > 0.5


def test_cdf_never_selects_a_class_with_probability_zero():
    c = _cdf([0.0, 0.1, 0.2, 0.7, 0.0])
    assert c[0] == 0.0 and c[3] == 1.0 and c[4] == 1.0            # bisect_right(c, u) is 1, 2 or 3 for u in [0, 1)
    with pytest.raises(ValueError):
        _cdf([0.5, 0.4])


def test_belief_rate_is_the_one_dp_used(envs):
    sys.path.insert(0, str(config.ROOT / "scripts"))
    from phase3_mdp_inputs import mdp_rho_f
    assert all(e.mdp.rho == mdp_rho_f(v) for (v, _), e in envs.items())
    assert envs[MAIN, RALEY].mdp.rho == 1 / 200 and envs[FULL, RALEY].mdp.rho == 1 / 300


def test_main_version_gives_each_hitter_his_own_run_values(envs):
    """Lineup (D255): the two hitters' run values differ, so a batch must not share one table. Older versions share them."""
    for v, same in ((MAIN, False), (FULL, True)):
        a, b = envs[v, RALEY], envs[v, HINDS]
        assert (a.hitter.get("lineup_xwoba", 0) == b.hitter.get("lineup_xwoba", 0)) == same and a.sim.re24.equals(b.sim.re24) == same


def _exact(env, s, k, f, a) -> dict:
    """The exact chain from the environment's stored tables (cumulative probabilities turned back into probabilities)."""
    pp, bp = env.pa_probs(s, k, f)
    cells = lambda t: np.swapaxes(np.diff(np.asarray(t), axis=-1, prepend=0.0), 0, 1).reshape(48, -1)
    flat = lambda t: np.diff(np.asarray(t), axis=-1, prepend=0.0)
    pp = type(pp)(zone=flat(env._zone[k]), swing=np.asarray(env._swing).T.ravel(), take=cells(env._take),
                  result=cells(env._result), bip=flat(env._bip[s][f]))
    if a == 0:
        return swing_away(pp)
    return bunt(pp, type(bp)(first_count=flat(env._first[s]), attempt=cells(env._attempt[s]), after=cells(env._after[s]),
                             fair_class=flat(env._fair[s][f][k])))


@pytest.mark.parametrize("who", CASES_HITTERS)
def test_stored_tables_give_the_dp_rewards_exactly(envs, who):
    """No sampling: solving the chain with the stored tables reproduces R[s, k, f, a] for every base-out state, both
    alignments, both actions and several beliefs. A missing input (b_f, theta_fair, theta_safe) would show up here."""
    env, sim = envs[who], envs[who].sim
    for s, state in enumerate(BASE_OUT_STATES):
        values = ending_values(state, sim.re24, sim.bip_values, sim.bunt_values)
        for k in (0, 3, 20, 100):
            for f in (0, 1):
                for a in (0, 1) if env.bunt_allowed[s] else (0,):
                    r = _exact(env, s, k, f, a)
                    e = np.where(r["endings"] < 1e-14, 0.0, r["endings"])
                    assert abs(expected_re24(e, values) - env.mdp.R[s, k, f, a]) < 1e-9


def test_stored_advancement_draws_have_the_right_means(envs):
    env, sim = envs[FULL, RALEY], envs[FULL, RALEY].sim
    for s, state in enumerate(BASE_OUT_STATES):
        values = ending_values(state, sim.re24, sim.bip_values, sim.bunt_values)
        for v, target in zip(env._value[s], values):
            if v is None:
                assert np.isnan(target)
            else:
                mean = v if isinstance(v, float) else float(np.dot(v[0], np.diff(v[1], prepend=0.0)))
                assert abs(mean - target) < 1e-9


CASES = [("___ 0", 3, 0), ("1__ 1", 10, 1), ("12_ 0", 40, 0), ("_2_ 2", 6, 1)]      # base-out, b_f index, alignment


@pytest.mark.parametrize("who", CASES_HITTERS)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("a", [0, 1])
def test_sampled_rewards_endings_and_zones_match(envs, who, case, a):
    """Mean sampled reward = DP reward; ending frequencies = the exact chain's; zone shares at each count = the zone mix."""
    env, (state, k, f) = envs[who], case
    s, n, rng = BASE_OUT_STATES.index(state), 40_000, np.random.default_rng(101 + a)
    log, endings, r = [], np.empty(n, int), np.empty(n)
    for i in range(n):
        endings[i] = env.sample_ending(s, k, f, a, rng, log)
        r[i] = env.run_value(s, endings[i], rng)
    assert abs(r.mean() - env.mdp.R[s, k, f, a]) < Z * r.std(ddof=1) / np.sqrt(n)
    pp, bp = env.pa_probs(s, k, f)
    exact = swing_away(pp) if a == 0 else bunt(pp, bp)
    e = exact["endings"]
    freq = np.bincount(endings, minlength=len(ENDINGS)) / n
    assert (np.abs(freq - e) <= Z * np.sqrt(e * (1 - e) / n) + 2 / n).all()           # 2/n: very rare endings
    assert abs(len(log) / n - exact["pitches"]) < 0.02 * exact["pitches"]
    c, z = np.array(log).T
    pitches = np.bincount(c * 4 + z, minlength=48).reshape(12, 4)
    for j in np.flatnonzero(pitches.sum(axis=1) >= 500):
        m, p = pitches[j].sum(), env.zone[k, j]
        assert (np.abs(pitches[j] / m - p) < Z * np.sqrt(p * (1 - p) / m)).all()


@pytest.mark.parametrize("a", [0, 1])
@pytest.mark.parametrize("k", [0, 7, 100])
def test_next_states_match_the_kernel(envs, a, k):
    env, n, rng = envs[FULL, RALEY], 100_000, np.random.default_rng(7)
    m = env.mdp
    s2, k2, f2 = np.array([env.step((0, k, 0), a, rng)[1] for _ in range(n)]).T
    pk = np.asarray((m.K1 if a else m.K0)[k].todense()).ravel()
    for got, p in ((np.bincount(k2, minlength=101) / n, pk), (np.bincount(s2, minlength=24) / n, m.q)):
        assert (got[p == 0] == 0).all()
        assert (np.abs(got - p) <= Z * np.sqrt(p * (1 - p) / n) + 1e-12).all()
    for s in range(24):                                          # alignment, at the new belief and base-out
        for kk in np.flatnonzero(pk):
            at = (s2 == s) & (k2 == kk)
            if at.sum() >= 500:
                p = m.ps[kk, s]
                assert abs(f2[at].mean() - p) < Z * np.sqrt(p * (1 - p) / at.sum())


def test_stored_transitions_equal_the_kernel_exactly(envs):
    env = envs[FULL, RALEY]
    for a, K in enumerate((env.mdp.K0, env.mdp.K1)):
        M = np.zeros((101, 101))
        for k, (lo, p) in enumerate(env._next_k[a]):
            M[k, lo] += 1 - p
            M[k, min(lo + 1, 100)] += p
        assert np.allclose(M, K.toarray(), atol=1e-12)


def test_no_bunt_where_the_version_has_none(envs):
    env, rng = envs[FULL, RALEY], np.random.default_rng(0)
    off = [s for s, st in enumerate(BASE_OUT_STATES) if st in config.no_bunt_states(FULL)]
    assert len(off) == 12 and all(BASE_OUT_STATES[s][2] == "3" for s in off)
    for s in range(24):
        if s in off:
            with pytest.raises(ValueError):
                env.step((s, 3, 0), 1, rng)
        else:
            env.step((s, 3, 0), 1, rng)


def test_the_same_seed_gives_the_same_sequence(envs):
    env = envs[FULL, RALEY]

    def run(seed):
        rng, out = np.random.default_rng(seed), []
        x = env.reset(rng)
        for t in range(500):
            r, x = env.step(x, int(env.bunt_allowed[x[0]] and t % 5 == 0), rng)
            out.append((r, x))
        return out
    assert run(3) == run(3) and run(3) != run(4)


def test_reset_keeps_the_starting_belief_mean(envs):
    env, rng = envs[FULL, RALEY], np.random.default_rng(2)
    b = np.array([env.grid[env.reset(rng)[1]] for _ in range(20_000)])
    assert abs(b.mean() - env.hitter["b_f_start"]) < Z * b.std() / np.sqrt(len(b)) + 1e-9
    assert {env.grid[env.reset(rng, b_start=0.3)[1]] for _ in range(50)} == {0.3}


@pytest.mark.parametrize("who", CASES_HITTERS)
def test_a_long_run_matches_exact_policy_evaluation(envs, who):
    """Under the optimal policy, r + gamma V(s') - V(s) has mean zero at every PA if V is the policy's exact value in this
    environment (the Bellman equation), so its average over a long run must be 0 within error: overall, and separately
    for bunt and swing PAs. The bunt rate must match the exact rate from the same start."""
    env = envs[who]
    m, n_runs, pas = env.mdp, 400, config.SEASON_PAS
    ev = m.policy_iteration()
    pi, V, rng = ev["pi"], ev["V"], np.random.default_rng(11)
    td, acts = np.empty((n_runs, pas)), np.empty((n_runs, pas), int)
    for i in range(n_runs):
        x = env.reset(rng)
        for t in range(pas):
            a = int(pi[x])
            r, y = env.step(x, a, rng)
            td[i, t], acts[i, t], x = r + m.gamma * V[y] - V[x], a, y
    for e in (td.ravel(), td[acts == 0], td[acts == 1]):
        assert len(e) > 1000 and abs(e.mean()) < Z * e.std() / np.sqrt(len(e))
    bunts = acts.sum(axis=1)
    assert abs(bunts.mean() - m.season(pi, env.hitter["b_f_start"])["bunts"]) < Z * bunts.std(ddof=1) / np.sqrt(n_runs)


def test_dropping_theta_safe_would_change_the_own_record_mdp(envs):
    """The trap the exactness test guards: own record without theta_safe is a different MDP, by far more than 1e-9."""
    env = envs[OWN, RALEY]
    h, key = env.hitter, ("___ 0", "Normal", env.hitter["speed"], float(env.grid[10]))
    a = env.sim.bunt_probs(*key, xwoba=h["xwoba"], theta_fair=h["theta_fair"], theta_safe=h["theta_safe"]).fair_class
    b = env.sim.bunt_probs(*key, xwoba=h["xwoba"], theta_fair=h["theta_fair"]).fair_class
    assert np.abs(a - b).max() > 0.05


def test_sensitivity_version_loads_and_the_old_belief_is_refused():
    for v in ("depth35_safe_no3",):
        env = HitterEnv(v, HAMILTON)
        s, k, f = BASE_OUT_STATES.index("___ 0"), 10, 0
        r = _exact(env, s, k, f, 1)
        val = ending_values("___ 0", env.sim.re24, env.sim.bip_values, env.sim.bunt_values)
        assert abs(expected_re24(np.where(r["endings"] < 1e-14, 0.0, r["endings"]), val) - env.mdp.R[s, k, f, 1]) < 1e-9
    with pytest.raises(ValueError):
        HitterEnv("validation", HAMILTON)


# --- The batched environment (BatchEnv) ---------------------------------------------------------------------------------
def test_alias_tables_hold_the_exact_probabilities():
    from buntrl.env import _alias
    p = np.random.default_rng(0).dirichlet(np.full(8, 0.3), size=200)
    p[0] = np.eye(8)[3]
    keep, alt = _alias(p)
    got = np.zeros_like(p)
    for j in range(8):
        i = np.arange(200) * 8 + j
        got[:, j] += keep[i] / 8
        got[np.arange(200), alt[i]] += (1 - keep[i]) / 8
    assert np.allclose(got, p, atol=1e-12)


@pytest.fixture(scope="module", params=[MAIN, FULL])
def batch(envs, request):
    from buntrl.env import BatchEnv
    n = 40_000
    return BatchEnv([envs[request.param, RALEY], envs[request.param, HINDS]], np.repeat([0, 1], n)), n


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("a", [0, 1])
def test_batched_pas_match_dp(batch, case, a):
    """Rewards, endings, zone shares and transitions of the batched environment, for both hitters at once."""
    (env, n), (state, k, f), rng = batch, case, np.random.default_rng(55 + a)
    s, log, full = BASE_OUT_STATES.index(state), [], lambda v: np.full(2 * n, v)
    r, (s2, k2, f2) = env.step((full(s), full(k), full(f)), full(a), rng, log)
    assert not np.isnan(r).any()
    run, c, z = (np.concatenate([x[j] for x in log]) for j in range(3))
    for h, one in enumerate(env.envs):
        me, m = slice(h * n, (h + 1) * n), one.mdp
        assert abs(r[me].mean() - m.R[s, k, f, a]) < Z * r[me].std() / np.sqrt(n)
        pp, bp = one.pa_probs(s, k, f)
        exact = swing_away(pp) if a == 0 else bunt(pp, bp)
        e = exact["endings"]
        freq = np.bincount(env.last_ending[me], minlength=len(ENDINGS)) / n
        assert (np.abs(freq - e) <= Z * np.sqrt(e * (1 - e) / n) + 2 / n).all()
        mine = run // n == h
        assert abs(mine.sum() / n - exact["pitches"]) < 0.02 * exact["pitches"]
        pitches = np.bincount(c[mine] * 4 + z[mine], minlength=48).reshape(12, 4)
        for j in np.flatnonzero(pitches.sum(axis=1) >= 500):
            t, p = pitches[j].sum(), one.zone[k, j]
            assert (np.abs(pitches[j] / t - p) < Z * np.sqrt(p * (1 - p) / t)).all()
        pk = np.asarray((m.K1 if a else m.K0)[k].todense()).ravel()
        for got, p in ((np.bincount(k2[me], minlength=101) / n, pk), (np.bincount(s2[me], minlength=24) / n, m.q)):
            assert (np.abs(got - p) <= Z * np.sqrt(p * (1 - p) / n) + 1e-12).all()
        p = m.ps[k2[me], s2[me]]
        assert abs(f2[me].mean() - p.mean()) < Z * np.sqrt((p * (1 - p)).mean() / n)


def test_batched_bunts_are_refused_with_third_occupied(batch):
    env, n = batch
    s = np.full(2 * n, BASE_OUT_STATES.index("1_3 2"))
    with pytest.raises(ValueError):
        env.step((s, s * 0, s * 0), s * 0 + 1, np.random.default_rng(0))


@pytest.mark.parametrize("version", [MAIN, FULL])
def test_batched_long_run_satisfies_the_bellman_equation(envs, version):
    from buntrl.env import BatchEnv
    env, rng, n = BatchEnv([envs[version, RALEY], envs[version, HINDS]], np.repeat([0, 1], 500)), np.random.default_rng(9), 1000
    ev = [e.mdp.policy_iteration() for e in env.envs]
    pi, V = np.stack([e["pi"] for e in ev]), np.stack([e["V"] for e in ev])
    x, td, acts = env.reset(np.full(n, 5), rng), [], []
    for _ in range(config.SEASON_PAS):
        a = pi[(env.h, *x)].astype(int)
        r, y = env.step(x, a, rng)
        td.append(r + config.GAMMA * V[(env.h, *y)] - V[(env.h, *x)])
        acts.append(a)
        x = y
    td, acts = np.array(td), np.array(acts)
    for h in (0, 1):
        for a in (0, 1):
            e = td[:, env.h == h][acts[:, env.h == h] == a]
            assert len(e) > 1000 and abs(e.mean()) < Z * e.std() / np.sqrt(len(e))
