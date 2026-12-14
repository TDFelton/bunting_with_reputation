"""Phase 4: the numbers behind the choices put to Thomas (simulation method, D1, D2, D3, E1). No learning happens here.

1. Timing: microseconds per PA for each way to simulate a PA, on the states the optimal policy visits (epsilon = 0.1).
2. Candidate hitters: exact values and bunt rates (free optimum) and what one bunt costs in future value.
3. Budget estimate: an optimistic lower bound on a tabular learner's loss after N PAs. In each state it pretends the
   learner averages n independent outcomes of each action (n = its expected visits) with the reward's own noise, and
   already knows the future values; P(wrong action) = Phi(-|advantage| / SE). The loss sums P(wrong) x |advantage| over
   the states the optimal policy visits. Real Q-learning also has to learn the future values, so it needs more.
4. Wrong-model planners (E1): the optimal policy of a wrong MDP, scored exactly in the true one.
   Wrong memory: rho x factor. Wrong response strength c: everything the defense and pitchers change with b_f (rewards
   and P(Strategic)) is scaled around its value at b0, X(b0) + c (X(b_f) - X(b0)); c = 0 is no response.
Values are discounted, expressed as runs per 600 PAs: (1 - gamma) x 600 x V, from the hitter's entering-2026 b_f.
Usage: python scripts/phase4_choices.py [--version V]
"""
import json
import sys
import time
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import BASE_OUT_STATES  # noqa: E402
from buntrl.dp import HitterMDP  # noqa: E402
from buntrl.env import HitterEnv, _cdf, load_sim  # noqa: E402
from buntrl.mdp import FS  # noqa: E402
from buntrl.pa_chain import bunt, simulate, swing_away  # noqa: E402

SCALE = config.SEASON_PAS * (1 - config.GAMMA)


def eps_greedy(m: HitterMDP, pi: np.ndarray, eps: float) -> np.ndarray:
    """P(bunt) when a random allowed action is taken with probability eps."""
    return ((1 - eps) * pi + eps / 2) * m.allow


def timing(env: HitterEnv, pi: np.ndarray) -> dict:
    rng, n = np.random.default_rng(config.PHASE4_TIMING_SEED), config.PHASE4_TIMING_PAS
    x, visited, r = env.reset(rng), [], []
    b = eps_greedy(env.mdp, pi, 0.1)
    acts = [int(rng.random() < b.mean()) for _ in range(n["env"])]                   # drawn outside the timed loop
    t0 = time.perf_counter()
    for a in acts:
        a = a if env.bunt_allowed[x[0]] else 0
        rew, y = env.step(x, a, rng)
        visited.append((x, a))
        r.append(rew)
        x = y
    out = {"env_step": (time.perf_counter() - t0) / n["env"]}
    h, sim = env.hitter, env.sim
    t0 = time.perf_counter()
    for (s, k, f), a in visited[: n["rebuild"]]:
        sim.sample_pa(rng, ("swing", "bunt")[a], BASE_OUT_STATES[s], FS[f], env.zone[k], h["speed"], h["xwoba"],
                      h["theta_swing"], h["theta_result"], float(env.grid[k]), **env._skills())
    out["rebuild_sample_pa"] = (time.perf_counter() - t0) / n["rebuild"]
    pieces = {x: env.pa_probs(*x) for x, _ in visited[: n["cached_simulate"]]}
    t0 = time.perf_counter()
    for x, a in visited[: n["cached_simulate"]]:
        env.run_value(x[0], simulate(rng, *pieces[x], ("swing", "bunt")[a])["ending"], rng)
        env.next_state(x[1], a, rng)
    out["cached_pieces_old_draws"] = (time.perf_counter() - t0) / n["cached_simulate"]
    cdf = {}
    for x, a in set(visited):
        pp, bp = env.pa_probs(*x)
        e = np.maximum((swing_away(pp) if a == 0 else bunt(pp, bp))["endings"], 0.0)
        cdf[x, a] = _cdf(np.where(e < 1e-14, 0.0, e))
    t0 = time.perf_counter()
    for x, a in visited[: n["exact_endings"]]:
        env.run_value(x[0], bisect_right(cdf[x, a], rng.random()), rng)
        env.next_state(x[1], a, rng)
    out["exact_endings"] = (time.perf_counter() - t0) / n["exact_endings"]
    r, a = np.array(r), np.array([a for _, a in visited])
    return {"microseconds_per_pa": {k: v * 1e6 for k, v in out.items()}, "reward_sd_swing": float(r[a == 0].std()),
            "reward_sd_bunt": float(r[a == 1].std())}


def episode_visits(m: HitterMDP, pb: np.ndarray) -> np.ndarray:
    """Average distribution of k over 600-PA episodes that start uniformly on the grid from 0 to PHASE4_START_B_MAX."""
    d = (m.grid <= config.PHASE4_START_B_MAX + 1e-9).astype(float)
    d, tot, pt = d / d.sum(), 0.0, m._pbar(pb)[1].T.tocsr()
    for _ in range(config.SEASON_PAS):
        tot, d = tot + d, pt @ d
    return tot / config.SEASON_PAS


def budget(m: HitterMDP, opt: dict, d0: np.ndarray, sd: tuple) -> dict:
    """Optimistic loss (runs per 600 PAs) after N PAs, per way of exploring (see the module docstring)."""
    adv = np.abs(opt["Q"][..., 1] - opt["Q"][..., 0]) * m.allow
    target = m.long_run(opt["pi"], d0)["mu"]
    cell = lambda mu: np.transpose(m.w * mu[:, None, None], (1, 0, 2))            # visit share of (s, k, f)
    out = {}
    ways = [(f"stream, eps {e}", e, None) for e in config.PHASE4_EPSILONS] + [("episodes, eps 0.1", 0.1, episode_visits)]
    for name, eps, start in ways:
        pb = eps_greedy(m, opt["pi"], eps)
        visits = cell(start(m, pb) if start else m.long_run(pb, d0)["mu"])
        out[name] = {}
        for n in config.PHASE4_BUDGETS:
            n1, n0 = np.maximum(n * visits * pb, 1e-9), np.maximum(n * visits * (1 - pb), 1e-9)
            wrong = norm.cdf(-adv / np.sqrt(sd[0] ** 2 / n0 + sd[1] ** 2 / n1))
            out[name][f"{n:.0e}"] = float((cell(target) * adv * wrong).sum() * config.SEASON_PAS)
    return out


def wrong_models(env: HitterEnv, d0: np.ndarray, v_opt: float) -> list:
    m, g, b0 = env.mdp, env.grid, float(env.hitter["b0"])
    j = int(np.searchsorted(g, b0, side="right") - 1)
    w = (b0 - g[j]) / (g[j + 1] - g[j])
    R0, p0 = (1 - w) * m.R[:, j] + w * m.R[:, j + 1], (1 - w) * m.ps[j] + w * m.ps[j + 1]
    planners = [(f"memory: rho x {c:.2f}", HitterMDP(m.R, m.q, m.ps, g, m.rho * c, bunt_allowed=m.allowed))
                for c in config.PHASE4_WRONG_RHO_FACTORS]
    planners += [(f"response x {c}", HitterMDP(R0[:, None] + c * (m.R - R0[:, None]), m.q,
                                               np.clip(p0 + c * (m.ps - p0), 0, 1), g, m.rho, bunt_allowed=m.allowed))
                 for c in config.PHASE4_WRONG_RESPONSE_FACTORS]
    pols = [(n, p.policy_iteration()["pi"]) for n, p in planners] + [("myopic (sees b_f, ignores the future)", m.myopic()),
                                                                     ("never bunt", m.never())]
    return [{"name": env.hitter["name"], "planner": n, "loss_per_600": v_opt - float(d0 @ m.evaluate(pi)["W"]) * SCALE,
             "discounted_bunt_rate": m.discounted_bunt_rate(pi, d0)} for n, pi in pols]


def main(version: str) -> None:
    sim, inputs = load_sim(version), dict(np.load(config.MDP_INPUTS_FILE[version]))
    saved = pd.read_csv(config.version_file(config.POLICIES_CSV, version)).set_index("batter")
    rows, wrong, time_out, budgets = [], [], None, {}
    for b in config.PHASE4_CANDIDATES:
        env = HitterEnv(version, b, sim, inputs)
        m, h = env.mdp, env.hitter
        d0, opt = m.start_distribution(h["b_f_start"]), m.policy_iteration()
        V = lambda pi: float(d0 @ m.evaluate(pi)["W"]) * SCALE
        v = {n: V(p) for n, p in (("optimal", opt["pi"]), ("myopic", m.myopic()), ("never", m.never()))}
        if not saved.loc[b, "cap_binding"]:
            assert abs(v["optimal"] - saved.loc[b, "v600_optimal"]) < 1e-6          # same optimum as Phase 3's
        if time_out is None:
            time_out = timing(env, opt["pi"])
        mu = m.long_run(opt["pi"], d0)["mu"]
        cost = float(mu @ (m.gamma * (m.K0 @ opt["W"] - m.K1 @ opt["W"])))
        rows.append({"batter": b, "name": h["name"], "speed": h["speed"], "xwoba": h["xwoba"], "pas_2026": h["pas_2026"],
                     "b_f_start": h["b_f_start"], "actual_rate_2026": h["bunt_attempt_rate_2026"],
                     "cap_binding": bool(saved.loc[b, "cap_binding"]), "optimal_rate": m.discounted_bunt_rate(opt["pi"], d0),
                     "myopic_rate": m.discounted_bunt_rate(m.myopic(), d0), "gain_over_never": v["optimal"] - v["never"],
                     "planning_value": v["optimal"] - v["myopic"], "myopic_minus_never": v["myopic"] - v["never"],
                     "v600_optimal": v["optimal"], "future_cost_of_one_bunt": cost})
        budgets[h["name"]] = budget(m, opt, d0, (time_out["reward_sd_swing"], time_out["reward_sd_bunt"]))
        wrong += wrong_models(env, d0, v["optimal"])
    config.PHASE4_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(config.version_file(config.PHASE4_CANDIDATES_CSV, version), index=False)
    pd.DataFrame(wrong).to_csv(config.version_file(config.PHASE4_WRONG_MODELS_CSV, version), index=False)
    out = {"version": version, "timing": time_out, "optimistic_loss_per_600_after_n_pas": budgets,
           "note": "timed while other jobs were running" if "--busy" in sys.argv else ""}
    config.version_file(config.PHASE4_CHOICES_JSON, version).write_text(json.dumps(out, indent=1))
    pd.set_option("display.width", 250)
    print(json.dumps(time_out, indent=1))
    print(pd.DataFrame(rows).round(4).to_string())
    print(pd.DataFrame({(n, w): x for n, d in budgets.items() for w, x in d.items()}).T.round(3).to_string())
    w = pd.DataFrame(wrong)
    print(w.pivot(index="planner", columns="name", values="loss_per_600").round(3).to_string())
    print(w.pivot(index="planner", columns="name", values="discounted_bunt_rate").round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else config.PHASE4_VERSION)
