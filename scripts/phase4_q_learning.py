"""Phase 4, the full Q-learning run (D272-D278): full, coarse and belief-blind Q-learning for config.PHASE4_HITTERS, seeds 0-19.

Units: one hitter with the plain reward; for a hitter the bunt cap binds, also one with DP's bunt price charged per bunt
(D273). Each unit has 3 learners x 20 seeds = 60 runs (the depth35_full_no3 run, D275-D276, had no coarse learner). Units are split into groups; a group is one process advancing its
runs side by side (env.BatchEnv). One generator, seeded with (group, seeds), serves a group's runs, so results reproduce for
this grouping; a run's "seed" labels an independent run, it can't be rerun alone.
Starting values: the hitter's exact never-bunt values for both actions (D274: zeros did not work), in true runs.

At each checkpoint the greedy policy is scored exactly in the MDP from his entering-2026 belief, in runs per 600 PAs:
  value        true value (never includes the price)
  gap          plain runs: uncapped optimum - value. Priced runs: the same in the priced MDP (what the learner optimizes)
  gap_capped   priced runs: DP's capped optimum (the mix, D233) - value; can be negative if the policy breaks the cap
Every group saves its whole state about every million PAs (to a temporary file, then swapped in) and resumes from it.
Writes data/derived/q_runs/<version>/group_XX.{npz,csv}; at the end results/phase4/q_curves_<version>.csv and q_run_<version>.json.
Usage: python scripts/phase4_q_learning.py [--version V] [--pas N] [--test]     (rerun the same command to resume)
--test: a short run in a separate folder, nothing written to results/.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.agents import QLearner, ranges  # noqa: E402
from buntrl.dp import HitterMDP  # noqa: E402
from buntrl.env import BatchEnv, HitterEnv, load_sim  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402

SCALE = config.SEASON_PAS * (1 - config.GAMMA)
LEARNERS = ("full", "coarse", "blind")


def units(version: str) -> list:
    """(batter, bunt price) per unit: every hitter at price 0, then the cap-bound hitters at DP's price."""
    p = pd.read_csv(config.version_file(config.POLICIES_CSV, version)).set_index("batter")
    bound = [b for b in config.PHASE4_HITTERS if p.loc[b, "cap_binding"]]
    return [(b, 0.0) for b in config.PHASE4_HITTERS] + [(b, float(p.loc[b, "bunt_price_lam"])) for b in bound]


class Grader:
    """Scores one unit's policies exactly."""

    def __init__(self, env: HitterEnv, price: float, capped_value: float):
        self.m, self.price, self.capped = env.mdp, price, capped_value
        m = self.m
        self.priced = HitterMDP(m.R - np.array([0.0, price]), m.q, m.ps, m.grid, m.rho, m.gamma, m.allowed)
        self.d0 = m.start_distribution(env.hitter["b_f_start"])
        self.opt = self.priced.policy_iteration()["pi"]
        self.best = self.value(self.priced, self.opt)
        mu = m.long_run(self.opt, self.d0)["mu"]
        self.w = np.transpose(m.w * mu[:, None, None], (1, 0, 2)) * m.allow        # how often the optimum visits each state

    def value(self, m, pi) -> float:
        return float(self.d0 @ m.evaluate(pi)["W"]) * SCALE

    def score(self, pi) -> dict:
        v = self.value(self.m, pi)
        return dict(value=v, gap=self.best - (self.value(self.priced, pi) if self.price else v),
                    gap_capped=self.capped - v if self.price else np.nan,
                    bunt_rate=self.m.discounted_bunt_rate(pi, self.d0), long_run_rate=self.m.long_run(pi, self.d0)["bunt_rate"],
                    agreement=float((self.w * (pi == self.opt)).sum() / self.w.sum()))


def swap_in(tmp: Path, path: Path) -> None:
    for _ in range(20):                                 # Windows may briefly lock a file that is being scanned
        try:
            return os.replace(tmp, path)
        except PermissionError:
            time.sleep(0.5)
    os.replace(tmp, path)


def run_group(version: str, g: int, group: list, pas: int, seeds: tuple, folder: Path) -> Path:
    keep_awake()
    state, table = folder / f"group_{g:02d}.npz", folder / f"group_{g:02d}.csv"
    key = json.dumps([version, group, list(seeds), config.Q_OMEGA, config.Q_EPSILON, config.GAMMA, config.PHASE4_START_B_MAX,
                      LEARNERS, config.COARSE_EDGES])
    sim, inputs = load_sim(version), dict(np.load(config.MDP_INPUTS_FILE[version]))
    cap_value = pd.read_csv(config.version_file(config.POLICIES_CSV, version)).set_index("batter")["v600_cap_mix"]
    envs = [HitterEnv(version, b, sim, inputs) for b, _ in group]
    del inputs
    graders = [Grader(e, price, float(cap_value[b])) for e, (b, price) in zip(envs, group)]
    unit = np.repeat(np.arange(len(group)), len(LEARNERS) * len(seeds))
    kind = np.tile(np.repeat(LEARNERS, len(seeds)), len(group))
    seed = np.tile(seeds, len(LEARNERS) * len(group))
    grid = envs[0].grid
    rows_of = {"full": np.arange(len(grid)), "coarse": ranges(grid, config.COARSE_EDGES), "blind": np.zeros(len(grid), int)}
    q0 = np.stack([np.repeat(e.mdp.evaluate(e.mdp.never())["V"][..., None], 2, axis=-1) for e in envs])
    learner = QLearner(BatchEnv(envs, unit), np.stack([rows_of[x] for x in kind]), q0=q0, price=np.array([p for _, p in group])[unit])
    rng, done, secs, rows = np.random.default_rng([g, *seeds]), 0, 0.0, []
    if state.exists():
        with np.load(state, allow_pickle=False) as z:
            if str(z["key"]) != key:
                raise ValueError(f"{state} belongs to a run with other settings")
            learner.Q[:], learner.N[:], done, secs = z["Q"], z["N"], int(z["done"]), float(z["seconds"])
            rng.bit_generator.state, rows = json.loads(str(z["rng"])), json.loads(str(z["rows"]))
    checks = [c for c in config.Q_RUN_CHECKPOINTS if c <= pas]
    stops = sorted({*checks, *range(config.Q_RUN_SAVE_PAS, pas, config.Q_RUN_SAVE_PAS), pas})
    for n in [s for s in stops if s > done]:
        t0 = time.perf_counter()
        learner.train(n - done, rng)
        done, secs = n, secs + time.perf_counter() - t0
        if n in checks:
            for i in range(len(unit)):
                b, price = group[unit[i]]
                rows.append(dict(batter=int(b), name=envs[unit[i]].hitter["name"], price=price, learner=str(kind[i]),
                                 seed=int(seed[i]), pas=n, **graders[unit[i]].score(learner.greedy(i))))
        tmp = state.with_name(state.stem + "_tmp.npz")
        np.savez(tmp, Q=learner.Q, N=learner.N, done=done, seconds=secs, key=key, rng=json.dumps(rng.bit_generator.state),
                 rows=json.dumps(rows))
        swap_in(tmp, state)
        if n in checks:
            tmp = table.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            swap_in(tmp, table)
            print(f"{time.strftime('%H:%M:%S')} group {g}: {n:,} PAs, {secs / 3600:.2f} h", flush=True)
    return table


def main(version: str, pas: int, test: bool) -> None:
    us, seeds = units(version), config.SEEDS
    size = config.Q_RUN_UNITS_PER_GROUP
    groups = [us[i:i + size] for i in range(0, len(us), size)]
    folder = config.Q_RUN_DIR / (version + ("_test" if test else ""))
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{len(us)} units, {len(us) * len(LEARNERS) * len(seeds)} runs in {len(groups)} groups, {pas:,} PAs each", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(len(groups)) as pool:
        jobs = [pool.submit(run_group, version, g, group, pas, seeds, folder) for g, group in enumerate(groups)]
        tables = [j.result() for j in as_completed(jobs)]
    t = pd.concat([pd.read_csv(x) for x in tables]).sort_values(["batter", "price", "learner", "seed", "pas"])
    if test:
        print(t.groupby(["learner", "pas"])[["gap", "bunt_rate"]].mean())
        return
    t.to_csv(config.version_file(config.Q_CURVES_CSV, version), index=False)
    config.version_file(config.Q_RUN_JSON, version).write_text(json.dumps(
        dict(version=version, units=us, seeds=seeds, pas=pas, omega=config.Q_OMEGA, epsilon=config.Q_EPSILON, gamma=config.GAMMA,
             start="never-bunt values", learners=LEARNERS, coarse_edges=config.COARSE_EDGES, start_b_max=config.PHASE4_START_B_MAX, groups=len(groups),
             wall_seconds_this_session=time.perf_counter() - t0), indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    main(arg("--version", config.PHASE4_VERSION), int(arg("--pas", config.Q_RUN_PAS)), "--test" in sys.argv)
