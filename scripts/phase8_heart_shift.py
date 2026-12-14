"""D289: does the zone model's 2026 heart-share gap (D288) change the advice? A sensitivity test on the 30 Phase 4 hitters.

The final model's zone mix predicts 1.0 point too few heart pitches in 2026 (24.45% vs. 25.45%, D288). Here one constant delta
is added to the Heart log-odds (every count, belief and situation; the slope in b_f is unchanged), chosen by bisection so the
predicted 2026 heart share equals the real one. The rewards of the 30 hitters are rebuilt with the shifted zone mix (everything
else as in phase3_mdp_inputs.py) and solved as in phase3_solve.py (cap on both rates, D218; D233's search).
Control: 2 hitters rebuilt without the shift must reproduce the saved rewards.
Writes results/final/heart_shift.csv (per hitter) and heart_shift.json (summary).
Usage: python scripts/phase8_heart_shift.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config, mdp  # noqa: E402
from buntrl.data import BASE_OUT_STATES  # noqa: E402
from buntrl.dp import HitterMDP, constrained_optimum_both  # noqa: E402
from buntrl.env import load_sim  # noqa: E402
from buntrl.opponent import load  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase2_test3_one_belief import load_rows  # noqa: E402
from phase3_solve import SCALE, searched, season_cap  # noqa: E402

VERSION = config.PHASE4_VERSION
OUT = config.RESULTS_DIR / "final"
HEART = list(config.ZONES).index("Heart")
CONTROL = 2                          # hitters rebuilt without the shift as a check


class Shifted:
    """The zone model with delta added to every Heart logit; everything else delegated."""

    def __init__(self, zm, delta: float):
        self.zm, self.delta = zm, delta

    def __getattr__(self, name):
        return getattr(self.zm, name)

    def logits(self, d):
        f = self.zm.logits(d)
        f[:, HEART] += self.delta
        return f


def heart_share(f: np.ndarray, delta: float) -> float:
    f = f.copy()
    f[:, HEART] += delta
    p = np.exp(f - f.max(axis=1, keepdims=True))
    return float((p[:, HEART] / p.sum(axis=1)).mean())


def solve(R, q, ps, grid, rho, allowed, b_start, cap) -> dict:
    m = HitterMDP(R, q, ps, grid, rho, bunt_allowed=allowed)
    d0 = m.start_distribution(b_start)
    free = m.policy_iteration()
    c = searched(m, d0, cap, constrained_optimum_both(m, d0, cap))
    return dict(free_long_run=m.long_run(free["pi"], d0)["bunt_rate"], advised_long_run=c["rates_mix"]["long_run"],
                binding=c["binding"], price=c["lam"], v600_capped=c["v_mix"] * SCALE,
                v600_never=float(d0 @ m.evaluate(m.never())["W"]) * SCALE)


def main() -> None:
    pieces = config.MDP_VERSION_PIECES[VERSION]
    zm = load(getattr(config, pieces["zone"]))
    hb = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(hb.loc[hb["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    d = load_rows(config.belief_window(VERSION), b0)
    d = d[d["season"] == config.MDP_SEASON].reset_index(drop=True)
    f26, real = zm.logits(d), float((d["zone"] == "Heart").mean())
    model0 = heart_share(f26, 0.0)
    lo, hi = 0.0, 0.5
    while hi - lo > 1e-7:                                       # predicted 2026 heart share rises with delta
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if heart_share(f26, mid) < real else (lo, mid)
    delta = (lo + hi) / 2
    log(f"2026 heart share real {real:.5f}, model {heart_share(f26, 0):.5f}; delta {delta:.5f} -> {heart_share(f26, delta):.5f}")
    bins = pd.cut(d["b_f"], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    p_shift = np.exp(f26 - f26.max(axis=1, keepdims=True))
    p_shift[:, HEART] *= np.exp(delta)
    by_bin = (pd.DataFrame({"bin": bins, "real": (d["zone"] == "Heart").astype(float),
                            "shifted": p_shift[:, HEART] / p_shift.sum(axis=1)}).groupby("bin").mean() * 100)
    del d, f26, p_shift

    inputs = np.load(config.MDP_INPUTS_FILE[VERSION])
    hitters = pd.read_parquet(config.MDP_HITTERS_FILE[VERSION])
    saved = pd.read_csv(config.version_file(config.POLICIES_CSV, VERSION)).set_index("batter")
    sim = load_sim(VERSION)
    sit, hands = mdp.slot_situations(config.MDP_SEASON)
    cap = season_cap(config.MDP_SEASON)["cap"]
    allowed = np.array([s not in config.no_bunt_states(VERSION) for s in BASE_OUT_STATES])
    rho, grid, slots = 1.0 / config.belief_window(VERSION), inputs["b_grid"], list(inputs["slots"])
    shifted, rows, control = Shifted(zm, delta), [], []
    for n, b in enumerate(config.PHASE4_HITTERS):
        t0 = time.perf_counter()
        i = int(np.flatnonzero(hitters["batter"].to_numpy() == b)[0])
        hd = hitters.iloc[i].to_dict()
        hand = hands[hands["batter"] == b]
        if n < CONTROL:                                         # the pipeline reproduces the saved rewards without the shift
            z0 = mdp.zone_by_b_f(zm, hd, sit[hd["slot"]], hand, config.MDP_SEASON)
            r0 = mdp.rewards(sim.for_hitter(hd), hd, z0)
            control.append(dict(batter=b, zone_max_diff=float(np.abs(z0 - inputs["zone"][i]).max()),
                                reward_max_diff=float(np.abs(r0 - inputs["rewards"][i]).max())))
        z = mdp.zone_by_b_f(shifted, hd, sit[hd["slot"]], hand, config.MDP_SEASON)
        R = mdp.rewards(sim.for_hitter(hd), hd, z)
        q = inputs["q_slot"][slots.index(hd["slot"])]
        base = solve(inputs["rewards"][i], q, inputs["p_strategic"][i], grid, rho, allowed, hd["b_f_start"], cap)
        new = solve(R, q, inputs["p_strategic"][i], grid, rho, allowed, hd["b_f_start"], cap)
        rows.append(dict(batter=b, name=hd["name"], speed=hd["speed"], xwoba=hd["xwoba"],
                         saved_advised_long_run=float(saved.loc[b, "cap_mix_long_run_bunt_rate"]),
                         **{f"base_{k}": v for k, v in base.items()}, **{f"shift_{k}": v for k, v in new.items()},
                         heart_share_change_count00=float((z - inputs["zone"][i])[:, 0, HEART].mean()),
                         swing_reward_change=float((R - inputs["rewards"][i])[..., 0].mean()),
                         bunt_reward_change=float((R - inputs["rewards"][i])[..., 1][allowed].mean())))
        log(f"{n + 1}/30 {hd['name'].encode('ascii', 'replace').decode()}: advised {base['advised_long_run']:.4f} -> "
            f"{new['advised_long_run']:.4f} ({time.perf_counter() - t0:.0f} s)")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "heart_shift.csv", index=False)
    ch = t["shift_advised_long_run"] - t["base_advised_long_run"]
    out = {"decision": "D289", "version": VERSION, "delta_heart_logit": delta, "heart_2026_real": real,
           "heart_2026_model": model0,
           "by_bin_2026_after_shift": by_bin.reset_index().to_dict("records"), "control": control,
           "base_matches_saved_max_diff": float((t["base_advised_long_run"] - t["saved_advised_long_run"]).abs().max()),
           "mean_advised_base": float(t["base_advised_long_run"].mean()), "mean_advised_shift": float(t["shift_advised_long_run"].mean()),
           "change_mean": float(ch.mean()), "change_min": float(ch.min()), "change_max": float(ch.max()),
           "hitters_down_1pt": int((ch < -0.01).sum()), "hitters_up_1pt": int((ch > 0.01).sum()),
           "mean_swing_reward_change": float(t["swing_reward_change"].mean()), "mean_bunt_reward_change": float(t["bunt_reward_change"].mean()),
           "mean_never_value_change_v600": float((t["shift_v600_never"] - t["base_v600_never"]).mean())}
    (OUT / "heart_shift.json").write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable({k: v for k, v in out.items() if k != "by_bin_2026_after_shift"}), indent=1))


if __name__ == "__main__":
    main()
