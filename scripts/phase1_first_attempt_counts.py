"""PLAN 1.7b: the count at a bunt PA's first attempt, P(count | start state) (D125).

Each of the 24 start states is shrunk toward its situation group and each group toward the league
(bunts.first_attempt_counts). Data: every 2023-2025 regular-season bunt PA with a first attempt (bunt table); the
count needs no pitch location, so rows outside the simulator count too (assumption, as D120 Q6). The state is the
PA's start state (mid-PA baserunning is left out). 2026 is never read.

Check (as 1.5b's validation): fit on 2023-24, score 2025's first-attempt counts by mean log loss for the league
rates, the situation groups' raw rates, each state's raw rates, and the shrunk rates, with batter-paired SEs of each
gap to the shrunk rates.
Writes results/phase1/first_attempt_counts.csv (state, situation, count, PAs, raw, situation-level and shrunk rates)
and first_attempt_counts.json.
Usage: python scripts/phase1_first_attempt_counts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.bunts import SITUATIONS, first_attempt_counts, situation  # noqa: E402
from buntrl.data import BASE_OUT_STATES  # noqa: E402
from buntrl.pitch_models import COUNTS, paired_se, pitch_log_loss  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402


def main() -> None:
    t = pd.read_parquet(config.BUNT_TABLE_FILE)
    t = t[t["season"].isin(config.SIM_FIT_SEASONS) & t["first_attempt_count"].notna()]
    rates, fit = first_attempt_counts(t["base_out_start"], t["first_attempt_count"])
    n = fit["counts"]
    group = pd.Categorical(situation(BASE_OUT_STATES), categories=SITUATIONS).codes
    raw = np.divide(n, n.sum(axis=1, keepdims=True), out=np.zeros_like(n), where=n.sum(axis=1, keepdims=True) > 0)
    table = pd.DataFrame({"start_state": np.repeat(BASE_OUT_STATES, len(COUNTS)),
                          "situation": np.repeat(situation(BASE_OUT_STATES), len(COUNTS)),
                          "count": COUNTS * len(BASE_OUT_STATES), "pas": n.ravel().astype(int), "raw": raw.ravel(),
                          "situation_rate": fit["group_rates"][group].ravel(), "prob": rates.ravel()})

    # 2023-24 -> 2025 check.
    tr, te = t[t["season"].isin(config.BUNT_VALIDATION_TRAIN)], t[t["season"] == config.SHIFT_TEST_SEASON]
    r_tr, f_tr = first_attempt_counts(tr["base_out_start"], tr["first_attempt_count"])
    s = pd.Categorical(te["base_out_start"], categories=BASE_OUT_STATES).codes
    y = pd.Categorical(te["first_attempt_count"], categories=COUNTS).codes
    n_tr = f_tr["counts"]
    g_raw = np.vstack([n_tr[group == g].sum(axis=0) for g in range(len(SITUATIONS))])
    g_raw = g_raw / g_raw.sum(axis=1, keepdims=True)
    s_raw = np.divide(n_tr, n_tr.sum(axis=1, keepdims=True), out=np.tile(f_tr["league"], (len(n_tr), 1)),
                      where=n_tr.sum(axis=1, keepdims=True) > 0)   # a state with no 2023-24 PAs falls back to the league
    candidates = {"league": np.tile(f_tr["league"], (len(s), 1)), "situation_raw": g_raw[group[s]],
                  "state_raw": s_raw[s], "shrunk": r_tr[s]}
    per_pa = {k: pitch_log_loss(p, y) for k, p in candidates.items()}
    loss = {k: float(v.mean()) for k, v in per_pa.items()}
    se = {k: paired_se(per_pa[k] - per_pa["shrunk"], te["batter"].to_numpy()) for k in per_pa if k != "shrunk"}

    checks = {"pas": len(t), "k_situation": fit["k_group"], "k_situation_at_bound": fit["k_group_at_bound"],
              "k_state": fit["k_row"], "k_state_at_bound": fit["k_row_at_bound"],
              "rows_sum_to_one_max_error": float(np.abs(rates.sum(axis=1) - 1).max()),
              "counts_never_seen": [c for c, v in zip(COUNTS, fit["league"]) if v == 0],
              "pas_by_state": dict(zip(BASE_OUT_STATES, n.sum(axis=1).astype(int))),
              "p_0_0_by_situation": dict(zip(SITUATIONS, fit["group_rates"][:, COUNTS.index("0-0")])),
              "largest_shrinkage_move": float(np.abs(rates - raw)[n.sum(axis=1) > 0].max()),
              "validation_2023_24_to_2025": {"pas_scored": len(te), "mean_log_loss": loss,
                                             "batter_paired_se_of_gap_to_shrunk": se,
                                             "k_situation": f_tr["k_group"], "k_state": f_tr["k_row"],
                                             "states_without_training_pas": int((n_tr.sum(axis=1) == 0).sum())}}
    assert checks["rows_sum_to_one_max_error"] < config.ROW_SUM_TOL
    table.to_csv(config.FIRST_ATTEMPT_COUNTS_FILE, index=False)
    config.FIRST_ATTEMPT_COUNTS_CHECKS_FILE.write_text(json.dumps(jsonable(checks), indent=1))
    print(json.dumps(jsonable(checks), indent=1))


if __name__ == "__main__":
    main()
