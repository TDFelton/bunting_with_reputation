"""PLAN 1.6c: the runner-advancement table for swing-away balls in play (D120-D121).

Rows: (start state = base-out state at the ball in play, class); outcomes: (end state, runs on the play), with
"end" = inning over. Built from every 2023-2025 regular-season swing-away ball in play except walk-offs (D120 Q6-Q7),
each row shrunk toward its class-and-runners parent with outs pooled, under D121's three-out rule
(buntrl.advancement). 2026 is never read.

Checks, written to the JSON: rows sum to 1; every (state, class) the ball-in-play model can draw has a row; the
fitted strength k; how far shrinkage moves each row (largest probability change, and the change in its run value,
RE24 change + runs, with the 2023-2025 RE24 table), with the sparse rows listed; and the evidence for the three-out
rule (runs on inning-ending plays by class; plays the rule moves).
Writes results/phase1/runner_advancement.csv and runner_advancement_checks.json.
Usage: python scripts/phase1_advancement.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.advancement import advancement_table  # noqa: E402
from buntrl.bip import INNING_OVER, outs  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402

ROW = ["start_state", "bip_class"]


def main() -> None:
    t = pd.read_parquet(config.BIP_TABLE_FILE)
    t = t[t["season"].isin(config.SIM_FIT_SEASONS)]
    n_walk = int(t["walk_off"].sum())
    plays = t[~t["walk_off"]]
    table, fit = advancement_table(plays)

    re = pd.read_csv(config.RE24_TABLE_FILE).set_index("base_out")["re24"]
    re[INNING_OVER] = 0.0
    table["value"] = table["end_state"].map(re) - table["start_state"].map(re) + table["runs"]
    g = table.assign(raw_v=table["raw"] * table["value"], prob_v=table["prob"] * table["value"],
                     move=(table["prob"] - table["raw"]).abs()).groupby(ROW)
    rows = pd.DataFrame({"plays": g["plays"].sum(), "largest_prob_change": g["move"].max(),
                         "run_value_raw": g["raw_v"].sum(), "run_value_shrunk": g["prob_v"].sum()})
    rows["run_value_change"] = rows["run_value_shrunk"] - rows["run_value_raw"]
    sums = table.groupby(ROW)["prob"].sum()

    sim = t[t["in_simulator"] & t["speed"].notna()]
    model_rows = set(zip(sim["base_out_bip"], sim["bip_class"]))
    ended = plays[plays["end_base_out"] == INNING_OVER]
    going = plays[plays["end_base_out"] != INNING_OVER]
    added = outs(going["end_base_out"]) - outs(going["base_out_bip"])
    sparse = rows[rows["plays"] < config.ADVANCEMENT_SPARSE_PLAYS].sort_values("plays")
    checks = {
        "plays": len(plays), "walk_offs_left_out": n_walk, **fit,
        "rows_sum_to_one_max_error": float((sums - 1).abs().max()),
        "model_rows_missing_from_table": sorted(model_rows - set(rows.index)),
        "largest_prob_change": {"value": float(rows["largest_prob_change"].max()),
                                "row": list(rows["largest_prob_change"].idxmax())},
        "run_value_change": {"largest_abs": float(rows["run_value_change"].abs().max()),
                             "row": list(rows["run_value_change"].abs().idxmax()),
                             "play_weighted_mean_abs": float(np.average(rows["run_value_change"].abs(), weights=rows["plays"]))},
        "sparse_rows": [{"row": list(i), **{k: float(v) for k, v in r.items()}} for i, r in sparse.iterrows()],
        "three_out_rule_evidence": {
            "inning_ending_plays_by_class": {c: {"plays": len(d), "with_runs": int((d["runs_on_bip"] > 0).sum())}
                                             for c, d in ended.groupby("bip_class")},
            "non_ending_plays_adding_an_out_and_scoring": going[(added >= 1) & (going["runs_on_bip"] > 0)]
                                                          .groupby("bip_class").size().to_dict()}}
    assert checks["rows_sum_to_one_max_error"] < config.ROW_SUM_TOL
    assert not checks["model_rows_missing_from_table"], "the ball-in-play model can draw a row with no advancement"

    table.drop(columns="value").to_csv(config.RUNNER_ADVANCEMENT_FILE, index=False)
    config.RUNNER_ADVANCEMENT_CHECKS_FILE.write_text(json.dumps(jsonable(checks), indent=1))
    print(json.dumps(jsonable({k: v for k, v in checks.items() if k != "sparse_rows"}), indent=1))
    print(sparse.round(3).to_string())


if __name__ == "__main__":
    main()
