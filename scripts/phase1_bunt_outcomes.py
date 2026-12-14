"""PLAN 1.7d: what a fair bunt becomes, and where the runners end up (D130).

1. Bunt runner advancement (as 1.6c, advancement.advancement_table): rows (state at the fair bunt, class), outcomes
   (end state, runs on the play), each row shrunk toward its class and runners with outs pooled, with the three-out
   rule for BUNT_NO_RUNS_WHEN_ENDING. Rows are built for every (state, class) the rules allow (D130 Q16), from the
   parent when no play occurred; a row whose parent has no plays either is dropped, except an out row, which gets
   'runners hold' (+1 out, 0 runs; D140). Data: every 2023-2025 fair bunt
   but walk-offs.
2. Fair-bunt classes, P(class | state, speed group, alignment) (bunts.fair_bunt_rates, D130 Q17), with a class
   allowed only if the rules allow it and its advancement row exists. Data: 2023-2025 fair bunts inside the
   simulator with an as-of speed.
Both use the state at the fair-bunt pitch (as D109 Q3). 2026 is never read.

Check (as 1.7b): fit on 2023-24, score 2025's fair bunts by mean log loss for the league rates, each situation's
raw rates and the shrunk rates (all masked the same way), with batter-paired SEs.
Writes results/phase1/bunt_outcomes.csv (cell rates), bunt_advancement.csv and bunt_outcomes.json.
Usage: python scripts/phase1_bunt_outcomes.py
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
from buntrl.bip import INNING_OVER  # noqa: E402
from buntrl.bip_models import mask  # noqa: E402
from buntrl.bunts import (ALIGNMENTS, BUNT_CLASSES, SITUATIONS, SPEED_GROUPS, allowed_by_rule, bunt_class,  # noqa: E402
                          fair_bunt_cells, fair_bunt_rates, situation)
from buntrl.data import BASE_OUT_STATES  # noqa: E402
from buntrl.pa_chain import strikeout  # noqa: E402  (its end state is 'one more out, runners hold')
from buntrl.pitch_models import paired_se, pitch_log_loss  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402

N_SA = len(SPEED_GROUPS) * len(ALIGNMENTS)


def main() -> None:
    t = pd.read_parquet(config.BUNT_TABLE_FILE)
    f = t[t["season"].isin(config.SIM_FIT_SEASONS) & (t["final_result"] == "fair_bunt")].copy()
    f["bunt_class"] = bunt_class(f["events"])

    # 1. Advancement.
    plays = f[~f["walk_off"]].rename(columns={"base_out_final": "base_out_bip", "bunt_class": "bip_class",
                                              "runs_on_final": "runs_on_bip"})
    rule = allowed_by_rule()
    extra = [(s, c) for i, s in enumerate(BASE_OUT_STATES) for j, c in enumerate(BUNT_CLASSES) if rule[i, j]]
    adv, adv_fit = advancement_table(plays, config.BUNT_NO_RUNS_WHEN_ENDING, extra_rows=extra)
    # D140: an allowed row of BUNT_HOLD_FILL_CLASSES with no data anywhere gets "runners hold" (+1 out, 0 runs).
    hold = [(s, c) for s, c in adv_fit["extra_rows_without_parent"] if c in config.BUNT_HOLD_FILL_CLASSES]
    adv = pd.concat([adv, pd.DataFrame({"start_state": [s for s, _ in hold], "bip_class": [c for _, c in hold],
                                        "end_state": [strikeout(s)[0] for s, _ in hold], "runs": 0, "plays": 0,
                                        "raw": np.nan, "parent": 1.0, "prob": 1.0})], ignore_index=True)
    adv_fit["rows_filled_runners_hold"] = hold
    has_row = set(zip(adv["start_state"], adv["bip_class"]))
    allowed = rule & np.array([[(s, c) in has_row for c in BUNT_CLASSES] for s in BASE_OUT_STATES])
    re = pd.read_csv(config.RE24_TABLE_FILE).set_index("base_out")["re24"]
    re[INNING_OVER] = 0.0
    adv["value"] = adv["end_state"].map(re) - adv["start_state"].map(re) + adv["runs"]
    row_value = adv.assign(v=adv["prob"] * adv["value"]).groupby(["start_state", "bip_class"])["v"].sum()
    row_plays = adv.groupby(["start_state", "bip_class"])["plays"].sum()

    # 2. Classes.
    d = f[f["in_simulator"] & f["speed"].notna()]
    rates, fit = fair_bunt_rates(d["base_out_final"], d["speed_group"], d["alignment"], d["bunt_class"], allowed)
    n = fit["counts"]
    cell_state = np.repeat(BASE_OUT_STATES, N_SA)
    cell_speed = np.tile(np.repeat(SPEED_GROUPS, len(ALIGNMENTS)), len(BASE_OUT_STATES))
    cell_align = np.tile(ALIGNMENTS, len(BASE_OUT_STATES) * len(SPEED_GROUPS))
    out = pd.concat([pd.DataFrame({"start_state": cell_state, "situation": situation(cell_state), "speed_group": cell_speed,
                                   "alignment": cell_align, "class": c, "bunts": n[:, j].astype(int),
                                   "cell_bunts": n.sum(axis=1).astype(int), "prob": rates[:, j]})
                     for j, c in enumerate(BUNT_CLASSES)])
    level1 = fit["levels"][1]                         # situation x speed x alignment, after shrinking
    sit_sa = {f"{s}/{sp}/{al}": dict(zip(BUNT_CLASSES, level1[(i * len(SPEED_GROUPS) + a) * len(ALIGNMENTS) + b]))
              for i, s in enumerate(SITUATIONS) for a, sp in enumerate(SPEED_GROUPS) for b, al in enumerate(ALIGNMENTS)}

    # 2023-24 -> 2025 check.
    tr, te = d[d["season"].isin(config.BUNT_VALIDATION_TRAIN)], d[d["season"] == config.SHIFT_TEST_SEASON]
    r_tr, f_tr = fair_bunt_rates(tr["base_out_final"], tr["speed_group"], tr["alignment"], tr["bunt_class"], allowed)
    c = fair_bunt_cells(te["base_out_final"], te["speed_group"], te["alignment"])
    st = pd.Categorical(te["base_out_final"], categories=BASE_OUT_STATES).codes
    sit = pd.Categorical(situation(te["base_out_final"]), categories=SITUATIONS).codes
    y = pd.Categorical(te["bunt_class"], categories=list(BUNT_CLASSES)).codes
    tr_sit = pd.Categorical(situation(tr["base_out_final"]), categories=SITUATIONS).codes
    tr_y = pd.Categorical(tr["bunt_class"], categories=list(BUNT_CLASSES)).codes
    sit_raw = np.zeros((len(SITUATIONS), len(BUNT_CLASSES)))
    np.add.at(sit_raw, (tr_sit, tr_y), 1)
    sit_raw /= sit_raw.sum(axis=1, keepdims=True)
    cand = {"league": np.tile(f_tr["league"], (len(te), 1)), "situation_raw": sit_raw[sit], "shrunk": r_tr[c]}
    per = {k: pitch_log_loss(mask(p, allowed[st]), y) for k, p in cand.items()}
    validation = {"bunts_scored": len(te), "mean_log_loss": {k: float(v.mean()) for k, v in per.items()},
                  "batter_paired_se_of_gap_to_shrunk": {k: paired_se(v - per["shrunk"], te["batter"].to_numpy())
                                                        for k, v in per.items() if k != "shrunk"}}

    checks = {
        "fair_bunts": len(f), "class_counts": f["bunt_class"].value_counts().to_dict(),
        "advancement": {**{k: v for k, v in adv_fit.items() if k not in ("extra_rows_built",)},
                        "extra_rows_built": len(adv_fit["extra_rows_built"]), "plays": len(plays),
                        "walk_offs_left_out": int(f["walk_off"].sum()),
                        "rows_sum_to_one_max_error": float((adv.groupby(["start_state", "bip_class"])["prob"].sum() - 1).abs().max()),
                        "run_value_by_class_play_weighted": {
                            k: float(np.average(row_value.xs(k, level=1).reindex(w.index), weights=w))
                            for k, w in row_plays.groupby(level=1) for w in [w.droplevel(1)]}},
        "allowed_state_class_rows": int(allowed.sum()), "rule_rows_without_advancement": int((rule & ~allowed).sum()),
        "class_model": {"bunts": len(d), "k": fit["k"], "k_at_bound": fit["k_at_bound"],
                        "levels": "situation (top), situation x speed x alignment, cell",
                        "rows_sum_to_one_max_error": float(np.abs(rates.sum(axis=1) - 1).max()),
                        "situation_x_speed_x_alignment_rates": sit_sa},
        "validation_2023_24_to_2025": validation}
    assert checks["advancement"]["rows_sum_to_one_max_error"] < config.ROW_SUM_TOL
    assert checks["class_model"]["rows_sum_to_one_max_error"] < config.ROW_SUM_TOL

    out.to_csv(config.BUNT_OUTCOMES_FILE, index=False)
    adv.drop(columns="value").to_csv(config.BUNT_ADVANCEMENT_FILE, index=False)
    config.BUNT_OUTCOMES_CHECKS_FILE.write_text(json.dumps(jsonable(checks), indent=1))
    print(json.dumps(jsonable(checks), indent=1))


if __name__ == "__main__":
    main()
