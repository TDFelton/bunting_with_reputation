"""Option A (D143-D144): the bunt attempt result and the action after a failed attempt, by situation.

Same rows as 1.7c (2023-2025 regular-season pitches of bunt-attempt PAs inside the simulator), now on situation x
zone x count cells (bunts.situation_zone_count_rates): each cell shrunk toward situation x zone, then zone, then the
league; each strength fitted by maximum marginal likelihood. The situation is that of the PA's start state.
Check (as 1.7c): fit both forms on 2023-24 and score 2025 by mean log loss, with the batter-paired SE of the gap;
the 1.7c form (zone x count) vs. the situation form. The new form is kept only if it scores better (D143).
S1 (D147): the after-attempt piece also tries a situation x zone x strikes level between the cell and situation x
zone, and keeps it only if it beats the D144 form on 2025 (the attempt result keeps the D144 form).
In-sample check: predicted vs. actual class shares by situation, as scripts/phase1_bunt_situation_check.py.
Writes results/phase1/bunt_pitch_models_situation.csv and .json. 1.7c's bunt_pitch_models.csv is not changed.
Usage: python scripts/phase1_bunt_pitch_models_situation.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.bunts import (AFTER_ATTEMPT_ACTIONS, ATTEMPT_RESULTS, SITUATIONS, situation, situation_cells,  # noqa: E402
                          situation_zone_count_rates, zone_count_rates)
from buntrl.pitch_models import COUNTS, N_CELLS, cell_index, paired_se, pitch_log_loss  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402
from phase1_validation import share_row  # noqa: E402


def fit_both(d: pd.DataFrame, label: str, classes):
    old, _ = zone_count_rates(d["zone"], d["count"], d[label], classes)
    new, fit = situation_zone_count_rates(d["situation"], d["zone"], d["count"], d[label], classes)
    return old, new, fit


def score(d: pd.DataFrame, label: str, classes, try_strikes: bool = False) -> dict:
    """2023-24 -> 2025 mean log loss: 1.7c's zone x count form vs. the situation form (D144); with try_strikes,
    also the situation form with a strikes level (S1, D147), its gain measured against the D144 form."""
    tr, te = d[d["season"].isin(config.BUNT_VALIDATION_TRAIN)], d[d["season"] == config.SHIFT_TEST_SEASON]
    old, new, fit = fit_both(tr, label, classes)
    y = pd.Categorical(te[label], categories=list(classes)).codes
    rows = situation_cells(te["situation"], te["zone"], te["count"])
    loss_old = pitch_log_loss(old[cell_index(te["zone"], te["count"])], y)
    loss_new = pitch_log_loss(new[rows], y)
    gap = loss_old - loss_new
    se = paired_se(gap, te["batter"].to_numpy())
    out = {"pitches_scored": len(te), "mean_log_loss_zone_count": float(loss_old.mean()),
           "mean_log_loss_situation": float(loss_new.mean()), "gain_situation_over_zone_count": float(gap.mean()),
           "batter_paired_se": se, "gain_in_se": float(gap.mean() / se), "k_train": fit["k"]}
    if try_strikes:
        st, fit_s = situation_zone_count_rates(tr["situation"], tr["zone"], tr["count"], tr[label], classes, by_strikes=True)
        loss_s = pitch_log_loss(st[rows], y)
        g = loss_new - loss_s
        se_s = paired_se(g, te["batter"].to_numpy())
        out.update({"mean_log_loss_situation_strikes": float(loss_s.mean()),
                    "gain_strikes_over_situation": float(g.mean()), "strikes_batter_paired_se": se_s,
                    "strikes_gain_in_se": float(g.mean() / se_s), "strikes_k_train": fit_s["k"]})
    return out


def main() -> None:
    pt = pd.read_parquet(config.PITCH_TABLE_FILE, filters=[("season", "in", list(config.SIM_FIT_SEASONS)),
                                                           ("group", "==", "regular")],
                         columns=["season", "batter", "zone", "count", "action", "result", "bunt_phase",
                                  "bunt_attempt_pa", "in_simulator", "base_out_start"])
    b = pt[(pt["bunt_attempt_pa"] == 1) & pt["in_simulator"]].copy()
    b["situation"] = situation(b["base_out_start"])
    data = {"attempt": (b[b["action"] == "bunt"], "result", ATTEMPT_RESULTS),
            "after": (b[b["bunt_phase"] == "after"], "action", AFTER_ATTEMPT_ACTIONS)}
    rows, checks, insample = [], {}, []
    zone_of = np.arange(N_CELLS) // len(COUNTS)
    for name, (d, label, classes) in data.items():
        # S1 (D147): the after-attempt piece also tries a strikes level and keeps it only if it scores better on 2025.
        val = score(d, label, classes, try_strikes=(name == "after"))
        by_strikes = val.get("gain_strikes_over_situation", 0.0) > 0
        rates, fit = situation_zone_count_rates(d["situation"], d["zone"], d["count"], d[label], classes, by_strikes=by_strikes)
        n = fit["counts"]
        zone_rates, sit_zone_rates = fit["levels"][0], fit["levels"][1]
        raw = np.divide(n, n.sum(axis=1, keepdims=True), out=np.full_like(n, np.nan), where=n.sum(axis=1, keepdims=True) > 0)
        sit_of = np.repeat(np.arange(len(SITUATIONS)), N_CELLS)
        zone_cell = np.tile(zone_of, len(SITUATIONS))
        for j, c in enumerate(classes):
            rows.append(pd.DataFrame({"model": name, "situation": np.repeat(SITUATIONS, N_CELLS),
                                      "zone": np.tile(np.repeat(config.ZONES, len(COUNTS)), len(SITUATIONS)),
                                      "count": COUNTS * len(config.ZONES) * len(SITUATIONS), "class": c,
                                      "pitches": n.sum(axis=1).astype(int), "raw": raw[:, j],
                                      "situation_zone_rate": sit_zone_rates[sit_of * len(config.ZONES) + zone_cell, j],
                                      "zone_rate": zone_rates[zone_cell, j], "prob": rates[:, j]}))
        p = rates[situation_cells(d["situation"], d["zone"], d["count"])]
        strikes = d["count"].str[-1].to_numpy()
        for sit in ("all",) + SITUATIONS:
            for k in ("all", "0", "1", "2"):
                m = ((d["situation"] == sit).to_numpy() if sit != "all" else np.ones(len(d), bool)) & ((strikes == k) if k != "all" else True)
                if not m.any():
                    continue
                for j, c in enumerate(classes):
                    insample.append({"model": name, "situation": sit, "strikes": k, "class": c,
                                     **share_row(p[m, j], d[label].to_numpy()[m] == c)})
        checks[name] = {"pitches": len(d), "form": "situation x zone x strikes" if by_strikes else "situation x zone",
                        "k_top_first": fit["k"], "k_at_bound": fit["k_at_bound"],
                        "situation_zone_rates": {f"{s}:{z}": dict(zip(classes, sit_zone_rates[i * len(config.ZONES) + k]))
                                                 for i, s in enumerate(SITUATIONS) for k, z in enumerate(config.ZONES)},
                        "rows_sum_to_one_max_error": float(np.abs(rates.sum(axis=1) - 1).max()),
                        "validation_2023_24_to_2025": val}
        assert checks[name]["rows_sum_to_one_max_error"] < config.ROW_SUM_TOL
    ins = pd.DataFrame(insample)
    checks["in_sample_largest_abs_z_by_situation"] = ins[(ins["situation"] != "all") & (ins["strikes"] == "all")].groupby(
        "model")["z"].apply(lambda z: float(z.abs().max())).to_dict()
    checks["in_sample_largest_abs_z_by_situation_and_strikes"] = ins[(ins["situation"] != "all") & (ins["strikes"] != "all")].groupby(
        "model")["z"].apply(lambda z: float(z.abs().max())).to_dict()
    pd.concat(rows).to_csv(config.BUNT_PITCH_MODELS_SITUATION_FILE, index=False)
    # The D144 form of the after-attempt piece (no strikes level), kept so the D145 version can be rebuilt (D153).
    d, label, classes = data["after"]
    old_rates, _ = situation_zone_count_rates(d["situation"], d["zone"], d["count"], d[label], classes)
    pd.DataFrame([{"situation": s, "zone": z, "count": c, "class": cl, "prob": old_rates[i * N_CELLS + k * len(COUNTS) + j, m]}
                  for i, s in enumerate(SITUATIONS) for k, z in enumerate(config.ZONES) for j, c in enumerate(COUNTS)
                  for m, cl in enumerate(classes)]).to_csv(config.BUNT_AFTER_D144_FILE, index=False)
    config.BUNT_PITCH_MODELS_SITUATION_JSON.write_text(json.dumps(jsonable({**checks, "in_sample": ins.to_dict("records")}), indent=1))
    print(json.dumps(jsonable({k: v for k, v in checks.items()}), indent=1))
    print(ins[(ins["model"] == "after") & (ins["class"] == "bunt")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
