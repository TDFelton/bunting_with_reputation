"""PLAN 1.4: q_k(bo), the share of lineup slot k's 2026 PAs that start in each of the 24 base-out states.

The MDP draws the next PA's base-out state from the row for the batter's most common 2026 slot
(`most_common_lineup_slot` in results/phase1/batter_records_2026.csv; CLAUDE.md, "Transitions").
Scope (Thomas, 2026-11-09; D079): regular season only. PAs with no first-pitch alignment and PAs in innings 9
and later, extras included, count. The checks also measure how far each choice turned down would move the table.

Writes results/phase1/base_out_by_slot_2026.csv (shares), base_out_by_slot_2026_counts.csv and
base_out_by_slot_checks.json.
Usage: python scripts/phase1_base_out_by_slot.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import BASE_OUT_STATES, base_out_by_slot  # noqa: E402

SEASON = config.BASE_OUT_BY_SLOT_SEASON
EXTRA_INNINGS_START = 10              # innings from here on start with a runner on second
AUTOMATIC_RUNNER_STATE = "_2_ 0"


def tv(p: pd.Series, q: pd.Series) -> float:
    """Total variation distance: the largest gap in probability the two distributions give any set of states."""
    return float((p - q).abs().sum() / 2)


def shift(base: pd.DataFrame, d: pd.DataFrame) -> dict:
    """How far the table built from d is from the built one: largest cell change and largest per-slot TV."""
    _, alt = base_out_by_slot(d, SEASON)
    diff = (alt - base).abs()
    by_slot = [tv(alt.loc[k], base.loc[k]) for k in base.index]
    return {"largest_cell_change": round(float(diff.to_numpy().max()), 4),
            "largest_slot_tv": round(max(by_slot), 4), "slot_with_largest_tv": int(base.index[int(np.argmax(by_slot))])}


def own_mix_gap(reg: pd.DataFrame, shares: pd.DataFrame, mdp: pd.DataFrame) -> dict:
    """For each MDP hitter, TV between his most common slot's row (what the MDP uses) and the mix of rows
    weighted by his own 2026 PAs in each slot. Measured only: the design uses the most common slot."""
    own = pd.crosstab(reg["batter"], reg["lineup_slot"].astype("int64"), normalize="index").reindex(columns=shares.index, fill_value=0)
    own = own.reindex(mdp["batter"])
    mix = own.to_numpy() @ shares.to_numpy()
    used = shares.loc[mdp["most_common_lineup_slot"]].to_numpy()
    gap = pd.Series(np.abs(mix - used).sum(axis=1) / 2, index=mdp["batter"].to_numpy())
    return {"quantiles": {str(q): round(float(gap.quantile(q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "max": round(float(gap.max()), 4), "batter_with_max": int(gap.idxmax())}


def run_checks(pa: pd.DataFrame, counts: pd.DataFrame, shares: pd.DataFrame, records: pd.DataFrame) -> dict:
    reg = pa[(pa["season"] == SEASON) & (pa["group"] == "regular")]
    n = counts.sum(axis=1)
    row_err = (shares.sum(axis=1) - 1).abs()
    # Binomial SE of each share, treating PAs as independent. PAs in one game aren't, so this is a rough guide.
    se = np.sqrt(shares * (1 - shares)).div(np.sqrt(n), axis=0)
    small = counts.stack().sort_values().head(5)
    pooled = counts.sum() / counts.to_numpy().sum()
    slot_tv = {int(k): round(tv(shares.loc[k], pooled), 4) for k in shares.index}
    pairs = [(tv(shares.loc[a], shares.loc[b]), int(a), int(b)) for a in shares.index for b in shares.index if a < b]
    far = max(pairs)
    no_align = reg["alignment"].isna()
    late = reg["inning"] >= 9
    extra = reg["inning"] >= EXTRA_INNINGS_START
    mdp = records[records["has_mdp"]]
    # Why the top of the order differs most: the first inning always opens 1-2-3 at '___ 0', and slots 2-3 then
    # come up with more outs or more runners. Excluding the first inning shows how much of the gap it accounts for.
    later = reg[reg["inning"] >= 2]
    later_counts, later_shares = base_out_by_slot(later, SEASON)
    later_pooled = later_counts.sum() / later_counts.to_numpy().sum()
    return {
        "season": SEASON,
        "rows_sum_to_1": bool((row_err <= config.ROW_SUM_TOL).all()),
        "largest_row_sum_error": float(row_err.max()),
        "pas_counted": int(n.sum()),
        "regular_season_pas_in_pa_table": int(len(reg)),
        "bref_regular_season_pas": config.BREF_REGULAR_SEASON_PA[SEASON],
        "every_regular_season_pa_counted": bool(int(n.sum()) == len(reg) == config.BREF_REGULAR_SEASON_PA[SEASON]),
        "by_slot": {int(k): {"pas": int(n[k]),
                             "substitute_pas": int((~reg.loc[reg["lineup_slot"] == k, "is_starter"]).sum()),
                             "no_alignment_pas": int((no_align & (reg["lineup_slot"] == k)).sum()),
                             "inning_9_plus_pas": int((late & (reg["lineup_slot"] == k)).sum()),
                             "extra_inning_pas": int((extra & (reg["lineup_slot"] == k)).sum())} for k in counts.index},
        "empty_cells": int((counts == 0).to_numpy().sum()),
        "smallest_cells": [{"slot": int(k), "base_out": s, "pas": int(v)} for (k, s), v in small.items()],
        "largest_binomial_se": round(float(se.to_numpy().max()), 4),
        "pooled_all_slots": {s: round(float(v), 4) for s, v in pooled.items()},
        "tv_from_pooled_by_slot": slot_tv,
        "largest_tv_between_two_slots": {"tv": round(far[0], 4), "slots": [far[1], far[2]]},
        "first_inning": {
            "share_of_slot_pas_in_inning_1": {int(k): round(float(((reg["lineup_slot"] == k) & (reg["inning"] == 1)).sum() / n[k]), 4)
                                              for k in counts.index},
            "tv_from_pooled_by_slot_innings_2_plus": {int(k): round(tv(later_shares.loc[k], later_pooled), 4)
                                                      for k in later_shares.index}},
        "scope": {
            "postseason_pas_left_out": int(((pa["season"] == SEASON) & (pa["group"] == "postseason")).sum()),
            "no_alignment_pas_kept": int(no_align.sum()),
            "inning_9_plus_pas_kept": int(late.sum()),
            "extra_inning_pas_kept": int(extra.sum()),
            "extra_inning_pas_starting_at_automatic_runner_state": int((reg.loc[extra, "base_out"] == AUTOMATIC_RUNNER_STATE).sum()),
            "substitute_pas_kept": int((~reg["is_starter"]).sum())},
        # The choices Thomas turned down (D079), and how far each would move the table.
        "alternatives_not_chosen": {
            "drop_no_alignment_pas": {"pas_moved": int(no_align.sum()), **shift(shares, reg[~no_align])},
            "drop_innings_9_plus": {"pas_moved": int(late.sum()), **shift(shares, reg[~late])},
            "drop_extra_innings_only": {"pas_moved": int(extra.sum()), **shift(shares, reg[~extra])},
            "add_postseason": {"pas_moved": int(((pa["season"] == SEASON) & (pa["group"] == "postseason")).sum()),
                               **shift(shares, pa[pa["season"] == SEASON].assign(group="regular"))}},
        "mdp_hitters": {
            "hitters": int(len(mdp)),
            "every_slot_in_1_to_9": bool(mdp["most_common_lineup_slot"].isin(counts.index).all()),
            "by_most_common_slot": mdp["most_common_lineup_slot"].value_counts().sort_index().rename(int).to_dict(),
            "share_pas_in_that_slot_quantiles": {str(q): round(float(mdp["share_pas_in_that_slot"].quantile(q)), 3)
                                                 for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "tv_most_common_slot_row_vs_own_slot_mix": own_mix_gap(reg, shares, mdp)}}


def main() -> None:
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group", "batter", "lineup_slot", "is_starter", "base_out", "inning", "alignment"])
    pa["batter"] = pa["batter"].astype("int64")
    counts, shares = base_out_by_slot(pa, SEASON)
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    shares.to_csv(config.BASE_OUT_BY_SLOT_FILE)
    counts.to_csv(config.BASE_OUT_BY_SLOT_COUNTS_FILE)

    records = pd.read_csv(config.BATTER_RECORDS_FILE)
    out = run_checks(pa, counts, shares, records)
    (config.PHASE1_RESULTS_DIR / "base_out_by_slot_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "pooled_all_slots"}, indent=1))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(shares.T.round(4).reindex(BASE_OUT_STATES))


if __name__ == "__main__":
    main()
