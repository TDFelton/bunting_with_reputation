"""PLAN 1.7a: one row per regular-season bunt-attempt PA, 2023-2026 (D125).

A bunt-attempt PA has at least one bunt attempt (PA table `bunt_attempt`; pitch table action 'bunt'). For each:
  - the PA's start state and situation group (bunts.situation), alignment f, as-of speed and xwOBA (validation
    versions, D055), and speed group (terciles of the 2023-2025 rows' speeds, D125 Q11; cut points in the JSON)
  - the first attempt: pitch number, count, zone, and the base-out state at that pitch
  - every attempt's result in order (fair_bunt, foul_bunt, missed_bunt) and the pitches before and after
  - how the PA ended: bunt_class (bunt_in_play, bunt_strikeout, other_ending), the final pitch's action and result,
    and `events`
  - for runner advancement (as 1.6a, D109 Q3): the state at the final pitch, runs on it (raw Statcast
    post_bat_score - bat_score), the next PA's state ('end' if the half ended), and walk_off (as D111)
in_simulator is True when every pitch of the PA is in the simulator (located, with a first-pitch alignment).
2026 rows are kept for the 1.8 check and never fitted (A9).

Checks, written to the JSON: PAs match the PA table; a fair bunt ends the PA exactly when bunt_class is
bunt_in_play; every PA has a first attempt; a two-strike foul bunt ends the PA as a strikeout; attempt and event
counts; runs never negative.
Writes data/derived/bunt_table.parquet and results/phase1/bunt_table_checks.json.
Usage: python scripts/phase1_bunt_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.bip import INNING_OVER  # noqa: E402
from buntrl.bunts import situation, speed_cuts, speed_group  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402
from phase1_bip_table import final_pitch_scores  # noqa: E402

ATTEMPT_RESULTS = ("fair_bunt", "foul_bunt", "missed_bunt")


def main() -> None:
    seasons = list(config.BIP_SEASONS)
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("season", "in", seasons), ("group", "==", "regular")],
                         columns=PA_KEY + ["season", "play_date", "batter", "inning", "inning_topbot", "lineup_slot",
                                           "base_out", "alignment", "bunt_attempt", "bunt_class", "sac_bunt", "events",
                                           "runs_in_pa", "next_base_out"])
    pa["last_play_of_game"] = pa.groupby("game_pk")["at_bat_number"].transform("max") == pa["at_bat_number"]
    pa = pa[pa["bunt_attempt"] == 1].drop(columns="bunt_attempt")
    pt = pd.read_parquet(config.PITCH_TABLE_FILE, filters=[("season", "in", seasons), ("group", "==", "regular")],
                         columns=PA_KEY + ["pitch_number", "count", "zone", "base_out", "action", "result",
                                           "is_final_pitch", "in_simulator", "bunt_attempt_pa"])
    pt = pt[pt["bunt_attempt_pa"] == 1].merge(pa[PA_KEY], on=PA_KEY).sort_values(PA_KEY + ["pitch_number"])
    att = pt[pt["action"] == "bunt"]
    first = att.groupby(PA_KEY).head(1).set_index(PA_KEY)
    last = pt[pt["is_final_pitch"]].set_index(PA_KEY)
    g = pt.groupby(PA_KEY)
    per = pd.DataFrame({
        "first_attempt_pitch": first["pitch_number"], "first_attempt_count": first["count"],
        "first_attempt_zone": first["zone"], "base_out_first_attempt": first["base_out"],
        "attempts": att.groupby(PA_KEY)["result"].agg(",".join), "n_attempts": att.groupby(PA_KEY).size(),
        "n_pitches": g.size(), "in_simulator": g["in_simulator"].all(),
        "final_action": last["action"], "final_result": last["result"], "final_pitch": last["pitch_number"],
        "final_count": last["count"], "base_out_final": last["base_out"]}).reset_index()
    per["pitches_before_first_attempt"] = per["first_attempt_pitch"] - 1

    t = pa.merge(per, on=PA_KEY, how="left", validate="1:1")
    t["in_simulator"] = t["in_simulator"].astype("boolean").fillna(False).astype(bool)   # a PA with no pitch rows isn't
    feats = pd.read_parquet(config.BATTER_FEATURES_FILE, columns=PA_KEY + ["speed", "xwoba"])
    t = t.merge(feats, on=PA_KEY, how="left", validate="1:1")
    scores = pd.concat([final_pitch_scores(s) for s in seasons])
    t = t.merge(scores, left_on=PA_KEY + ["final_pitch"], right_on=PA_KEY + ["pitch_number"], how="left").drop(
        columns="pitch_number")
    t["runs_on_final"] = t["post_bat_score"] - t["bat_score"]
    t["walk_off"] = (t.pop("last_play_of_game") & (t["inning_topbot"] == "Bot") & (t["runs_on_final"] > 0)
                     & t["next_base_out"].isna())
    t["end_base_out"] = t["next_base_out"].astype(object).where(t["next_base_out"].notna(), INNING_OVER)
    t = t.drop(columns=["next_base_out", "bat_score", "post_bat_score"]).rename(columns={"base_out": "base_out_start"})
    t["situation"] = situation(t["base_out_start"])
    fit = t["season"].isin(config.SIM_FIT_SEASONS)
    cuts = speed_cuts(t.loc[fit, "speed"])
    t["speed_group"] = speed_group(t["speed"], cuts).to_numpy()
    t = t.sort_values(["play_date", "game_pk", "at_bat_number"]).reset_index(drop=True)

    # --- checks ---
    f = t[t["season"].isin(config.SIM_FIT_SEASONS)]
    no_pitch_rows = t[t["first_attempt_count"].isna()]
    fair_end = t["final_result"] == "fair_bunt"
    two_strike_foul = (t["final_result"] == "foul_bunt") & t["final_count"].str.endswith("2")
    checks = {
        "pas_by_season": t["season"].value_counts().sort_index().to_dict(),
        "pas_without_bunt_attempt_pitches": no_pitch_rows[PA_KEY + ["season", "bunt_class", "events"]].to_dict("records"),
        "speed_tercile_cuts_ft_per_s": cuts,
        "fit_2023_2025": {
            "pas": len(f), "in_simulator": int(f["in_simulator"].sum()),
            "attempt_results": pd.Series(",".join(f["attempts"].dropna()).split(",")).value_counts().to_dict(),
            "first_attempt_count": f["first_attempt_count"].value_counts().to_dict(),
            "situations": f["situation"].value_counts().to_dict(),
            "speed_groups": f["speed_group"].value_counts().to_dict(), "no_speed": int(f["speed"].isna().sum()),
            "bunt_class": f["bunt_class"].value_counts().to_dict(),
            "fair_bunt_events": f.loc[f["final_result"] == "fair_bunt", "events"].value_counts().to_dict(),
            "ended_by_swing_away_or_take": f.loc[f["bunt_class"] == "other_ending", "final_action"].value_counts().to_dict(),
            "walk_offs": int(f["walk_off"].sum())},
        "fair_bunt_final_vs_bunt_in_play": pd.crosstab(fair_end, t["bunt_class"]).to_dict(),
        "two_strike_foul_bunt_endings": {"pas": int(two_strike_foul.sum()),
                                         "events": t.loc[two_strike_foul, "events"].value_counts().to_dict()},
        "runs_on_final_negative": int((t["runs_on_final"] < 0).sum())}
    assert checks["runs_on_final_negative"] == 0

    t.to_parquet(config.BUNT_TABLE_FILE, index=False)
    config.BUNT_TABLE_CHECKS_FILE.write_text(json.dumps(jsonable(checks), indent=1, default=str))
    print(json.dumps(jsonable(checks), indent=1, default=str))


if __name__ == "__main__":
    main()
