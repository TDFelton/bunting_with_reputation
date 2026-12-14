"""PLAN 1.6a: one row per regular-season swing-away ball in play, 2023-2026 (D109-D110).

A swing-away ball in play is the final pitch of a PA with no bunt attempt, swung at and put in play (pitch table).
For each: the zone and count of that pitch, the PA's first-pitch alignment f, the batter's as-of speed and xwOBA
(validation versions, D055), its outcome class (D110), and for runner advancement (D109 Q3):
  base_out_bip   the base-out state at the ball-in-play pitch (it differs from the PA's start after a steal, wild
                 pitch or similar earlier in the PA)
  runs_on_bip    runs scored on that pitch: post_bat_score - bat_score on the final pitch (raw Statcast)
  end_base_out   the state the next batter starts from (the PA table's next_base_out), or 'end' when the play
                 ended the half-inning or the game (walk_off marks a game ended before the third out)
2026 rows are kept for the 1.8 check and are not used in any fit (A9). in_simulator marks D081's pitches.

Checks, written to the JSON: counts by season and class; every event mapped; runs never negative and never more
than the PA's runs; no runs before the ball in play when the state didn't change; a home run clears the bases
and scores every runner plus the batter; outs added by class; classes seen in states where they can't happen.
Writes data/derived/bip_table.parquet and results/phase1/bip_table_checks.json.
Usage: python scripts/phase1_bip_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.bip import INNING_OVER, bip_class, outs, runners  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402

FIT = list(config.SIM_FIT_SEASONS)


def final_pitch_scores(season: int) -> pd.DataFrame:
    """bat_score and post_bat_score of every pitch in one raw season file, one row per pitch."""
    r = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season),
                        columns=PA_KEY + ["pitch_number", "bat_score", "post_bat_score"]).drop_duplicates()
    assert not r.duplicated(PA_KEY + ["pitch_number"]).any(), f"{season}: one pitch with two scores"
    return r


def main() -> None:
    seasons = list(config.BIP_SEASONS)
    pt = pd.read_parquet(config.PITCH_TABLE_FILE, filters=[("season", "in", seasons), ("group", "==", "regular")],
                         columns=["season", "game_pk", "at_bat_number", "pitch_number", "is_final_pitch", "action",
                                  "result", "bunt_attempt_pa", "in_simulator", "zone", "count", "base_out",
                                  "base_out_start"])
    bip = pt[pt["is_final_pitch"] & (pt["action"] == "swing") & (pt["result"] == "in_play") & (pt["bunt_attempt_pa"] == 0)]
    bip = bip.drop(columns=["is_final_pitch", "action", "result", "bunt_attempt_pa"]).rename(
        columns={"base_out": "base_out_bip"})

    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("season", "in", seasons), ("group", "==", "regular")],
                         columns=PA_KEY + ["play_date", "batter", "inning", "inning_topbot", "lineup_slot", "base_out",
                                           "alignment", "events", "runs_in_pa", "next_base_out", "bunt_attempt"])
    assert not pa.duplicated(PA_KEY).any()
    pa["last_play_of_game"] = pa.groupby("game_pk")["at_bat_number"].transform("max") == pa["at_bat_number"]
    feats = pd.read_parquet(config.BATTER_FEATURES_FILE, columns=PA_KEY + ["speed", "xwoba"])
    scores = pd.concat([final_pitch_scores(s) for s in seasons])

    n0 = len(bip)
    t = (bip.merge(pa, on=PA_KEY, how="left", validate="1:1", indicator=True)
            .merge(feats, on=PA_KEY, how="left", validate="1:1")
            .merge(scores, on=PA_KEY + ["pitch_number"], how="left", validate="1:1"))
    assert len(t) == n0 and (t.pop("_merge") == "both").all(), "a ball in play with no PA row"
    assert (t["bunt_attempt"] == 0).all() and (t["base_out"] == t["base_out_start"]).all()
    t = t.drop(columns=["bunt_attempt", "base_out"])
    t["bip_class"] = bip_class(t["events"]).to_numpy()
    t["runs_on_bip"] = (t["post_bat_score"] - t["bat_score"]).astype(int)
    # A walk-off ends the game before the third out: the home team's last play, with the winning run scoring on it.
    t["walk_off"] = (t.pop("last_play_of_game") & (t["inning_topbot"] == "Bot") & (t["runs_on_bip"] > 0)
                     & t["next_base_out"].isna())
    t["end_base_out"] = t["next_base_out"].astype(object).where(t["next_base_out"].notna(), INNING_OVER)
    t = t.drop(columns=["next_base_out", "bat_score", "post_bat_score"])
    t = t.sort_values(["play_date", "game_pk", "at_bat_number"]).reset_index(drop=True)
    cols = ["season", "play_date", "game_pk", "at_bat_number", "pitch_number", "batter", "inning", "inning_topbot",
            "lineup_slot", "in_simulator", "zone", "count", "alignment", "speed", "xwoba", "base_out_start",
            "base_out_bip", "events", "bip_class", "runs_on_bip", "runs_in_pa", "end_base_out", "walk_off"]
    t = t[cols]

    # --- checks ---
    fit = t[t["season"].isin(FIT) & t["in_simulator"]]
    before = t["runs_in_pa"] - t["runs_on_bip"]
    same = t["base_out_bip"] == t["base_out_start"]
    hr = t[t["bip_class"] == "home_run"]
    added = np.where(t["walk_off"], np.nan, outs(t["end_base_out"]) - outs(t["base_out_bip"]))
    bases = t["base_out_bip"].str[:3]
    impossible = {
        "double_play_bases_empty": int(((t["bip_class"] == "double_play") & (bases == "___")).sum()),
        "sac_fly_no_runner_on_3rd": int(((t["bip_class"] == "sac_fly") & (bases.str[2] != "3")).sum()),
        "sac_fly_two_outs": int(((t["bip_class"] == "sac_fly") & (outs(t["base_out_bip"]) == 2)).sum()),
        "double_play_two_outs": int(((t["bip_class"] == "double_play") & (outs(t["base_out_bip"]) == 2)).sum())}
    checks = {
        "rows_by_season": t["season"].value_counts().sort_index().to_dict(),
        "fit_rows_2023_2025_in_simulator": len(fit),
        "fit_rows_by_alignment": fit["alignment"].value_counts().to_dict(),
        "fit_class_counts": fit["bip_class"].value_counts().to_dict(),
        "fit_event_counts": fit["events"].value_counts().to_dict(),
        "not_in_simulator_by_season": t.loc[~t["in_simulator"], "season"].value_counts().sort_index().to_dict(),
        "missing": {c: int(t[c].isna().sum()) for c in ["zone", "alignment", "speed", "xwoba", "lineup_slot"]},
        "missing_in_fit_rows": {c: int(fit[c].isna().sum()) for c in ["zone", "alignment", "speed", "xwoba"]},
        "state_changed_before_bip": {"rows": int((~same).sum()), "fit_rows": int((fit["base_out_bip"] != fit["base_out_start"]).sum())},
        "runs_on_bip_negative": int((t["runs_on_bip"] < 0).sum()),
        "runs_before_bip_negative": int((before < 0).sum()),
        "runs_before_bip_when_state_unchanged": int((before[same] != 0).sum()),
        "runs_before_bip_total": int(before.sum()),
        "home_runs": len(hr),
        "home_runs_not_clearing_bases": int(((hr["end_base_out"] != INNING_OVER) & (hr["end_base_out"].str[:3] != "___")).sum()),
        "home_runs_runs_not_runners_plus_one": int((hr["runs_on_bip"] != runners(hr["base_out_bip"]) + 1).sum()),
        "walk_offs": int(t["walk_off"].sum()),
        "walk_offs_by_class": t.loc[t["walk_off"], "bip_class"].value_counts().to_dict(),
        "outs_added_by_class": pd.DataFrame({"c": t["bip_class"], "o": added}).dropna()
                                 .groupby("c")["o"].value_counts().unstack(fill_value=0)
                                 .rename(columns=lambda v: str(int(v))).to_dict("index"),
        "class_in_a_state_where_it_cannot_happen": impossible}
    assert checks["runs_on_bip_negative"] == 0 and checks["runs_before_bip_negative"] == 0

    config.BIP_TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(config.BIP_TABLE_FILE, index=False)
    out = json.loads(json.dumps(checks, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    config.BIP_TABLE_CHECKS_FILE.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
