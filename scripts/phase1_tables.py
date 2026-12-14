"""Phase 1.1 tables (PLAN 1.1). One mode per substep.

Modes
  pa   Substep 1.1a: the PA table, one row per PA, 2023-2026, regular season and postseason
       (column `group`). Writes config.PA_TABLE_FILE, results/phase1/pa_table_checks.json and
       results/phase1/pa_table_summary.csv. Checks:
         - regular-season PAs and sacrifices vs. Baseball-Reference (Phase 0: both exact)
         - bunts in play plus bunt strikeouts vs. FanGraphs' 2025 share
         - Phase 0's bunt-class and first-pitch alignment counts are reproduced exactly, so the
           definitions carried over unchanged
         - lineup slots: the first 9 PAs of each team-game are 9 different batters, and every
           starter's PAs stay on his first-time-through slot (the batting-order cycle never breaks)
         - integrity: unique PA keys, no unclassified bunt text, our score difference equals
           Statcast's bat_score_diff
  re   Substep 1.1b: RE24 and RE288 from the 2023-2025 regular seasons, innings 1-8, and each PA's
       RE24 run value. Run `pa` first. Adds re_start, re_next and pa_run_value to config.PA_TABLE_FILE
       and writes config.RE24_TABLE_FILE, config.RE288_TABLE_FILE, results/phase1/re_checks.json and
       results/phase1/re_value_by_event.csv. Checks:
         - Phase 0's 2026 table is reproduced when the table is built from 2026 alone
         - RE24 falls with each out and rises with each added runner
         - RE288's 0-0 row matches RE24; RE288 rises with balls and falls with strikes
         - RE(bases empty, 0 out) matches the runs per half-inning, an independent average
         - mean run value is near 0 in the build population
         - comparisons: each season's own table, keys that aren't PAs, summed delta_run_exp

  pitch  Substep 1.1c: the pitch table, one row per located pitch of a real PA, 2023-2026, with its zone
       (config.PITCH_ZONES_FILE), the batter's action, the result, the bunt phase and RE288. Run after `re`,
       phase1_re288_checks.py and phase1_relabel_zones.py. Writes config.PITCH_TABLE_FILE,
       results/phase1/pitch_table_checks.json and pitch_description_map.csv. Checks: every description is
       mapped, each result gives the next pitch's count, each final pitch explains the PA's end, and swing
       rates by zone against FanGraphs' published league figures.

  order  Substep 1.3 (D078): when MLB says each PA was played. Run after `pa` and scripts/phase1_pull_schedule.py.
       Adds play_date, game_order and resumed_part to config.PA_TABLE_FILE (buntrl.data.play_order) and writes
       results/phase1/play_order_checks.json. Checks: every regular-season PA gets a game order; the order matches
       MLB's listed start times on every batter-day with more than one game; ties between games are counted.

Usage: python scripts/phase1_tables.py {pa|re|pitch|order}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import (BASE_OUT_STATES, BUNT_CLASSES, HALF_INNING, PA_KEY, PA_SOURCE_COLS, PLAY_ORDER, TEAM_GAME,  # noqa: E402
                         apply_mlb_bunt_tags, base_out_state, pa_table, pitch_table, play_order)
from buntrl.rewards import pa_run_values, pitch_states, re24_table, re288_table  # noqa: E402

KEPT_GAME_TYPES = config.REGULAR_SEASON_TYPES + config.POSTSEASON_TYPES
RE_PITCH_COLS = PA_KEY + ["game_type", "pitch_number", "inning", "inning_topbot", "on_1b", "on_2b", "on_3b",
                          "outs_when_up", "balls", "strikes", "bat_score", "post_bat_score"]
PITCH_KEY = PA_KEY + ["pitch_number"]
PITCH_SOURCE_COLS = PITCH_KEY + ["game_type", "game_date", "batter", "pitcher", "stand", "p_throws", "inning", "inning_topbot",
                                 "on_1b", "on_2b", "on_3b", "outs_when_up", "balls", "strikes", "description"]


def build_pa_table() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """PA tables for every season, the dropped (non-PA) keys, and score-difference mismatches."""
    frames, dropped, score_mismatch = [], [], {}
    for season in config.SEASONS:
        df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season),
                             columns=PA_SOURCE_COLS + ["bat_score_diff"])
        unexpected = sorted(set(df["game_type"]) - set(KEPT_GAME_TYPES))
        if unexpected:
            raise ValueError(f"{season}: unexpected game types {unexpected} in the raw file")
        pa, d = pa_table(df, season)
        # Statcast's own bat_score_diff on each PA's first pitch should equal our score_diff.
        first = df.sort_values(PA_KEY + ["pitch_number"]).groupby(PA_KEY).head(1).set_index(PA_KEY)
        theirs = first["bat_score_diff"].reindex(pd.MultiIndex.from_frame(pa[PA_KEY])).to_numpy()
        score_mismatch[season] = int((pa["score_diff"].to_numpy() != theirs).sum())
        frames.append(pa)
        dropped.append(d.assign(season=season))
        print(f"{season}: {len(pa):,} PAs ({(pa['group'] == 'regular').sum():,} regular season)", flush=True)
    return pd.concat(frames, ignore_index=True), pd.concat(dropped, ignore_index=True), score_mismatch


def first_nine(pa: pd.DataFrame) -> dict:
    """Lineup-slot checks for one season and group.

    - The first 9 PAs of each team-game are 9 different batters (Phase 0: 100%, regular season).
    - Slots come from each PA's place in the batting-order cycle. If the cycle never breaks, every
      starter's later PAs land on the slot he had the first time through.
    """
    order = pa.sort_values(PA_KEY)
    first = order.groupby(TEAM_GAME, sort=False).head(config.LINEUP_SLOTS)
    g = first.groupby(TEAM_GAME)["batter"]
    size, distinct = g.size(), g.nunique()
    full = size == config.LINEUP_SLOTS
    first_slot = first.drop_duplicates(TEAM_GAME + ["batter"]).set_index(TEAM_GAME + ["batter"])["lineup_slot"]
    st = pa[pa["is_starter"]]
    same = st["lineup_slot"].to_numpy() == first_slot.reindex(
        pd.MultiIndex.from_frame(st[TEAM_GAME + ["batter"]])).to_numpy()
    return {"team_games": int(len(size)), "team_games_with_fewer_than_9_pas": int((~full).sum()),
            "pct_first_9_distinct": round(100 * float((distinct[full] == config.LINEUP_SLOTS).mean()), 3),
            "pct_pas_with_a_slot": round(100 * float(pa["lineup_slot"].notna().mean()), 3),
            "pct_substitute_pas": round(100 * float((~pa["is_starter"]).mean()), 3),
            "pct_starter_pas_on_first_time_slot": round(100 * float(same.mean()), 4)}


def pa_checks(pa: pd.DataFrame, dropped: pd.DataFrame, score_mismatch: dict) -> dict:
    reg = pa[pa["group"] == "regular"]
    by = reg.groupby("season")
    out = {
        "pas_vs_bref": {s: {"ours": int(n), "bref": config.BREF_REGULAR_SEASON_PA[s],
                            "diff": int(n) - config.BREF_REGULAR_SEASON_PA[s]} for s, n in by.size().items()},
        "sac_bunts_vs_bref": {s: {"ours": int(n), "bref": config.BREF_SACRIFICE_HITS[s]}
                              for s, n in by["sac_bunt"].sum().items()},
    }
    # FanGraphs counts from Sports Info Solutions, an outside source, so it also tests the MLB tags.
    in_play_or_k = ["bunt_in_play", "bunt_strikeout"]
    fg = reg[reg["season"] == config.FANGRAPHS_SHARE_SEASON]
    fg26 = reg[reg["season"] == config.RE_TABLE_SEASON]
    fg26 = fg26[pd.to_datetime(fg26["game_date"]) <= pd.Timestamp(config.FANGRAPHS_2026_THROUGH)]
    out["fangraphs_bunts_in_play_plus_bunt_strikeouts"] = {
        "season": config.FANGRAPHS_SHARE_SEASON, "fangraphs_pct_of_pas": 100 * config.FANGRAPHS_2025_BUNT_SHARE,
        "ours_pct_of_pas_text_only": round(100 * float(fg["bunt_class_text"].isin(in_play_or_k).mean()), 3),
        "ours_pct_of_pas_with_mlb_tags": round(100 * float(fg["bunt_class"].isin(in_play_or_k).mean()), 3),
        "through": config.FANGRAPHS_2026_THROUGH, "fangraphs_2026_count": config.FANGRAPHS_2026_BUNTS,
        "ours_2026_count_text_only": int(fg26["bunt_class_text"].isin(in_play_or_k).sum()),
        "ours_2026_count_with_mlb_tags": int(fg26["bunt_class"].isin(in_play_or_k).sum())}
    out["bunts_from_mlb_tags"] = {
        "plays": int(pa["bunt_from_mlb_tag"].sum()),
        "by_season_and_group": {f"{s} {g}": int(n) for (s, g), n in pa.groupby(["season", "group"])["bunt_from_mlb_tag"].sum().items() if n},
        "already_attempts_before": int(((pa["bunt_from_mlb_tag"] == 1) & pa["bunt_class_text"].notna()).sum()),
        "new_attempts": int(((pa["bunt_from_mlb_tag"] == 1) & pa["bunt_class_text"].isna()).sum()),
        "by_event": pa.loc[pa["bunt_from_mlb_tag"] == 1, "events"].value_counts().to_dict()}

    # Phase 0 reproduction: same definitions must give the same counts, cell by cell. The text-only
    # label is the one to compare, because Phase 0 had no MLB tags.
    p0 = pd.read_csv(config.PHASE0_RESULTS_DIR / "check1c_bunt_classes.csv").set_index(
        ["season", "group", "bunt_class"])["pas"]
    ours = pa.groupby(["season", "group", "bunt_class_text"]).size().rename_axis(["season", "group", "bunt_class"]).reindex(p0.index, fill_value=0)
    out["phase0_bunt_classes_reproduced"] = {
        "cells_compared": int(len(p0)),
        "mismatches": {str(k): {"ours": int(ours[k]), "phase0": int(p0[k])} for k in p0.index if ours[k] != p0[k]}}
    # Phase 0 saved a missing label as the text "nan"; keep it as text so it matches ours.
    a0 = pd.read_csv(config.PHASE0_RESULTS_DIR / "check2_alignment_labels.csv", keep_default_na=False)
    a0 = a0[(a0["level"] == "pa_first_pitch") & (a0["column"] == config.IF_ALIGNMENT_COL)] \
        .set_index(["season", "label"])["n"]
    ours_a = reg.assign(label=reg["if_alignment_first"].fillna("nan")).groupby(["season", "label"]).size()
    out["phase0_first_pitch_labels_reproduced"] = {
        "cells_compared": int(len(a0)),
        "labels_not_in_phase0": sorted(map(str, set(ours_a.index) - set(a0.index))),
        "mismatches": {str(k): {"ours": int(ours_a.get(k, 0)), "phase0": int(a0[k])}
                       for k in a0.index if ours_a.get(k, 0) != a0[k]}}

    out["lineup_slots"] = {grp: {s: first_nine(sub) for s, sub in g.groupby("season")}
                           for grp, g in pa.groupby("group")}
    out["dropped_non_pa_keys"] = {f"{s} {grp}": sub["reason"].value_counts().to_dict()
                                  for (s, grp), sub in dropped.groupby(["season", "group"])}
    out["integrity"] = {
        "rows": int(len(pa)),
        "duplicate_pa_keys": int(pa.duplicated(PA_KEY).sum()),
        "unclassified_bunt_des": int(pa["unclassified_bunt_des"].sum()),
        "base_out_states_seen": int(pa["base_out"].nunique()),
        "missing_values": {c: int(pa[c].isna().sum()) for c in
                           ["batter", "pitcher", "base_out", "score_diff", "stand", "p_throws", "events",
                            "runs_in_pa", "runs_to_end_of_half"]},
        "score_diff_vs_statcast_bat_score_diff_mismatches": score_mismatch,
        "pct_with_sum_delta_run_exp": round(100 * float(pa["sum_delta_run_exp"].notna().mean()), 3),
        "alignment_labels_seen": pa["if_alignment_first"].value_counts(dropna=False).rename(str).to_dict(),
    }
    return out


def pa_summary(pa: pd.DataFrame) -> pd.DataFrame:
    """One row per season x group: the numbers a reader checks first."""
    rows = []
    for (season, grp), g in pa.groupby(["season", "group"]):
        cls = g["bunt_class"].value_counts()
        rows.append({
            "season": season, "group": grp, "pas": len(g), "pitches_per_pa": round(g["n_pitches"].mean(), 3),
            "bunt_attempt_pas": int(g["bunt_attempt"].sum()), "bunt_attempt_pct": round(100 * g["bunt_attempt"].mean(), 3),
            **{c: int(cls.get(c, 0)) for c in BUNT_CLASSES},
            "bunts_from_mlb_tags": int(g["bunt_from_mlb_tag"].sum()),
            "sac_bunts": int(g["sac_bunt"].sum()),
            "pct_strategic": round(100 * (g["alignment"] == "Strategic").mean(), 2),
            "pct_normal": round(100 * (g["alignment"] == "Normal").mean(), 2),
            "pct_alignment_missing": round(100 * g["alignment"].isna().mean(), 2),
            "pct_substitute_pas": round(100 * (~g["is_starter"]).mean(), 2),
            "pct_ending_half_inning": round(100 * g["next_base_out"].isna().mean(), 2),
        })
    return pd.DataFrame(rows).sort_values(["group", "season"], ascending=[False, True])


def run_pa() -> None:
    pa, dropped, score_mismatch = build_pa_table()
    tags_path = config.DATA_DIR / config.RAW_MLB_TAGS_FILE
    if tags_path.exists():
        pa = apply_mlb_bunt_tags(pa, pd.read_parquet(tags_path))
    else:
        # The tag pull needs a PA table to find its candidates, so a first build runs without tags.
        print(f"{tags_path.name} not found: building without MLB bunt tags. Run scripts/phase1_pull_bunt_tags.py, then this again.", flush=True)
        pa = pa.assign(bunt_class_text=pa["bunt_class"], bunt_from_mlb_tag=pd.array([0] * len(pa), dtype="int8"))
    config.PA_TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    pa.to_parquet(config.PA_TABLE_FILE, index=False)
    checks = pa_checks(pa, dropped, score_mismatch)
    summary = pa_summary(pa)
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.PHASE1_RESULTS_DIR / "pa_table_checks.json").write_text(json.dumps(checks, indent=2, default=str))
    summary.to_csv(config.PHASE1_RESULTS_DIR / "pa_table_summary.csv", index=False)
    print(json.dumps({k: v for k, v in checks.items() if k != "lineup_slots"}, indent=2, default=str))
    print(json.dumps(checks["lineup_slots"], indent=1))
    print(summary.to_string(index=False))


def load_build_pitches(pa: pd.DataFrame, seasons=config.RE_BUILD_SEASONS, extra_cols=()) -> pd.DataFrame:
    """Every regular-season pitch of the seasons given, with its state, runs to the half's end and is_pa."""
    frames = []
    for season in seasons:
        df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season),
                             columns=RE_PITCH_COLS + list(extra_cols))
        df = df[df["game_type"].isin(config.REGULAR_SEASON_TYPES)]
        frames.append(pitch_states(df).drop(columns=["on_1b", "on_2b", "on_3b", "game_type"]).assign(season=season))
    p = pd.concat(frames, ignore_index=True)
    keys = pa.loc[pa["season"].isin(seasons), PA_KEY].assign(is_pa=True)
    p = p.merge(keys, on=PA_KEY, how="left")
    p["is_pa"] = p["is_pa"].fillna(False).astype(bool)
    return p.sort_values(PA_KEY + ["pitch_number"], ignore_index=True)


def re24_shape_violations(re: pd.Series) -> dict:
    """RE should fall with each out and rise with each added runner."""
    outs, runners = [], []
    for state in BASE_OUT_STATES:
        bases, o = state.split()
        if int(o) < 2 and re[f"{bases} {int(o) + 1}"] >= re[state]:
            outs.append(state)
        for i, base in enumerate("123"):
            if bases[i] == "_":
                more = f"{bases[:i]}{base}{bases[i + 1:]} {o}"
                if re[more] <= re[state]:
                    runners.append(f"{state} -> {more}")
    return {"out_adds_value": outs, "runner_removes_value": runners}


def re288_shape_violations(t: pd.DataFrame) -> dict:
    """RE288 should rise with each ball and fall with each strike. Sparse cells can break this by chance."""
    r = t["re288"].unstack(["balls", "strikes"])
    n = t["n"].unstack(["balls", "strikes"])
    se = t["se"].unstack(["balls", "strikes"])
    bad = []
    total = 0
    for state in r.index:
        for b in range(config.MAX_BALLS + 1):
            for s in range(config.MAX_STRIKES + 1):
                for db, ds, sign, kind in ((1, 0, 1, "ball"), (0, 1, -1, "strike")):
                    if b + db > config.MAX_BALLS or s + ds > config.MAX_STRIKES:
                        continue
                    total += 1
                    gap = sign * (r.loc[state, (b + db, s + ds)] - r.loc[state, (b, s)])
                    if gap < 0:
                        gap_se = np.hypot(se.loc[state, (b, s)], se.loc[state, (b + db, s + ds)])
                        bad.append({"state": state, "from": f"{b}-{s}", "to": f"{b + db}-{s + ds}", "kind": kind,
                                    "wrong_by_runs": round(float(-gap), 3), "z": round(float(-gap / gap_se), 2),
                                    "smaller_cell_n": int(min(n.loc[state, (b, s)], n.loc[state, (b + db, s + ds)]))})
    # z uses the plain standard errors, which ignore that pitches of one half-inning share its runs,
    # and that the two cells of a pair often hold the same PAs. So it is only a rough guide.
    return {"comparisons": total, "violations": len(bad),
            "violations_over_2_se": sum(v["z"] > 2 for v in bad),
            "largest_z": max((v["z"] for v in bad), default=None),
            "worst": sorted(bad, key=lambda v: -v["z"])[:8]}


def re_checks(pa: pd.DataFrame, re24: pd.DataFrame, p: pd.DataFrame, re288: pd.DataFrame) -> dict:
    re = re24["re24"]
    build = pa["season"].isin(config.RE_BUILD_SEASONS) & (pa["group"] == "regular") \
        & (pa["inning"] <= config.RE_TABLE_MAX_INNING)
    out = {"build": {"seasons": list(config.RE_BUILD_SEASONS), "max_inning": config.RE_TABLE_MAX_INNING,
                     "pas": int(build.sum()), "smallest_state": re24["n"].idxmin(), "smallest_state_n": int(re24["n"].min()),
                     "largest_se_runs": round(float(re24["se"].max()), 4)},
           "re24_shape": re24_shape_violations(re)}

    # Phase 0's 2026-only table, rebuilt from the PA table: same definitions, same numbers.
    p0 = pd.read_csv(config.PHASE0_RESULTS_DIR / "extra1_re24_2026.csv").set_index("base_out_state")
    own26 = re24_table(pa, seasons=(config.RE_TABLE_SEASON,))
    out["phase0_2026_table_reproduced"] = {
        "states": int(len(p0)), "n_mismatches": int((own26["n"].reindex(p0.index) != p0["count"]).sum()),
        "max_abs_diff_runs": round(float((own26["re24"].reindex(p0.index) - p0["mean"]).abs().max()), 5)}

    # Is a half-inning's total the same as RE(bases empty, 0 out)? Each half starts in that state.
    b = p[p["inning"] <= config.RE_TABLE_MAX_INNING]
    h = b.groupby(HALF_INNING).agg(start=("bat_score", "first"), end=("post_bat_score", "max"))
    out["runs_per_half_inning"] = {"half_innings": int(len(h)), "runs_per_half": round(float((h["end"] - h["start"]).mean()), 4),
                                   "re24_bases_empty_0_out": round(float(re["___ 0"]), 4)}

    # Does post_bat_score carry over to the next pitch's bat_score? RE288 relies on it.
    same = (p[HALF_INNING].shift(-1) == p[HALF_INNING]).all(axis=1)
    jump = (p["bat_score"].shift(-1) - p["post_bat_score"]).where(same)
    within_key = (p[PA_KEY].shift(-1) == p[PA_KEY]).all(axis=1)
    out["score_continuity"] = {"pitch_pairs": int(same.sum()),
                               "pct_post_score_equals_next_score": round(100 * float((jump == 0)[same].mean()), 4),
                               "pairs_with_a_jump": int(((jump != 0) & same).sum()),
                               "jump_sizes": {int(k): int(v) for k, v in jump[(jump != 0) & same].value_counts().items()},
                               "jumps_within_a_key": int(((jump != 0) & same & within_key).sum()),
                               "jumps_between_keys": int(((jump != 0) & same & ~within_key).sum())}

    # Are all runs credited to a PA? Those that aren't scored in a non-PA key or between keys.
    build_pa = pa[build]
    total = int((h["end"] - h["start"]).sum())
    credited = int(build_pa["runs_in_pa"].sum())
    out["runs_accounted"] = {"runs_in_build_half_innings": total, "runs_credited_to_a_pa": credited,
                             "uncredited": total - credited,
                             "pct_uncredited": round(100 * (total - credited) / total, 3),
                             "pas_with_negative_runs": int((pa["runs_in_pa"] < 0).sum()),
                             "runs_in_pa_counts": {int(k): int(v) for k, v in
                                                   pa["runs_in_pa"].value_counts().sort_index().items()}}

    # RE288 vs. RE24.
    legal = p["balls"].between(0, config.MAX_BALLS) & p["strikes"].between(0, config.MAX_STRIKES)
    in_build = p[p["is_pa"] & (p["inning"] <= config.RE_TABLE_MAX_INNING)]
    first = in_build.groupby(PA_KEY, sort=False).head(1)
    zero = re288.xs((0, 0), level=("balls", "strikes"))["re288"].reindex(BASE_OUT_STATES)
    zero_n = re288.xs((0, 0), level=("balls", "strikes"))["n"].reindex(BASE_OUT_STATES)
    out["re288"] = {
        "cells": int(len(re288)), "empty_cells": int((re288["n"] == 0).sum()),
        "smallest_cell_n": int(re288["n"].min()), "cells_under_30_pitches": int((re288["n"] < 30).sum()),
        "pitches_used": int(re288["n"].sum()), "illegal_count_pitches_dropped": int((~legal[in_build.index]).sum()),
        "first_pitch_rows_not_at_0_0": int(((first["balls"] != 0) | (first["strikes"] != 0)).sum()),
        "max_abs_diff_0_0_row_vs_re24_runs": round(float((zero - re).abs().max()), 5),
        "max_abs_n_diff_0_0_row_vs_re24": int((zero_n - re24["n"]).abs().max()),
        "shape": re288_shape_violations(re288)}

    # What if keys that aren't PAs (truncated_pa, no events) counted in the table? They are moments a
    # batter came up, so leaving them out conditions slightly on what happened next.
    all_first = b.groupby(PA_KEY, sort=False).head(1)
    g = all_first["runs_to_end_of_half"].astype(float).groupby(all_first["base_out"]).mean().reindex(BASE_OUT_STATES)
    pop_gap = (g - re).abs()
    out["non_pa_keys_in_the_table"] = {"keys_added": int((~all_first["is_pa"]).sum()),
                                       "max_abs_change_runs": round(float(pop_gap.max()), 4),
                                       "state_of_max_change": pop_gap.idxmax()}

    # Mean run value: near 0 in the build population by construction; the rest are read against it.
    pa2 = pa.assign(innings=np.where(pa["inning"] <= config.RE_TABLE_MAX_INNING, "1-8", "9+"))
    means = pa2.groupby(["group", "season", "innings"])["pa_run_value"].agg(["size", "mean"])
    out["mean_run_value"] = [{"group": k[0], "season": int(k[1]), "innings": k[2], "pas": int(v["size"]),
                              "mean_runs": round(float(v["mean"]), 4)} for k, v in means.iterrows()]
    out["missing_pa_run_values"] = int(pa["pa_run_value"].isna().sum())

    # Comparison column: summed delta_run_exp (Phase 0 found correlation 0.852-0.854).
    reg = pa2[(pa2["group"] == "regular") & (pa2["innings"] == "1-8") & pa2["sum_delta_run_exp"].notna()]
    out["vs_sum_delta_run_exp"] = {
        int(s): {"corr": round(float(g["pa_run_value"].astype(float).corr(g["sum_delta_run_exp"].astype(float))), 4),
                 "mean_abs_gap_runs": round(float((g["pa_run_value"] - g["sum_delta_run_exp"]).abs().mean()), 4)}
        for s, g in reg.groupby("season")}

    # How much does the table move from season to season? 2026 is valued with a 2023-2025 table.
    own = {s: re24_table(pa, seasons=(s,))["re24"] for s in config.SEASONS}
    w = re24["n"] / re24["n"].sum()
    out["season_tables_vs_pooled"] = {int(s): {"max_abs_diff_runs": round(float((t - re).abs().max()), 4),
                                               "state_of_max": (t - re).abs().idxmax(),
                                               "pa_weighted_mean_abs_diff_runs": round(float(((t - re).abs() * w).sum()), 4),
                                               "pa_weighted_mean_diff_runs": round(float(((t - re) * w).sum()), 4)}
                                      for s, t in own.items()}

    # Bunt classes: descriptive only. Batters choose when to bunt, so this isn't the value of bunting.
    labeled = pa2[(pa2["group"] == "regular") & (pa2["innings"] == "1-8")].assign(
        bunt=lambda d: d["bunt_class"].fillna("no_attempt"),
        period=lambda d: np.where(d["season"].isin(config.RE_BUILD_SEASONS), "2023-2025", "2026"))
    by_bunt = labeled.groupby(["period", "bunt"])["pa_run_value"].agg(["size", "mean"])
    attempts = labeled[labeled["bunt"] != "no_attempt"].groupby("period")["pa_run_value"].agg(["size", "mean"])
    out["mean_run_value_by_bunt_class_innings_1_8"] = [
        {"period": k[0], "bunt": k[1], "pas": int(v["size"]), "mean_runs": round(float(v["mean"]), 3)}
        for k, v in by_bunt.iterrows()] + [
        {"period": k, "bunt": "any_attempt", "pas": int(v["size"]), "mean_runs": round(float(v["mean"]), 3)}
        for k, v in attempts.iterrows()]

    # Sacrifices under different tables: the same plays, valued with the pooled table or a season's
    # own. The gap shows how much a bunt's value depends on noise in the table.
    sac = labeled[labeled["sac_bunt"] == 1]
    tables = {"pooled_2023_2025": re, **{f"own_{s}": own[s] for s in config.SEASONS}}
    out["sac_bunt_value_by_table"] = {
        int(s): {name: round(float(pa_run_values(g, t)["pa_run_value"].mean()), 3) for name, t in tables.items()}
        for s, g in sac.groupby("season")}
    top = sac.groupby(["base_out", "next_base_out"]).size().sort_values(ascending=False).head(5)
    out["most_common_sac_bunt_transitions"] = [
        {"from": a, "to": b, "plays": int(n), "pooled": round(float(re[b] - re[a]), 3),
         "own_2026": round(float(own[config.RE_TABLE_SEASON][b] - own[config.RE_TABLE_SEASON][a]), 3),
         "se_of_pooled_change": round(float(np.hypot(re24.loc[a, "se"], re24.loc[b, "se"])), 3)}
        for (a, b), n in top.items()]
    return out


def value_by_event(pa: pd.DataFrame) -> pd.DataFrame:
    """Mean run value by final event, innings 1-8 of the regular season, next to Phase 0's 2026 figures."""
    reg = pa[(pa["group"] == "regular") & (pa["inning"] <= config.RE_TABLE_MAX_INNING)]
    b, s26 = reg[reg["season"].isin(config.RE_BUILD_SEASONS)], reg[reg["season"] == config.RE_TABLE_SEASON]
    t = pd.DataFrame({"pas_2023_2025": b.groupby("events").size(), "runs_2023_2025": b.groupby("events")["pa_run_value"].mean(),
                      "pas_2026": s26.groupby("events").size(), "runs_2026": s26.groupby("events")["pa_run_value"].mean()})
    p0 = pd.read_csv(config.PHASE0_RESULTS_DIR / "extra1_by_event.csv")
    p0 = p0[p0["season"] == config.RE_TABLE_SEASON].set_index("events")["mean_re24_run_value"]
    t["runs_2026_phase0_own_table"] = p0
    return t.astype(float).round(3).sort_values("pas_2023_2025", ascending=False).rename_axis("events").reset_index()


def run_re() -> None:
    pa = pd.read_parquet(config.PA_TABLE_FILE).drop(columns=["re_start", "re_next", "pa_run_value"], errors="ignore")
    re24 = re24_table(pa)
    pa = pa.join(pa_run_values(pa, re24["re24"]))
    pa.to_parquet(config.PA_TABLE_FILE, index=False)

    p = load_build_pitches(pa)
    re288 = re288_table(p)
    checks = re_checks(pa, re24, p, re288)
    events = value_by_event(pa)

    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table = re24.round(4).rename_axis("base_out")
    for s in config.SEASONS:
        table[f"re24_{s}_only"] = re24_table(pa, seasons=(s,))["re24"].round(4)
    table.reset_index().to_csv(config.RE24_TABLE_FILE, index=False)
    re288.round(4).reset_index().to_csv(config.RE288_TABLE_FILE, index=False)
    events.to_csv(config.PHASE1_RESULTS_DIR / "re_value_by_event.csv", index=False)
    (config.PHASE1_RESULTS_DIR / "re_checks.json").write_text(json.dumps(checks, indent=2, default=str))

    print(json.dumps(checks, indent=1, default=str))
    print(table.to_string())
    print(events.to_string(index=False))


def run_pitch() -> None:
    """Substep 1.1c: the pitch table. Run `pa`, `re`, the RE288 checks and the zone re-labeling first."""
    pa = pd.read_parquet(config.PA_TABLE_FILE)
    zones = pd.read_parquet(config.PITCH_ZONES_FILE, columns=PITCH_KEY + ["zone", "zone_route"])
    re288 = pd.read_csv(config.PHASE1_RESULTS_DIR / "re288_markov_chain.csv").rename(
        columns={"empirical": "re288", "markov_chain": "re288_chain"})[["base_out", "count", "re288", "re288_chain"]]
    frames, seasons, map_rows = [], {}, []
    for season in config.SEASONS:
        raw = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season), columns=PITCH_SOURCE_COLS)
        t, count_check = pitch_table(raw, pa[pa["season"] == season])
        t[PITCH_KEY] = t[PITCH_KEY].astype("int64")
        map_rows.append(t.groupby("description").size().rename(season))
        m = t.merge(zones, on=PITCH_KEY, how="left")
        located = m["zone"].notna()
        unlocated = m.loc[~located, "description"].value_counts().to_dict()
        # An unlocated pitch has no zone, so it leaves the simulations (2026-10-28).
        m = m[located].copy()
        m["base_out"] = base_out_state(m)
        m["count"] = m["balls"].astype(int).astype(str) + "-" + m["strikes"].astype(int).astype(str)
        m = m.merge(re288, on=["base_out", "count"], how="left")
        # A PA with no first-pitch alignment leaves the simulations as a whole (2026-10-30).
        m["in_simulator"] = m["alignment"].notna()
        seasons[season] = {"raw_pitches": int(len(raw)), "not_in_a_real_pa": int(len(raw) - len(t)), "no_location": int((~located).sum()),
                           "rows": int(len(m)), "rows_not_in_simulator_no_alignment": int((~m["in_simulator"]).sum()),
                           "unlocated_by_description": unlocated, **count_check}
        frames.append(m[["season", "group", "game_type", "game_date", "game_pk", "at_bat_number", "pitch_number", "batter", "pitcher", "stand", "p_throws",
                         "inning", "inning_topbot", "base_out", "base_out_start", "balls", "strikes", "count", "zone", "zone_route", "description", "action",
                         "result", "is_final_pitch", "bunt_attempt_pa", "bunt_class", "bunt_phase", "alignment", "lineup_slot", "in_simulator", "re288", "re288_chain"]])
        print(f"{season}: {len(m):,} rows", flush=True)
    table = pd.concat(frames, ignore_index=True)
    table.to_parquet(config.PITCH_TABLE_FILE, index=False)

    # Every description, with what it maps to and how many there are.
    counts = pd.concat(map_rows, axis=1).fillna(0).astype(int)
    mapping = pd.DataFrame([{"description": d, "result": config.PITCH_RESULT_MAP[d][0], "action": config.PITCH_RESULT_MAP[d][1], **counts.loc[d].to_dict()}
                            for d in counts.sort_values(config.RE_TABLE_SEASON, ascending=False).index])
    mapping.to_csv(config.PHASE1_RESULTS_DIR / "pitch_description_map.csv", index=False)

    reg = table[table["group"] == "regular"]
    no_bunt = reg[reg["action"] != "bunt"]
    fair_pas = pa[(pa["bunt_class"] == "bunt_in_play")].groupby("season").size()
    attempt_pas = pa[pa["bunt_attempt"] == 1]
    seen = table[table["action"] == "bunt"][PA_KEY].drop_duplicates().assign(seen=True)
    lost = attempt_pas.merge(seen.astype({"game_pk": "Int64", "at_bat_number": "Int64"}), on=PA_KEY, how="left")["seen"].isna().sum()
    swing = no_bunt.groupby(["season", "zone"])["action"].apply(lambda s: float((s == "swing").mean())).unstack()
    checks = {
        "by_season": seasons, "rows": int(len(table)), "actions": table["action"].value_counts().to_dict(), "results": table["result"].value_counts().to_dict(),
        "action_none_rows": int((table["action"] == "none").sum()), "missing_re288": int(table["re288"].isna().sum()),
        "missing_zone": int(table["zone"].isna().sum()), "bunt_phase_rows": table["bunt_phase"].value_counts().to_dict(),
        "fair_bunt_pitches_by_season": table[table["result"] == "fair_bunt"].groupby("season").size().to_dict(),
        "fair_bunt_pas_by_season": fair_pas.to_dict(),
        "attempt_pas_with_no_located_attempt_pitch": int(lost),
        "swing_rate_by_zone_pct": {int(s): {z: round(100 * float(v), 1) for z, v in r.items()} for s, r in swing.iterrows()},
        "fangraphs_2019_swing_rate_pct": {config.ZONE_NAME[z]: 100 * v for z, v in config.FANGRAPHS_2019_SWING_RATES.items()},
        "pitches_per_pa_located": {int(s): round(float(len(g) / g[PA_KEY].drop_duplicates().shape[0]), 3) for s, g in reg.groupby("season")}}
    (config.PHASE1_RESULTS_DIR / "pitch_table_checks.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str))
    print(mapping.to_string(index=False))


def run_order() -> None:
    """Substep 1.3 (D078): play_date, game_order and resumed_part for every PA, from MLB's schedule."""
    order_cols = ["play_date", "game_order", "resumed_part"]
    pa = pd.read_parquet(config.PA_TABLE_FILE).drop(columns=order_cols, errors="ignore")
    sched = pd.read_parquet(config.DATA_DIR / config.RAW_MLB_SCHEDULE_FILE)
    plays = pd.read_parquet(config.DATA_DIR / config.RAW_MLB_RESUMED_PLAYS_FILE)
    pa = pa.join(play_order(pa, sched, plays))
    pa.to_parquet(config.PA_TABLE_FILE, index=False)

    reg = pa[pa["group"] == "regular"]
    moved = reg[reg["resumed_part"] == 1]
    # Each game part's listed start: a resumed part's is its resumption listing's, any other PA's is its game's first listing.
    played = sched[sched["status"].isin(config.SCHEDULE_PLAYED_STATUSES)]
    first_start = played[played["resumed_from_date"].isna()].drop_duplicates("game_pk").set_index("game_pk")["start_time_utc"]
    resume_start = played[played["resumed_from_date"].notna()].drop_duplicates("game_pk").set_index("game_pk")["start_time_utc"]
    parts = reg[["batter"] + PLAY_ORDER[:3] + ["resumed_part"]].drop_duplicates()
    start = np.where(parts["resumed_part"] == 1, parts["game_pk"].map(resume_start), parts["game_pk"].map(first_start))
    parts = parts.assign(start=pd.to_datetime(start, utc=True)).sort_values(["batter"] + PLAY_ORDER[:3])
    multi = parts.groupby(["batter", "play_date"])["game_pk"].transform("size") > 1
    days = parts[multi].groupby(["batter", "play_date"])
    in_start_order = days["start"].apply(lambda s: s.is_monotonic_increasing and s.is_unique)
    tied = days["game_order"].apply(lambda s: not s.is_unique)
    checks = {
        "regular_pas": int(len(reg)), "regular_pas_with_no_game_order": int(reg["game_order"].isna().sum()),
        "postseason_pas_with_no_game_order": int(pa.loc[pa["group"] == "postseason", "game_order"].isna().sum()),
        "pas_played_after_a_resumption": int(len(moved)),
        "of_them_bunt_attempts": int(moved["bunt_attempt"].sum()),
        "pas_whose_play_date_differs_from_game_date": int((pa["play_date"] != pa["game_date"]).sum()),
        "regular_pas_by_game_order": reg["game_order"].value_counts().sort_index().rename(str).to_dict(),
        "batter_days_with_more_than_one_game_part": int(len(in_start_order)),
        "of_them_order_matches_listed_start_times": int(in_start_order.sum()),
        "of_them_two_games_share_a_game_order": int(tied.sum()),
        "shared_game_order_examples": parts[multi].set_index(["batter", "play_date"]).loc[tied[tied].index].reset_index()
                                      .astype({"start": str}).head(10).to_dict("records")}
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.PHASE1_RESULTS_DIR / "play_order_checks.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str))


def main() -> None:
    modes = {"pa": run_pa, "re": run_re, "pitch": run_pitch, "order": run_order}
    if sys.argv[1:2] and sys.argv[1] in modes:
        modes[sys.argv[1]]()
    else:
        sys.exit(f"usage: python scripts/phase1_tables.py {{{'|'.join(modes)}}}")


if __name__ == "__main__":
    main()
