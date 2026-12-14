"""Can bat tracking find fair bunts that `des` doesn't label? (Option A4, added 2026-11-02.)

Errors and fielder's choices are logged as outcomes, but their `des` text never names the batted-ball
type, so a bunt that ends in one looks like any other ground ball (Phase 0 Check 1f). Bat tracking may
separate them: a bunt barely moves the bat. This script:

  1. Compares bat_speed and swing_length on known fair bunts vs. other balls in play.
  2. Counts plays that look like bunts by bat speed but aren't labeled, by final event.
  3. Checks the other direction: labeled bunts with a real swing's bat speed.
  4. Looks up a few flagged plays in MLB StatsAPI's game feed (config.A4_STATSAPI_SAMPLE requests), to see
     whether MLB's own `bunt_grounder` tag agrees. Those feeds are saved in data/check1_statsapi/.

Writes results/phase1/bunt_recovery_check.json and bunt_recovery_flagged_plays.csv. Nothing else changes.
Usage: python scripts/phase1_bunt_recovery_check.py
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402

ERROR_FC_EVENTS = ("field_error", "fielders_choice", "fielders_choice_out")
FEED_DIR = config.DATA_DIR / "check1_statsapi"
FEED_URL = "https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"


def in_play_plays(pa: pd.DataFrame) -> pd.DataFrame:
    """The final pitch of every regular-season PA that ended with a ball in play."""
    frames = []
    for season in config.SEASONS:
        df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season),
                             columns=PA_KEY + ["game_type", "pitch_number", "description", "launch_speed", "launch_angle",
                                               "hit_distance_sc", "bb_type", "bat_speed", "swing_length", "balls", "strikes"])
        df = df[df["game_type"].isin(config.REGULAR_SEASON_TYPES)].sort_values(PA_KEY + ["pitch_number"])
        last = df.groupby(PA_KEY, sort=False).tail(1)
        last = last[last["description"].isin(config.IN_PLAY_DESCRIPTIONS)].drop(columns="game_type")
        frames.append(last.merge(pa[pa["season"] == season], on=PA_KEY))
    out = pd.concat(frames, ignore_index=True)
    for c in ("bat_speed", "swing_length", "launch_speed", "launch_angle", "hit_distance_sc"):
        out[c] = out[c].astype(float)
    return out


def quantiles(s: pd.Series) -> dict:
    return {"present": round(float(s.notna().mean()), 3),
            **{f"p{int(q * 100)}": round(float(s.quantile(q)), 1) for q in (0.05, 0.5, 0.95)}}


def statsapi_trajectory(game_pk: int, at_bat_number: int) -> dict:
    """MLB's batted-ball tag for one play, from the game's live feed (saved after the first request)."""
    path = FEED_DIR / f"feed_live_{game_pk}.json"
    if path.exists():
        feed = json.loads(path.read_text(encoding="utf-8"))
    else:
        req = urllib.request.Request(FEED_URL.format(game_pk=game_pk), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as response:
            raw = response.read().decode("utf-8")
        FEED_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(raw, encoding="utf-8")
        feed = json.loads(raw)
    play = next(x for x in feed["liveData"]["plays"]["allPlays"] if x["about"]["atBatIndex"] == at_bat_number - 1)
    hits = [e["hitData"] for e in play["playEvents"] if "hitData" in e]
    return {"statsapi_trajectory": hits[-1].get("trajectory") if hits else None,
            "statsapi_description": play["result"].get("description", "")[:120]}


def main() -> None:
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group", "game_pk", "at_bat_number", "batter", "base_out",
                                                        "bunt_class_text", "events", "des", "pa_run_value", "alignment"])
    # This check is about what the text misses, so it uses the label from the text alone.
    pa = pa.rename(columns={"bunt_class_text": "bunt_class"}).assign(bunt_attempt=lambda d: d["bunt_class"].notna().astype("int8"))
    pa = pa[pa["group"] == "regular"]
    p = in_play_plays(pa)
    known = p["bunt_class"] == "bunt_in_play"
    is_ef = p["events"].isin(ERROR_FC_EVENTS)
    out = {"thresholds_mph": list(config.BUNT_BAT_SPEED_SENSITIVITY), "main_threshold_mph": config.BUNT_BAT_SPEED_MAX}

    out["bat_tracking_by_season"] = {
        int(s): {"known_fair_bunts": {"n": int((known & (p["season"] == s)).sum()),
                                      "bat_speed": quantiles(g.loc[known[g.index], "bat_speed"]),
                                      "swing_length": quantiles(g.loc[known[g.index], "swing_length"])},
                 "other_in_play": {"n": int((~known & (p["season"] == s)).sum()),
                                   "bat_speed": quantiles(g.loc[~known[g.index], "bat_speed"]),
                                   "swing_length": quantiles(g.loc[~known[g.index], "swing_length"])}}
        for s, g in p.groupby("season")}

    edges = [0, 10, 20, 25, 30, 35, 40, 45, 50, 55, 60, 200]
    bins = pd.cut(p["bat_speed"], edges, right=False)
    hist = pd.crosstab(bins, known).rename(columns={True: "known_fair_bunts", False: "other_in_play"})
    out["bat_speed_histogram"] = {str(k): {c: int(v) for c, v in r.items()} for k, r in hist.iterrows()}

    rows = []
    for t in config.BUNT_BAT_SPEED_SENSITIVITY:
        low = p["bat_speed"] < t
        for s, g in p.groupby("season"):
            i = g.index
            rows.append({"season": int(s), "threshold_mph": t,
                         "known_bunts_with_tracking": int((known[i] & g["bat_speed"].notna()).sum()),
                         "known_bunts_under_threshold": int((known[i] & low[i]).sum()),
                         "error_fc_with_tracking": int((is_ef[i] & g["bat_speed"].notna()).sum()),
                         "error_fc_under_threshold": int((is_ef[i] & low[i]).sum()),
                         "other_unlabeled_under_threshold": int((~known[i] & ~is_ef[i] & low[i]).sum())})
    out["by_threshold"] = rows

    low = p["bat_speed"] < config.BUNT_BAT_SPEED_MAX
    hidden = p[low & ~known]
    out["unlabeled_low_bat_speed_by_event"] = hidden.groupby("season")["events"].value_counts().unstack(0).fillna(0).astype(int).to_dict()
    out["labeled_bunts_with_a_swing_speed"] = {
        "plays": int((known & (p["bat_speed"] >= config.BUNT_BAT_SPEED_MAX)).sum()),
        "of_known_with_tracking": int((known & p["bat_speed"].notna()).sum()),
        "examples": p.loc[known & (p["bat_speed"] >= config.BUNT_BAT_SPEED_MAX), ["season", "bat_speed", "swing_length", "events", "des"]]
                     .head(5).assign(des=lambda d: d["des"].str[:110]).to_dict("records")}

    # How much is hidden in total? Scale by tracking coverage among known bunts that season.
    ef_low = p[is_ef & low]
    scale = []
    for s, g in ef_low.groupby("season"):
        cover = float(p.loc[known & (p["season"] == s), "bat_speed"].notna().mean())
        found = len(g)
        scale.append({"season": int(s), "found": found, "tracking_coverage_on_known_bunts": round(cover, 3),
                      "scaled_estimate": int(round(found / cover)),
                      "known_fair_bunts": int((known & (p["season"] == s)).sum())})
    out["error_fc_bunts_found"] = scale
    out["error_fc_found_detail"] = {
        "by_event": ef_low["events"].value_counts().to_dict(),
        "already_bunt_attempts_other_ending": int((ef_low["bunt_class"] == "other_ending").sum()),
        "not_counted_as_attempts_at_all": int(ef_low["bunt_class"].isna().sum()),
        "mean_run_value": round(float(ef_low["pa_run_value"].mean()), 3),
        "mean_run_value_all_known_fair_bunts": round(float(p.loc[known, "pa_run_value"].mean()), 3),
        "top_states": ef_low["base_out"].value_counts().head(5).to_dict()}

    keep = ["season", "game_pk", "at_bat_number", "base_out", "alignment", "events", "bat_speed", "swing_length", "launch_speed",
            "launch_angle", "hit_distance_sc", "bb_type", "bunt_class", "pa_run_value", "des"]
    ef_low.sort_values(["season", "game_pk", "at_bat_number"])[keep].to_csv(config.PHASE1_RESULTS_DIR / "bunt_recovery_flagged_plays.csv", index=False)

    # A few lookups in MLB's own feed: 2 per flagged-event type where possible, plus a real-swing control.
    sample = ef_low[ef_low["season"] == config.RE_TABLE_SEASON].sort_values(["game_pk", "at_bat_number"])
    sample = sample.groupby("events", group_keys=False).head(max(1, config.A4_STATSAPI_SAMPLE // 3)).head(config.A4_STATSAPI_SAMPLE)
    looked = []
    for _, r in sample.iterrows():
        try:
            info = statsapi_trajectory(int(r["game_pk"]), int(r["at_bat_number"]))
        except Exception as exc:  # report the failure and keep going; this is only a cross-check
            info = {"statsapi_trajectory": f"lookup failed: {type(exc).__name__}", "statsapi_description": ""}
        looked.append({"game_pk": int(r["game_pk"]), "at_bat_number": int(r["at_bat_number"]), "events": r["events"],
                       "bat_speed": r["bat_speed"], "launch_speed": r["launch_speed"], "des": r["des"][:110], **info})
    out["statsapi_cross_check"] = looked

    # A second group: outs and singles with a bunt's bat speed and no "bunt" in des. Bunts, or something else?
    low_cut = config.BUNT_BAT_SPEED_SENSITIVITY[0]
    other = p[(p["bat_speed"] < low_cut) & ~known & ~is_ef]
    out["other_events_with_a_bunts_bat_speed"] = {
        "under_mph": low_cut, "plays": int(len(other)), "by_event": other["events"].value_counts().to_dict(),
        "by_season": other["season"].value_counts().sort_index().to_dict(),
        "under_10_mph": int((other["bat_speed"] < 10).sum()), "mean_run_value": round(float(other["pa_run_value"].mean()), 3)}
    pick = other[other["season"] == config.RE_TABLE_SEASON].sort_values(["game_pk", "at_bat_number"]).groupby("events", group_keys=False).head(2).head(config.A4_STATSAPI_SAMPLE)
    swing_like = p[(p["bat_speed"] >= config.BUNT_BAT_SPEED_MAX) & (p["bat_speed"] < config.BUNT_BAT_SPEED_SENSITIVITY[-1])
                   & ~known & (p["season"] == config.RE_TABLE_SEASON)].sort_values(["game_pk", "at_bat_number"]).head(3)
    for name, rows in (("other_events_lookup", pick), ("bat_speed_30_to_40_lookup", swing_like)):
        found = []
        for _, r in rows.iterrows():
            try:
                info = statsapi_trajectory(int(r["game_pk"]), int(r["at_bat_number"]))
            except Exception as exc:
                info = {"statsapi_trajectory": f"lookup failed: {type(exc).__name__}", "statsapi_description": ""}
            found.append({"events": r["events"], "bat_speed": r["bat_speed"], "swing_length": r["swing_length"],
                          "launch_speed": r["launch_speed"], "des": str(r["des"])[:110], "statsapi_trajectory": info["statsapi_trajectory"]})
        out[name] = found

    # How many game feeds would a targeted lookup need? Candidates: slow or unmeasured balls in play with no "bunt" in des.
    slow = p["launch_speed"].isna() | (p["launch_speed"] <= config.A4_CANDIDATE_LAUNCH_SPEED_MAX)
    ef_cand = p[is_ef & slow]
    all_cand = p[~known & slow & (is_ef | p["bat_speed"].isna() | (p["bat_speed"] < config.BUNT_BAT_SPEED_MAX))]
    out["targeted_lookup_size"] = {
        "launch_speed_max_mph": config.A4_CANDIDATE_LAUNCH_SPEED_MAX,
        "error_fc_candidates": {"plays": int(len(ef_cand)), "games": int(ef_cand["game_pk"].nunique()),
                                "by_season": ef_cand["season"].value_counts().sort_index().to_dict()},
        "all_candidates_without_a_swing_bat_speed": {"plays": int(len(all_cand)), "games": int(all_cand["game_pk"].nunique()),
                                                     "by_season": all_cand["season"].value_counts().sort_index().to_dict()},
        "every_game_would_be": int(p["game_pk"].nunique())}

    (config.PHASE1_RESULTS_DIR / "bunt_recovery_check.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
