"""A4 (a), decided 2026-11-02: MLB's own bunt tag for plays whose text can't say they were bunts.

Errors and fielder's choices never name the batted-ball type in `des`, so a bunt ending in one is
invisible (doc.md D007, D042). MLB StatsAPI's play-by-play tags each batted ball with a `trajectory`,
including `bunt_grounder`. This pulls that tag, one request per game, only for games holding a candidate:
an error or fielder's choice that was slow (config.A4_CANDIDATE_LAUNCH_SPEED_MAX), unmeasured, or hit with
a bunt's bat speed. It keeps every ball in play in those games, because the rest serve as a check on the tag.

Nothing here changes the PA table; applying the tags is a separate substep.

Writes data/mlb_batted_ball_tags.parquet (never overwritten), results/phase1/bunt_tags_check.json and
results/phase1/bunt_tags_found.csv.
Usage: python scripts/phase1_pull_bunt_tags.py
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from phase1_bunt_recovery_check import ERROR_FC_EVENTS, in_play_plays  # noqa: E402


def fetch_game(game_pk: int) -> list:
    """Every ball in play in one game, with MLB's tag. at_bat_number = atBatIndex + 1 (checked below by the text)."""
    failures = []
    for attempt in range(config.SAVANT_MAX_TRIES):
        try:
            req = urllib.request.Request(config.MLB_PLAY_BY_PLAY_URL.format(game_pk=game_pk), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=config.SAVANT_TIMEOUT_S[1]) as response:
                plays = json.loads(response.read().decode("utf-8"))["allPlays"]
            rows = []
            for play in plays:
                hits = [e["hitData"] for e in play["playEvents"] if "hitData" in e]
                if hits:
                    rows.append({"game_pk": game_pk, "at_bat_number": play["about"]["atBatIndex"] + 1,
                                 "trajectory": hits[-1].get("trajectory"), "hardness": hits[-1].get("hardness"),
                                 "mlb_event": play["result"].get("eventType"), "mlb_description": play["result"].get("description")})
            return rows
        except Exception as exc:  # a bad reply or dropped connection: wait, retry
            failures.append(f"{type(exc).__name__}: {str(exc)[:120]}")
            time.sleep(config.SAVANT_RETRY_WAIT_S * 2 ** attempt)
    raise RuntimeError(f"{game_pk} failed {len(failures)} times: {failures[-1]}")


def group_profile(g: pd.DataFrame, attempts: pd.Series) -> dict:
    """What a group of plays looks like, on measures that don't come from MLB's tag."""
    tracked = g["bat_speed"].notna()
    other = attempts.reindex(pd.MultiIndex.from_frame(g[["batter", "season"]])).fillna(0).to_numpy() - g["bunt_attempt"].to_numpy()
    return {"plays": int(len(g)), "pct_with_bat_tracking": round(100 * float(tracked.mean()), 1),
            "median_bat_speed_mph": round(float(g["bat_speed"].median()), 1),
            "median_swing_length_ft": round(float(g["swing_length"].median()), 1),
            "pct_tracked_under_30_mph": round(100 * float((g.loc[tracked, "bat_speed"] < config.BUNT_BAT_SPEED_MAX).mean()), 1),
            "median_launch_speed_mph": round(float(g["launch_speed"].median()), 1),
            "median_distance_ft": round(float(g["hit_distance_sc"].median()), 1),
            "pct_runner_out_at_home": round(100 * float(g["des"].str.contains("out at home", regex=False).mean()), 1),
            "pct_batter_has_another_bunt_attempt_that_season": round(100 * float((other > 0).mean()), 1),
            "median_other_attempts_that_season": float(np.median(other))}


def checks(p: pd.DataFrame, tags: pd.DataFrame, candidates: pd.DataFrame, failed: list, pa: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    games = set(tags["game_pk"])
    m = p[p["game_pk"].isin(games)].merge(tags, on=PA_KEY, how="left", validate="one_to_one")
    m["tag_says_bunt"] = m["trajectory"].fillna("").str.startswith(config.MLB_BUNT_TRAJECTORY_PREFIX)
    m["text_says_bunt"] = m["bunt_class"] == "bunt_in_play"
    is_ef = m["events"].isin(ERROR_FC_EVENTS)
    key = pd.MultiIndex.from_frame(m[PA_KEY])
    m["candidate"] = key.isin(pd.MultiIndex.from_frame(candidates[PA_KEY]))
    found = m[m["candidate"] & m["tag_says_bunt"]]
    tracked = m[m["candidate"] & m["bat_speed"].notna()]
    low = tracked["bat_speed"] < config.BUNT_BAT_SPEED_MAX
    text_match = m["des"].str[:40] == m["mlb_description"].str[:40]
    others = m[~m["text_says_bunt"] & ~is_ef]
    out = {
        "games_requested": len(games) + len(failed), "games_fetched": len(games), "games_failed": failed,
        "candidate_plays": int(len(candidates)),
        "balls_in_play_in_those_games": int(len(m)),
        "statcast_plays_with_no_mlb_row": int(m["trajectory"].isna().sum()),
        "pct_text_matches_mlb": round(100 * float(text_match.mean()), 2),
        "trajectory_values": m["trajectory"].value_counts(dropna=False).rename(str).to_dict(),
        "the_tag_on_known_bunts": {
            "known_fair_bunts_in_those_games": int(m["text_says_bunt"].sum()),
            "tagged_as_bunts": int((m["text_says_bunt"] & m["tag_says_bunt"]).sum()),
            "their_other_tags": m.loc[m["text_says_bunt"] & ~m["tag_says_bunt"], "trajectory"].value_counts(dropna=False).rename(str).to_dict()},
        "recovered_error_fc_bunts": {
            "plays": int(len(found)), "by_season": found["season"].value_counts().sort_index().to_dict(),
            "by_event": found["events"].value_counts().to_dict(),
            "by_state_top_6": found["base_out"].value_counts().head(6).to_dict(),
            "already_counted_as_attempts": int(found["bunt_attempt"].sum()),
            "not_counted_as_attempts": int((found["bunt_attempt"] == 0).sum()),
            "mean_run_value": round(float(found["pa_run_value"].mean()), 3),
            "mean_run_value_known_fair_bunts_all_seasons": round(float(p.loc[p["bunt_class"] == "bunt_in_play", "pa_run_value"].mean()), 3),
            "alignment": found["alignment"].value_counts(dropna=False).rename(str).to_dict()},
        "tag_vs_bat_speed_on_candidates_with_tracking": {
            "plays": int(len(tracked)),
            "low_speed_and_bunt_tag": int((low & tracked["tag_says_bunt"]).sum()),
            "low_speed_no_bunt_tag": int((low & ~tracked["tag_says_bunt"]).sum()),
            "swing_speed_and_bunt_tag": int((~low & tracked["tag_says_bunt"]).sum()),
            "swing_speed_no_bunt_tag": int((~low & ~tracked["tag_says_bunt"]).sum())},
        "candidates_missing_bat_tracking": {
            "plays": int((m["candidate"] & m["bat_speed"].isna()).sum()),
            "bunt_tag": int((m["candidate"] & m["bat_speed"].isna() & m["tag_says_bunt"]).sum())},
        "missed_by_the_candidate_filter": {
            "other_error_fc_plays_in_those_games": int((is_ef & ~m["candidate"]).sum()),
            "tagged_as_bunts": int((is_ef & ~m["candidate"] & m["tag_says_bunt"]).sum())},
        "other_events_with_a_bunt_tag_and_no_bunt_in_text": {
            "plays_checked": int(len(others)), "bunt_tag": int(others["tag_says_bunt"].sum()),
            "by_event": others.loc[others["tag_says_bunt"], "events"].value_counts().to_dict(),
            "examples": others.loc[others["tag_says_bunt"], ["events", "bat_speed", "des"]].head(5).assign(
                des=lambda d: d["des"].str[:90]).to_dict("records")}}
    # Evidence that doesn't depend on MLB's tag. `des` and the tag may share a source, so their
    # agreement isn't independent. Bat tracking is measured by Hawk-Eye.
    attempts = pa[pa["group"] == "regular"].groupby(["batter", "season"])["bunt_attempt"].sum()
    bad_low = tracked[low & ~tracked["tag_says_bunt"]]
    bad_high = tracked[~low & tracked["tag_says_bunt"]]
    show = ["season", "events", "bat_speed", "swing_length", "launch_speed", "trajectory", "des"]
    out["independent_evidence"] = {
        "tagged_candidates": group_profile(m[m["candidate"] & m["tag_says_bunt"]], attempts),
        "untagged_candidates": group_profile(m[m["candidate"] & ~m["tag_says_bunt"]], attempts),
        "known_fair_bunts_all_seasons": group_profile(p[p["bunt_class"] == "bunt_in_play"], attempts),
        "disagreements_low_bat_speed_no_tag": bad_low[show].assign(des=lambda d: d["des"].str[:100]).to_dict("records"),
        "disagreements_swing_speed_with_tag": bad_high[show].assign(des=lambda d: d["des"].str[:100]).to_dict("records")}
    keep = ["season", "game_pk", "at_bat_number", "batter", "base_out", "alignment", "events", "trajectory", "hardness",
            "bat_speed", "swing_length", "launch_speed", "bunt_class", "pa_run_value", "des"]
    return out, found.sort_values(["season", "game_pk", "at_bat_number"])[keep]


def main() -> None:
    path = config.DATA_DIR / config.RAW_MLB_TAGS_FILE
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group", "game_pk", "at_bat_number", "batter", "base_out", "bunt_class_text",
                                                        "events", "des", "pa_run_value", "alignment"])
    # These checks compare the tag with the text, so they use the label from the text alone.
    pa = pa.rename(columns={"bunt_class_text": "bunt_class"}).assign(bunt_attempt=lambda d: d["bunt_class"].notna().astype("int8"))
    p = in_play_plays(pa[pa["group"] == "regular"])
    is_ef = p["events"].isin(ERROR_FC_EVENTS)
    candidates = p[is_ef & (p["launch_speed"].isna() | (p["launch_speed"] <= config.A4_CANDIDATE_LAUNCH_SPEED_MAX)
                            | (p["bat_speed"] < config.BUNT_BAT_SPEED_MAX))]
    games = sorted(int(g) for g in candidates["game_pk"].unique())
    print(f"{len(candidates)} candidate plays in {len(games)} games", flush=True)

    failed = []
    if path.exists():
        print(f"{path.name} exists; using it (raw pulls are never overwritten)", flush=True)
        tags = pd.read_parquet(path)
    else:
        rows, t0 = [], time.time()
        with ThreadPoolExecutor(max_workers=config.MLB_WORKERS) as pool:
            futures = {pool.submit(fetch_game, g): g for g in games}
            for done, fut in enumerate(as_completed(futures), 1):
                try:
                    rows += fut.result()
                except Exception as exc:  # report it and keep going; the check lists what's missing
                    failed.append(futures[fut])
                    print(f"failed: {exc}", flush=True)
                if done % 50 == 0:
                    print(f"{done}/{len(games)} games, {time.time() - t0:.0f}s", flush=True)
        tags = pd.DataFrame(rows)
        tags[PA_KEY] = tags[PA_KEY].astype("int64")
        tags.to_parquet(path, index=False)

    p[PA_KEY] = p[PA_KEY].astype("int64")
    out, found = checks(p, tags, candidates, failed, pa)
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.PHASE1_RESULTS_DIR / "bunt_tags_check.json").write_text(json.dumps(out, indent=1, default=str))
    found.to_csv(config.PHASE1_RESULTS_DIR / "bunt_tags_found.csv", index=False)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
