"""PLAN 1.3 check: MLB's regular-season schedule, and when each play of a resumed game was played.

A bunt history is ordered by Statcast's `game_date`. MLB's schedule says which date each game was played
and lists a game suspended and finished on a later date twice, with resumeGameDate / resumedFromDate.
For those games only, MLB StatsAPI's play-by-play gives each play's start time, which shows which PAs were
played on the later date. Nothing here changes any table; scripts/phase1_bunt_histories.py measures the effect.

Writes data/mlb_schedule.parquet and data/mlb_resumed_game_plays.parquet (never overwritten).
Usage: python scripts/phase1_pull_schedule.py
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402


def get_json(url: str) -> dict:
    """One StatsAPI reply, retried as in phase1_pull_bunt_tags.py."""
    failures = []
    for attempt in range(config.SAVANT_MAX_TRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=config.SAVANT_TIMEOUT_S[1]) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # a bad reply or dropped connection: wait, retry
            failures.append(f"{type(exc).__name__}: {str(exc)[:120]}")
            time.sleep(config.SAVANT_RETRY_WAIT_S * 2 ** attempt)
    raise RuntimeError(f"{url} failed {len(failures)} times: {failures[-1]}")


def schedule(season: int) -> pd.DataFrame:
    """Every listing of every regular-season game: a postponed or resumed game appears more than once."""
    reply = get_json(config.MLB_SCHEDULE_URL.format(season=season))
    rows = [{"season": season, "game_pk": g["gamePk"], "official_date": g["officialDate"],
             "start_time_utc": g["gameDate"], "status": g["status"]["detailedState"],
             "double_header": g.get("doubleHeader"), "game_number": g.get("gameNumber"),
             "resume_game_date": g.get("resumeGameDate"), "resumed_from_date": g.get("resumedFromDate"),
             "reschedule_game_date": g.get("rescheduleGameDate"), "rescheduled_from_date": g.get("rescheduledFromDate"),
             "away_id": g["teams"]["away"]["team"]["id"], "home_id": g["teams"]["home"]["team"]["id"]}
            for d in reply["dates"] for g in d["games"]]
    return pd.DataFrame(rows)


def play_times(game_pk: int) -> list:
    """Each play's start and end time (UTC). at_bat_number = atBatIndex + 1, as in phase1_pull_bunt_tags.py."""
    plays = get_json(config.MLB_PLAY_BY_PLAY_URL.format(game_pk=game_pk))["allPlays"]
    return [{"game_pk": game_pk, "at_bat_number": p["about"]["atBatIndex"] + 1, "inning": p["about"]["inning"],
             "half": p["about"]["halfInning"], "start_time_utc": p["about"].get("startTime"),
             "end_time_utc": p["about"].get("endTime"), "mlb_event": p["result"].get("eventType")} for p in plays]


def main() -> None:
    sched_path = config.DATA_DIR / config.RAW_MLB_SCHEDULE_FILE
    plays_path = config.DATA_DIR / config.RAW_MLB_RESUMED_PLAYS_FILE
    if sched_path.exists():
        print(f"{sched_path.name} exists; using it (raw pulls are never overwritten)", flush=True)
        sched = pd.read_parquet(sched_path)
    else:
        sched = pd.concat([schedule(s) for s in config.SEASONS], ignore_index=True)
        sched.to_parquet(sched_path, index=False)
    resumed = sorted(int(g) for g in sched.loc[sched["resume_game_date"].notna(), "game_pk"].unique())
    print(f"{len(sched)} schedule rows; {len(resumed)} games resumed on a later date: {resumed}", flush=True)
    if plays_path.exists():
        print(f"{plays_path.name} exists; using it", flush=True)
    else:
        plays = pd.DataFrame([row for g in resumed for row in play_times(g)])
        plays.to_parquet(plays_path, index=False)
        print(f"{len(plays)} plays saved", flush=True)


if __name__ == "__main__":
    main()
