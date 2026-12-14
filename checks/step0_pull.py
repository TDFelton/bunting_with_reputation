"""Brief Step 0: pull one Statcast season at a time and save it as data/statcast_{season}.parquet.

Per docs/data_checks_brief.md: pull statcast(f"{y}-03-01", f"{y}-11-30"), keep regular-season
and postseason game types, and save before starting the next season. An existing season file
is never overwritten (raw pulls are read-only); delete it by hand to re-pull.

Writes results/phase0/step0_pull_{season}.json: rows by game_type before filtering, rows kept,
date range, columns and runtime.

Usage: python checks/step0_pull.py [season ...]   (default: all seasons in config.SEASONS)
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402

# pybaseball reads PYBASEBALL_CACHE when it is imported, so set it first.
os.environ["PYBASEBALL_CACHE"] = str(config.PYBASEBALL_CACHE_DIR)
from pybaseball import cache, statcast  # noqa: E402

KEEP_GAME_TYPES = config.REGULAR_SEASON_TYPES + config.POSTSEASON_TYPES


def pull_season(season: int) -> None:
    out_path = config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season)
    if out_path.exists():
        print(f"{season}: {out_path.name} exists; skipping (raw pulls are never overwritten)")
        return

    start, end = f"{season}-{config.PULL_START_MMDD}", f"{season}-{config.PULL_END_MMDD}"
    print(f"{season}: pulling {start} to {end}", flush=True)
    t0 = time.time()
    df = statcast(start, end, verbose=True, parallel=True)
    seconds = time.time() - t0

    # Allowlist of game types: R plus postseason. Anything else (S, E, or an unexpected
    # code) is dropped and shown in the log, so nothing disappears unnoticed.
    by_type = df["game_type"].value_counts(dropna=False).to_dict()
    kept = df[df["game_type"].isin(KEEP_GAME_TYPES)]
    unexpected = sorted(set(map(str, by_type)) - set(KEEP_GAME_TYPES) - set(config.DROPPED_GAME_TYPES))

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(out_path, index=False)

    log = {
        "season": season,
        "requested_window": [start, end],
        "rows_returned": int(len(df)),
        "rows_by_game_type_before_filter": {str(k): int(v) for k, v in by_type.items()},
        "unexpected_game_types": unexpected,
        "rows_kept": int(len(kept)),
        "game_date_min": str(kept["game_date"].min()),
        "game_date_max": str(kept["game_date"].max()),
        "n_columns": int(kept.shape[1]),
        "columns": list(map(str, kept.columns)),
        "pull_seconds": round(seconds, 1),
        "pybaseball_cache_dir": str(config.PYBASEBALL_CACHE_DIR),
    }
    config.PHASE0_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.PHASE0_RESULTS_DIR / f"step0_pull_{season}.json"
    log_path.write_text(json.dumps(log, indent=2))
    print(f"{season}: kept {len(kept):,} of {len(df):,} rows in {seconds:,.0f}s -> {out_path.name}", flush=True)


def main() -> None:
    seasons = [int(s) for s in sys.argv[1:]] or list(config.SEASONS)
    cache.enable()
    for season in seasons:
        pull_season(season)


if __name__ == "__main__":
    main()
