"""PLAN 1.2: save Savant's xwOBA and sprint-speed leaderboards, 2022-2026, so every later step reads one fixed copy.

2022 is 2023's prior season, for xwOBA and sprint speed only (docs/doc.md D061). Both boards are pulled at a
minimum of 1 (PLAN A1), with pybaseball's cache off so this is what Savant shows today. Earlier checks called
pybaseball directly, so this also compares the fresh pull with results/phase1/leakage_check.json's row counts.

Writes data/savant_xwoba_{season}.parquet and data/savant_sprint_speed_{season}.parquet (never overwritten),
and results/phase1/leaderboard_pull.json.
Usage: python scripts/phase1_pull_leaderboards.py
"""
import json
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402

os.environ["PYBASEBALL_CACHE"] = str(config.PYBASEBALL_CACHE_DIR)
from pybaseball import cache, statcast_batter_expected_stats, statcast_sprint_speed  # noqa: E402

BOARDS = {"xwoba": (config.RAW_XWOBA_BOARD_FILE, statcast_batter_expected_stats),
          "sprint_speed": (config.RAW_SPEED_BOARD_FILE, statcast_sprint_speed)}


def main() -> None:
    cache.disable()
    earlier = json.loads((config.PHASE1_RESULTS_DIR / "leakage_check.json").read_text())["prior_season_coverage"]["leaderboard_rows_2022"]
    out = {"pull_date": date.today().isoformat(), "min_value": config.LEADERBOARD_LOW_MIN, "boards": {}}
    for name, (pattern, fetch) in BOARDS.items():
        rows = {}
        for season in config.BOARD_SEASONS:
            path = config.DATA_DIR / pattern.format(season=season)
            if path.exists():
                board = pd.read_parquet(path)
            else:
                board = fetch(season, config.LEADERBOARD_LOW_MIN)
                board.to_parquet(path, index=False)
            rows[season] = {"rows": int(len(board)), "unique_players": int(board["player_id"].nunique())}
        out["boards"][name] = {"rows_by_season": rows, "columns": list(board.columns),
                               "rows_2022_in_earlier_check": earlier[name]}
    (config.PHASE1_RESULTS_DIR / "leaderboard_pull.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
