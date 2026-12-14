"""D293: most bunt-attempt PAs by one batter in one real postseason series, 2023-2026, to compare with the Phase 7 series plans.

A series is (season, game_type, the two teams). A bunt is a PA with at least one bunt attempt (the MDP's action 1).
Writes results/final/series_real_bunts.json.
Usage: python scripts/phase8_series_real_bunts.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402

SEASONS = range(2023, 2027)
SERIES_PAS = 28          # the Phase 7 series length, for the per-series rate
OUT = config.ROOT / "results" / "final" / "series_real_bunts.json"


def main() -> None:
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group", "game_pk", "at_bat_number", "batter", "bunt_attempt"])
    pa = pa[pa["group"] == "postseason"].copy()
    pa[["game_pk", "batter"]] = pa[["game_pk", "batter"]].astype("int64")
    games = pd.concat(pd.read_parquet(config.DATA_DIR / f"statcast_{y}.parquet", columns=["game_pk", "game_type", "home_team", "away_team"])
                      .drop_duplicates("game_pk") for y in SEASONS)
    games["game_pk"] = games["game_pk"].astype("int64")
    games["pair"] = games[["home_team", "away_team"]].apply(lambda r: "-".join(sorted(r)), axis=1)
    d = pa.merge(games, on="game_pk", how="left", validate="many_to_one")
    s = d.groupby(["season", "game_type", "pair", "batter"]).agg(pas=("bunt_attempt", "size"), bunts=("bunt_attempt", "sum"),
                                                                 games=("game_pk", "nunique")).reset_index()
    names = pd.read_csv(config.BATTER_RECORDS_FILE)
    top = s.sort_values(["bunts", "pas"], ascending=[False, True]).head(10)
    if {"batter", "name"} <= set(names.columns):
        top = top.merge(names[["batter", "name"]].drop_duplicates("batter"), on="batter", how="left")
    out = {"postseason_pas": int(len(d)), "bunt_attempt_pas": int(d["bunt_attempt"].sum()),
           "bunt_rate_pct": round(100 * float(d["bunt_attempt"].mean()), 2),
           "bunts_per_series_pas": round(SERIES_PAS * float(d["bunt_attempt"].mean()), 2),
           "batter_series": int(len(s)), "with_1plus": int((s.bunts >= 1).sum()), "with_2plus": int((s.bunts >= 2).sum()),
           "with_3plus": int((s.bunts >= 3).sum()), "max_bunts_in_a_series": int(s.bunts.max()),
           "pas_per_batter_series": {"median": float(s.pas.median()), "max": int(s.pas.max())},
           "top10": top.astype(object).where(top.notna(), None).to_dict("records")}
    OUT.write_text(json.dumps(out, indent=1, default=int))
    print({k: v for k, v in out.items() if k != "top10"})


if __name__ == "__main__":
    main()
