"""Pull fielder starting positions by batter from Baseball Savant's batter-positioning page (D235).

Source: https://baseballsavant.mlb.com/visuals/batter-positioning, whose chart reads /visuals/position_data. With the runner,
shade and bat-side filters left blank, one request returns a batter's whole season: one start point (x, y in feet, home
plate at 0, 0) per PA for each fielder (pos_id 3 = first base, 5 = third base), with the runner group (0 = bases empty,
1 = first base only, 27 = other), the infield-shade flag and the bat side. There is no game or date, so a point cannot be
tied to its PA.
Every batter-season with a regular-season PA in 2023-2026. Each response is saved as it arrives (resume: just rerun).
Writes raw data/savant_fielder_positions_{year}.parquet (all fielders, values as Savant gives them) and
results/phase3/positions_pull.json (coverage: third-base points vs. real PAs).
Usage: python scripts/phase3_pull_positions.py [--limit N]   (--limit: first N batter-seasons, a test; no parquet written)
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402

URL = ("https://baseballsavant.mlb.com/visuals/position_data?type=player_at_bat&player_id={batter}&teamId=&opponent="
       "&firstBase=&shift=&season={season}&attempts=10&batSide=")
SEASONS = (*config.SIM_FIT_SEASONS, config.MDP_SEASON)
PAUSE = 0.5                                  # seconds between requests
TRIES = 4
PARTIAL = config.DERIVED_DIR / "positions_partial"
COLS = ["year", "name", "venue_id", "pos_id", "start_pos_x", "start_pos_y", "group_runners_on_cd", "bat_side", "is_shift_infield"]


def fetch(batter: int, season: int) -> pd.DataFrame:
    for k in range(TRIES):
        try:
            req = urllib.request.Request(URL.format(batter=batter, season=season), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                rows = json.loads(r.read())["positionData"]
            return pd.DataFrame(rows, columns=COLS).astype("string").assign(batter=batter, season=season)
        except Exception as e:                # network trouble or a non-JSON error page: wait longer each time, then stop
            if k == TRIES - 1:
                raise
            log(f"{batter} {season}: {type(e).__name__}, retrying")
            time.sleep(10 * (k + 1))


def main(limit: int | None) -> None:
    keep_awake()
    PARTIAL.mkdir(parents=True, exist_ok=True)
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group", "batter"])
    n = pa[(pa["group"] == "regular") & pa["season"].isin(SEASONS)].groupby(["season", "batter"]).size().rename("pas").reset_index()
    todo = n.head(limit) if limit else n
    t0, done = time.perf_counter(), 0
    for i, r in enumerate(todo.itertuples(index=False), 1):
        f = PARTIAL / f"{r.season}_{r.batter}.parquet"
        if f.exists():
            continue
        tmp = f.with_suffix(".tmp")
        fetch(int(r.batter), int(r.season)).to_parquet(tmp, index=False)
        tmp.replace(f)                        # an interrupted write never leaves a half file that looks finished
        done += 1
        if done % 50 == 0:
            log(f"{i}/{len(todo)} batter-seasons ({(time.perf_counter() - t0) / done:.1f} s each)")
        time.sleep(PAUSE)
    d = pd.concat([pd.read_parquet(PARTIAL / f"{r.season}_{r.batter}.parquet") for r in todo.itertuples(index=False)], ignore_index=True)
    third = d[d["pos_id"] == "5"].groupby(["season", "batter"]).size().rename("points").reset_index()
    c = todo.merge(third, on=["season", "batter"], how="left").fillna({"points": 0})
    out = {"decision": "D235", "source": URL, "batter_seasons": len(c), "batter_seasons_without_points": int((c["points"] == 0).sum()),
           "wrong_year_rows": int((d["year"].astype(int) != d["season"]).sum()),
           "by_season": c.groupby("season").agg(batters=("batter", "size"), pas=("pas", "sum"), points=("points", "sum")).reset_index()
                         .assign(coverage=lambda t: t["points"] / t["pas"]).to_dict("records"),
           "batter_seasons_more_points_than_pas": int((c["points"] > c["pas"]).sum())}
    print(json.dumps(jsonable(out), indent=1))
    if limit:
        return
    for s, g in d.groupby("season"):
        p = config.DATA_DIR / f"savant_fielder_positions_{s}.parquet"
        if p.exists():
            log(f"{p.name} exists; raw pulls are never overwritten")
            continue
        g.to_parquet(p, index=False)
    (config.PHASE3_RESULTS_DIR / "positions_pull.json").write_text(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None)
