"""Phase 2, substep 2.2a (D175): Test 2's rows, grounders and fair bunts, 2023-2026.

Grounders: swing-away balls in play (bip_table, 1.6a) joined to the raw pull for bb_type, xBA
(estimated_ba_using_speedangle), hit coordinates and batter hand; kept if a ground ball with a first-pitch alignment,
an as-of speed, xBA and both coordinates. Adds the clipped spray angle, B3's lane and the pickup distance
(buntrl.batted_ball).
Fair bunts: bunt_table rows with final_result == fair_bunt, in the simulator, with a speed (D131's class-model rows),
plus batter hand from the PA table and outs at the fair-bunt pitch.
Outcome for both: safe = events in TEST2_SAFE_EVENTS (reach with no out, D175).
Writes data/derived/test2_grounders.parquet, test2_bunts.parquet and results/phase2/test2_rows.json (counts by season
and alignment, raw safe shares; a check that 2023-25 fair bunts number 3,526 as in D131).
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.batted_ball import clipped_angle, lane, pickup_radius  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402

PITCH_KEY = PA_KEY + ["pitch_number"]
RAW_COLS = PITCH_KEY + ["game_type", "bb_type", "estimated_ba_using_speedangle", "hc_x", "hc_y", "stand"]
D131_FAIR_BUNTS_2023_2025 = 3526     # D131's class-model rows; reproduced here as a check


def summary(d: pd.DataFrame) -> dict:
    g = d.groupby(["season", "alignment"])["safe"].agg(["size", "mean"])
    return {f"{s}|{a}": dict(rows=int(r["size"]), safe_share=float(r["mean"])) for (s, a), r in g.iterrows()}


def main() -> None:
    bip = pd.read_parquet(config.BIP_TABLE_FILE)
    raw = pd.concat([pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=s), columns=RAW_COLS)
                     .query("game_type in @config.REGULAR_SEASON_TYPES") for s in config.SEASONS], ignore_index=True)
    raw[PITCH_KEY] = raw[PITCH_KEY].astype("int64")
    raw = raw.drop(columns="game_type").drop_duplicates(PITCH_KEY)
    g = bip.merge(raw, on=PITCH_KEY, how="left", validate="one_to_one")
    # Every bip row matches a raw pitch; the few with no bb_type are catcher's interference (no batted ball).
    no_type = g["bb_type"].isna()
    counts = {"bip_rows": len(g), "no_bb_type": int(no_type.sum()),
              "no_bb_type_events": g.loc[no_type, "events"].value_counts().to_dict()}
    g = g[g["bb_type"] == "ground_ball"]
    counts["ground_balls"] = len(g)
    keep = (g["alignment"].notna() & g["speed"].notna() & g["estimated_ba_using_speedangle"].notna()
            & g["hc_x"].notna() & g["hc_y"].notna())
    counts["ground_balls_dropped"] = {"no_alignment": int(g["alignment"].isna().sum()), "no_speed": int(g["speed"].isna().sum()),
                                      "no_xba": int(g["estimated_ba_using_speedangle"].isna().sum()),
                                      "no_coords": int((g["hc_x"].isna() | g["hc_y"].isna()).sum()), "kept": int(keep.sum())}
    g = g[keep].copy()
    g["xba"] = g["estimated_ba_using_speedangle"].astype(float)
    g["angle"] = clipped_angle(g["hc_x"], g["hc_y"])
    g["lane"] = lane(g["angle"])
    g["radius"] = pickup_radius(g["hc_x"], g["hc_y"])
    g["safe"] = g["events"].isin(config.TEST2_SAFE_EVENTS).astype(int)
    g["strategic"] = (g["alignment"] == "Strategic").astype(int)
    grounders = g[PITCH_KEY + ["season", "batter", "stand", "alignment", "strategic", "speed", "xba", "angle", "lane",
                               "radius", "events", "safe"]].reset_index(drop=True)

    b = pd.read_parquet(config.BUNT_TABLE_FILE)
    b = b[(b["final_result"] == "fair_bunt") & b["in_simulator"] & b["speed"].notna()].copy()
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=PA_KEY + ["stand"])
    b = b.merge(pa, on=PA_KEY, how="left", validate="one_to_one")
    assert b["stand"].notna().all() and b["alignment"].notna().all()
    b["outs"] = b["base_out_final"].str[-1].astype(int)
    b["safe"] = b["events"].isin(config.TEST2_SAFE_EVENTS).astype(int)
    b["strategic"] = (b["alignment"] == "Strategic").astype(int)
    bunts = b[PA_KEY + ["season", "batter", "stand", "alignment", "strategic", "speed", "situation", "outs",
                        "base_out_final", "events", "safe"]].reset_index(drop=True)
    n_fit = int(bunts["season"].isin(config.SIM_FIT_SEASONS).sum())

    out = {"grounders": dict(counts, by_season_alignment=summary(grounders),
                             lane_shares=grounders["lane"].value_counts(normalize=True).to_dict()),
           "bunts": dict(rows=len(bunts), fit_rows_2023_2025=n_fit, matches_d131=n_fit == D131_FAIR_BUNTS_2023_2025,
                         by_season_alignment=summary(bunts),
                         by_situation_alignment_2023_2025=summary(bunts[bunts["season"].isin(config.SIM_FIT_SEASONS)]
                                                                  .assign(season=lambda x: x["situation"])))}
    config.PHASE2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    grounders.to_parquet(config.TEST2_GROUNDERS_FILE, index=False)
    bunts.to_parquet(config.TEST2_BUNTS_FILE, index=False)
    config.TEST2_ROWS_JSON.write_text(json.dumps(jsonable(out), indent=1))
    log("written")
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
