"""Re-label 2023-2025 pitches to the 2026 zone definition (Thomas, 2026-11-02; doc.md D058, reopening F4).

Savant measured location at the front of the plate against a stance-based zone through 2025, and at
mid-plate against a height-based zone in 2026. So the same pitch can land in different zones. For a single
definition across seasons, each 2023-2025 pitch gets:
  location: projected to mid-plate from its release point and trajectory (brief Check 5's function)
  zone top and bottom: the batter's 2026 values, or, if he has none, his listed MLB height, calibrated
    on batters who have both, times config.ABS_TOP_SHARE and config.ABS_BOTTOM_SHARE
  label: Tango's boundaries, which reproduce Savant's labels on every located 2023-2026 pitch (doc.md D022)
2026 keeps Savant's own labels.

The script validates itself in two ways. Running the same steps on 2026, where Savant's labels are known,
gives the error rate of each route. And if re-labeling works, 2025's pitches should behave more like
2026's: swing, whiff and called-strike rates by zone should get closer.

Writes data/mlb_player_heights.parquet (raw; never overwritten), data/derived/pitch_zones.parquet and
results/phase1/zone_relabel_check.json.
Usage: python scripts/phase1_relabel_zones.py
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY, attack_zone_pct, zone_from_pct  # noqa: E402
from phase1_zone_mix_check import PHYSICS, project  # noqa: E402

KEY = PA_KEY + ["pitch_number"]
ZONES = list(config.ATTACK_ZONE_CODES)
CHECK = config.RE_TABLE_SEASON
RADIUS = config.BALL_DIAMETER_IN / 2
COLS = KEY + ["game_type", "batter", "balls", "strikes", "description", "plate_x", "plate_z", "sz_top", "sz_bot"] + PHYSICS


def season_pitches(season: int) -> pd.DataFrame:
    """Located pitches of one season, all kept game types, with Savant's label."""
    d = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season), columns=COLS)
    d[KEY + ["batter"]] = d[KEY + ["batter"]].astype("int64")
    lab = pd.read_parquet(config.DATA_DIR / config.RAW_ATTACK_ZONE_FILE.format(season=season), columns=KEY + ["savant_zone"])
    d = d.merge(lab, on=KEY)
    for c in ["plate_x", "plate_z", "sz_top", "sz_bot"]:
        d[c] = d[c].astype(float)
    return d.reset_index(drop=True)


def parse_height(text) -> float:
    """MLB's height text, like 6' 2\", in inches."""
    feet, inches = str(text).replace('"', "").split("'")
    return 12 * float(feet) + float(inches)


def heights(batters: list) -> pd.Series:
    """Listed height in inches by batter, pulled from MLB StatsAPI once and saved."""
    path = config.DATA_DIR / config.RAW_MLB_HEIGHTS_FILE
    if path.exists():
        t = pd.read_parquet(path)
    else:
        rows = []
        for i in range(0, len(batters), config.MLB_PEOPLE_BATCH):
            ids = ",".join(str(b) for b in batters[i:i + config.MLB_PEOPLE_BATCH])
            for attempt in range(config.SAVANT_MAX_TRIES):
                try:
                    req = urllib.request.Request(config.MLB_PEOPLE_URL.format(ids=ids), headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=config.SAVANT_TIMEOUT_S[1]) as response:
                        rows += [{"batter": p["id"], "height_text": p.get("height")} for p in json.loads(response.read().decode("utf-8"))["people"]]
                    break
                except Exception:   # a bad reply or dropped connection: wait and retry, then let it raise
                    if attempt + 1 == config.SAVANT_MAX_TRIES:
                        raise
                    time.sleep(config.SAVANT_RETRY_WAIT_S)
        t = pd.DataFrame(rows)
        t["height_in"] = t["height_text"].map(parse_height)
        t.to_parquet(path, index=False)
    return t.set_index("batter")["height_in"]


def label(d: pd.DataFrame, top: np.ndarray, bot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mid-plate location against the given zone. The few pitches without physics keep their reported location."""
    has = d[PHYSICS].notna().all(axis=1).to_numpy()
    x, z = d["plate_x"].to_numpy(copy=True), d["plate_z"].to_numpy(copy=True)
    mx, mz = project(d.loc[has], config.MID_PLATE_Y_FT)
    x[has], z[has] = mx, mz
    pct = attack_zone_pct(x, z, top, bot, RADIUS)
    return zone_from_pct(pct), pct


def behavior(d: pd.DataFrame, zone: np.ndarray) -> dict:
    """Swing, whiff and called-strike rates by zone."""
    mapped = d["description"].map(config.PITCH_RESULT_MAP)
    res, act = mapped.str[0].to_numpy(), mapped.str[1].to_numpy()
    bunt = act == "bunt"
    swing, take = act == "swing", act == "take"
    out = {}
    for zn in ZONES:
        m = (zone == zn) & ~bunt
        out[zn] = {"swing": float(swing[m].mean()), "whiff_of_swings": float((res[m & swing] == "whiff").mean()),
                   "called_strike_of_takes": float((res[m & take] == "called_strike").mean())}
    return out


def main() -> None:
    data = {s: season_pitches(s) for s in config.SEASONS}
    out = {}
    # 2026 zones: a batter can have more than one value if he was re-measured, so take his middle one.
    z26 = data[CHECK].dropna(subset=["sz_top", "sz_bot"]).groupby("batter")[["sz_top", "sz_bot"]].median()
    h = heights(sorted({int(b) for d in data.values() for b in d["batter"].unique()}))
    implied = z26["sz_top"] / config.ABS_TOP_SHARE * 12
    both = pd.DataFrame({"implied": implied, "listed": h}).dropna()
    gap = both["implied"] - both["listed"]
    offset = float(gap.mean())
    out["height_calibration"] = {"batters_with_both": int(len(both)), "mean_implied_minus_listed_in": round(offset, 3), "sd_in": round(float(gap.std()), 3),
                                 "pct_within_1_in": round(100 * float(((gap - offset).abs() <= 1).mean()), 1),
                                 "batters_with_no_height": int(len(set(int(b) for d in data.values() for b in d["batter"].unique()) - set(h.index)))}
    h_top = (h + offset) / 12 * config.ABS_TOP_SHARE
    h_bot = (h + offset) / 12 * config.ABS_BOTTOM_SHARE

    # Validate on 2026, where Savant's own labels are known.
    d = data[CHECK]
    d26 = d[d["batter"].isin(z26.index) & d["batter"].isin(h.index)].reset_index(drop=True)
    own, _ = label(d26, d26["batter"].map(z26["sz_top"]).to_numpy(), d26["batter"].map(z26["sz_bot"]).to_numpy())
    listed, _ = label(d26, d26["batter"].map(h_top).to_numpy(), d26["batter"].map(h_bot).to_numpy())
    truth = d26["savant_zone"].to_numpy()
    changed = d26["sz_top"].groupby(d26["batter"]).transform("nunique") > 1
    out["validation_on_2026"] = {"pitches": int(len(d26)),
                                 "agree_batters_own_2026_zone_pct": round(100 * float((own == truth).mean()), 3),
                                 "agree_when_batter_had_one_zone_all_year_pct": round(100 * float((own == truth)[~changed.to_numpy()].mean()), 3),
                                 "agree_listed_height_route_pct": round(100 * float((listed == truth).mean()), 3)}

    # Re-label; 2026 keeps Savant's labels.
    frames, seasons = [], {}
    for s, d in data.items():
        have = d["batter"].isin(z26.index).to_numpy()
        have_h = d["batter"].isin(h.index).to_numpy()
        top = np.where(have, d["batter"].map(z26["sz_top"]).to_numpy(dtype=float), d["batter"].map(h_top).to_numpy(dtype=float))
        bot = np.where(have, d["batter"].map(z26["sz_bot"]).to_numpy(dtype=float), d["batter"].map(h_bot).to_numpy(dtype=float))
        no_zone = ~have & ~have_h
        top[no_zone], bot[no_zone] = d["sz_top"].to_numpy()[no_zone], d["sz_bot"].to_numpy()[no_zone]
        computed, pct = label(d, top, bot)
        savant = d["savant_zone"].to_numpy()
        use = savant if s == CHECK else computed
        route = np.select([np.full(len(d), s == CHECK), have, have_h], ["savant_2026", "batter_2026_zone", "listed_height"], default="own_season_zone")
        reg = d["game_type"].isin(config.REGULAR_SEASON_TYPES).to_numpy()
        share = lambda z: {zn: round(100 * float((z[reg] == zn).mean()), 2) for zn in ZONES}  # noqa: E731
        seasons[s] = {"pitches": int(len(d)), "route_pct": {k: round(100 * float(v), 2) for k, v in pd.Series(route).value_counts(normalize=True).items()},
                      "pct_label_changed": round(100 * float((use != savant).mean()), 2),
                      "shares_as_savant_labeled_pct": share(savant), "shares_used_pct": share(use),
                      "behavior_as_savant_labeled": behavior(d[reg], savant[reg]), "behavior_used": behavior(d[reg], use[reg])}
        frames.append(pd.DataFrame({**{k: d[k].to_numpy() for k in KEY}, "season": s, "game_type": d["game_type"].astype(str).to_numpy(), "savant_zone": savant,
                                    "zone": pd.Series(use).map(config.ZONE_NAME).to_numpy(), "zone_pct": np.round(pct, 2), "zone_route": route}))
    out["by_season"] = seasons

    # Old-to-new rings, and how much re-labeling closes the behavior gap to 2026.
    old_new = {}
    for s in config.RE_BUILD_SEASONS:
        f = frames[config.SEASONS.index(s)]
        c = pd.crosstab(f["savant_zone"], f["zone"]).reindex(index=ZONES, columns=[config.ZONE_NAME[z] for z in ZONES], fill_value=0)
        old_new[s] = {k: {j: int(v) for j, v in r.items()} for k, r in c.to_dict("index").items()}
    out["old_to_new_zone_pitches"] = old_new
    ref = seasons[CHECK]["behavior_used"]
    closeness = {}
    for s in config.RE_BUILD_SEASONS:
        for name, key in (("as_savant_labeled", "behavior_as_savant_labeled"), ("re_labeled", "behavior_used")):
            rows = {m: round(100 * float(np.mean([abs(seasons[s][key][z][m] - ref[z][m]) for z in ZONES])), 2)
                    for m in ("swing", "whiff_of_swings", "called_strike_of_takes")}
            closeness.setdefault(s, {})[name] = rows
    out["mean_abs_gap_to_2026_behavior_pts"] = closeness

    table = pd.concat(frames, ignore_index=True)
    config.PITCH_ZONES_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.PITCH_ZONES_FILE, index=False)
    (config.PHASE1_RESULTS_DIR / "zone_relabel_check.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "old_to_new_zone_pitches"}, indent=1, default=str))


if __name__ == "__main__":
    main()
