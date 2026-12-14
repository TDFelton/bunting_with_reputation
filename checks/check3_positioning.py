"""Brief Check 3: what do Savant's positioning pages export?

Each page's JS module builds a request to /visuals/position_data and adds "&csv=true" for its
"Download CSV" button (read from the page JS builds on 2026-10-26; see reports/data_checks_report.md).
This script requests each page's JSON and CSV once, using the page's own default filters, plus
one 2026 game's Savant game feed (/gf). Raw responses go to data/check3_positioning/ with a
fetch log; later runs reuse them unless --refetch is given, to keep requests few.

Writes results/phase0/check3_positioning.json: per page, the URL, CSV columns verbatim, JSON
structure, and a profile of any per-fielder position rows; for the game feed, every key path
and any position-like keys.

Usage: python checks/check3_positioning.py [--refetch]
"""
import csv
import io
import json
import re
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402

BASE = "https://baseballsavant.mlb.com/visuals/position_data"
SEASON = config.SEASONS[-1]
RAW_DIR = config.DATA_DIR / "check3_positioning"
PAGES_DIR = RAW_DIR / "pages"          # each page's HTML and its page-specific JS module
FETCH_LOG = RAW_DIR / "fetch_log.json"
PAGE_URL = "https://baseballsavant.mlb.com/visuals/{name}"

# Query strings copied from each page's x() URL builder, filled with the page's default
# dropdown values (first or selected option; hidden inputs on the batter page), with two
# exceptions: shift=0 ("Shaded: No"; both options carry `selected` in the HTML, so a browser
# shows the last one, "Shaded: Yes"), and batSide=R on the team page (its default is "Both").
PAGES = {
    "fielder-positioning": dict(type="player", teamId="", firstBase="0", shift="0", batSide="R",
                                season=SEASON, position="", attempts="10"),
    "fielder-positioning-all": dict(type="player", teamId="", season=SEASON, position="", attempts="10"),
    "batter-positioning": dict(type="player_at_bat", player_id="660271", teamId="", opponent="",
                               firstBase="0", shift="0", season=SEASON, attempts="10", batSide="L"),
    "team-positioning": dict(type="fld_team_id", teamId="108", venue="home", firstBase="0", shift="0",
                             batSide="R", season=SEASON),
}

# Per-game feed check: one finished 2026 regular-season game from an arbitrary mid-season date.
SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
GAMEFEED_URL = "https://baseballsavant.mlb.com/gf"
GAMEFEED_DATE = "2026-06-15"
POSITION_KEY_PATTERN = re.compile(r"pos|field|depth|align|shift|shade|coord|start_", re.I)
POS_NAMES = {"3": "1B", "4": "2B", "5": "3B", "6": "SS", "7": "LF", "8": "CF", "9": "RF"}
GRID_STEP = 10   # tested: are all start_pos values multiples of this?


def fetch() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    log = {}
    for name, params in PAGES.items():
        html = requests.get(PAGE_URL.format(name=name), timeout=60).text
        (PAGES_DIR / f"{name}.html").write_text(html, encoding="utf-8")
        module = next(m for m in re.findall(r'<script type="module" src="([^"]+)"', html) if "site-core" not in m)
        (PAGES_DIR / f"{name}.js").write_text(requests.get(module, timeout=60).text, encoding="utf-8")
        r_json = requests.get(BASE, params=params, timeout=120)
        r_csv = requests.get(BASE, params={**params, "csv": "true"}, timeout=120)
        (RAW_DIR / f"{name}.json").write_text(r_json.text, encoding="utf-8")
        (RAW_DIR / f"{name}.csv").write_text(r_csv.text, encoding="utf-8")
        log[name] = {"json_url": r_json.url, "json_status": r_json.status_code, "csv_url": r_csv.url,
                     "csv_status": r_csv.status_code, "csv_content_type": r_csv.headers.get("content-type")}
        print(f"{name}: json {r_json.status_code}, csv {r_csv.status_code}")

    sched = requests.get(SCHEDULE_URL, params={"sportId": 1, "date": GAMEFEED_DATE}, timeout=60).json()
    games = [g for d in sched.get("dates", []) for g in d["games"]
             if g.get("gameType") == "R" and g["status"]["abstractGameState"] == "Final"]
    game_pk = games[0]["gamePk"]
    r = requests.get(GAMEFEED_URL, params={"game_pk": game_pk}, timeout=120)
    (RAW_DIR / "gamefeed.json").write_text(r.text, encoding="utf-8")
    log["gamefeed"] = {"date": GAMEFEED_DATE, "game_pk": game_pk, "url": r.url, "status": r.status_code}
    print(f"gamefeed {game_pk}: {r.status_code}")
    FETCH_LOG.write_text(json.dumps(log, indent=2))


def describe(value, depth=0):
    """Shape of a JSON value: dict keys, list length and the shape of its first element."""
    if isinstance(value, dict):
        return {k: describe(v, depth + 1) for k, v in value.items()} if depth < 2 else sorted(value)
    if isinstance(value, list):
        return {"list_len": len(value), "first": describe(value[0], depth + 1) if value else None}
    return type(value).__name__


def collect_keys(value, path="", out=None):
    """Every key path in a nested JSON value, with one example scalar per path ([] = list item)."""
    out = {} if out is None else out
    if isinstance(value, dict):
        for k, v in value.items():
            collect_keys(v, f"{path}.{k}" if path else k, out)
    elif isinstance(value, list):
        for v in value[:50]:
            collect_keys(v, f"{path}[]", out)
    else:
        out.setdefault(path, value)
    return out


def profile_position_rows(rows: list) -> dict:
    """Per-fielder start positions: rows per position, flag values, grid step, typical location."""
    df = pd.DataFrame(rows)
    x, y = pd.to_numeric(df["start_pos_x"]), pd.to_numeric(df["start_pos_y"])
    df["dist"] = (x ** 2 + y ** 2) ** 0.5
    by_pos = {}
    for pid, g in df.assign(x=x, y=y).groupby("pos_id"):
        by_pos[POS_NAMES.get(str(pid), str(pid))] = {
            "rows": int(len(g)), "median_x": float(g["x"].median()), "median_y": float(g["y"].median()),
            "median_distance_from_origin": round(float(g["dist"].median()), 1),
            "distinct_y_values": int(g["y"].nunique())}
    return {
        "rows": int(len(df)), "fields": sorted(df.columns.drop("dist")),
        "flag_values": {c: sorted(map(str, df[c].unique())) for c in
                        ("is_shift_infield", "group_runners_on_cd", "bat_side", "year")},
        f"pct_values_multiple_of_{GRID_STEP}": round(100 * float(((x % GRID_STEP == 0) & (y % GRID_STEP == 0))
                                                                 .mean()), 2),
        "by_position": by_pos,
    }


def page_controls(name: str) -> dict:
    """Active filter dropdowns (commented-out ones dropped), hidden inputs, and the data-URL
    templates in the page's JS module."""
    html = re.sub(r"<!--.*?-->", "", (PAGES_DIR / f"{name}.html").read_text(encoding="utf-8"), flags=re.S)
    js = (PAGES_DIR / f"{name}.js").read_text(encoding="utf-8")
    filters = {}
    for sel_id, body in re.findall(r'<select class="ddl" id="(\w+)"[^>]*>(.*?)</select>', html, flags=re.S):
        opts = re.findall(r'<option value="([^"]*)"[^>]*>\s*([^<]*?)\s*</option>', body)
        filters[sel_id] = {"n_options": len(opts), "options": [f"{v}={t}" for v, t in opts][:12]}
    # Each data URL is a JS template string; list its type and query-parameter names.
    templates = set()
    for m in re.finditer(r"/visuals/position_data\?type=(\w+)", js):
        segment = re.split(r"\)\.then|function ", js[m.start():m.start() + 800])[0]
        templates.add(f"type={m.group(1)}: " + ", ".join(dict.fromkeys(re.findall(r"[?&](\w+)=", segment))))
    return {"filters": filters,
            "hidden_inputs": dict(re.findall(r'<input id="(h\w+)" type="hidden" value="([^"]*)"', html)),
            "data_url_templates": sorted(templates),
            "csv_suffix_in_js": "&csv=true" in js}


def analyze() -> dict:
    log = json.loads(FETCH_LOG.read_text())
    summary = {}
    for name in PAGES:
        payload = json.loads((RAW_DIR / f"{name}.json").read_text(encoding="utf-8"))
        rows = list(csv.reader(io.StringIO((RAW_DIR / f"{name}.csv").read_text(encoding="utf-8"))))
        entry = {**log[name], "page": page_controls(name), "json_shape": describe(payload),
                 "csv_header": [h.lstrip("﻿").strip('"') for h in rows[0]] if rows else None,
                 "csv_data_rows": max(len(rows) - 1, 0), "csv_first_row": rows[1] if len(rows) > 1 else None}
        pdata = payload.get("positionData") or []
        if pdata and "start_pos_x" in pdata[0]:
            entry["position_rows_profile"] = profile_position_rows(pdata)
        elif pdata and "avg_norm_start_distance" in pdata[0]:
            p = pd.DataFrame(pdata)
            p["d"] = pd.to_numeric(p["avg_norm_start_distance"])
            entry["median_avg_norm_start_distance_by_pos"] = p.groupby("pos")["d"].median().to_dict()
        summary[name] = entry

    gf = log["gamefeed"]
    keys = collect_keys(json.loads((RAW_DIR / "gamefeed.json").read_text(encoding="utf-8")))
    hits = {k: v for k, v in keys.items() if POSITION_KEY_PATTERN.search(k.rsplit(".", 1)[-1])}
    summary["gamefeed"] = {**gf, "n_key_paths": len(keys),
                           "per_pitch_keys": sorted({k.split("[].", 1)[1] for k in keys if k.startswith("team_home[].")}),
                           "position_like_keys": hits}
    return summary


def main() -> None:
    if "--refetch" in sys.argv or not FETCH_LOG.exists():
        fetch()
    summary = analyze()
    config.PHASE0_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.PHASE0_RESULTS_DIR / "check3_positioning.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    for name in PAGES:
        prof = summary[name].get("position_rows_profile")
        if prof:
            print(name, json.dumps({k: prof[k] for k in prof if k != "fields"}, default=str))
        if "median_avg_norm_start_distance_by_pos" in summary[name]:
            print(name, summary[name]["median_avg_norm_start_distance_by_pos"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
