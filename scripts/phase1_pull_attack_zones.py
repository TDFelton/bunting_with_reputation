"""Phase 1, substep 1c: Savant's attack-zone label (Heart / Shadow / Chase / Waste) for every pitch.

ASK A4 (decided 2026-10-28): zones are Savant's own classification. The Statcast CSV has no
attack-zone column, but Savant's search has an "Attack Zones" filter. Requesting one zone at a
time and recording which request returned each pitch gives Savant's label for every pitch.

Modes
  --sample      The dates in config.ATTACK_ZONE_SAMPLE_DATES: 4 zones x 2 dates = 8 requests.
                Checks that (1) the filter works: the four zones never share a pitch and together
                cover every pitch with a location, and (2) the labels are Tango's four zones: they
                agree with config.ATTACK_ZONE_PCT_BOUNDS applied to plate_x, plate_z, sz_top, sz_bot.
                Writes results/phase1/attack_zone_sample.{csv,json}. Nothing goes to data/.
  [season ...]  Full pull in ATTACK_ZONE_WINDOW_DAYS windows. First every (window, zone) request
                goes out through SAVANT_WORKERS threads, which fills pybaseball's cache. Then each
                season is assembled window by window from the cache: a window whose labels cover
                less than ATTACK_ZONE_MIN_COVERAGE of its located pitches is split in half and
                re-requested, and a request that failed in the threaded stage is tried again.
                Writes data/savant_attack_zones_{season}.parquet (never overwritten) and
                results/phase1/attack_zone_pull_{season}.json.
  --check       No requests. Reads the saved season files and checks them against our pull: one
                label per located pitch, none on unlocated ones, and agreement with Tango's
                boundaries on every pitch. Writes results/phase1/attack_zone_check.json and
                attack_zone_shares.csv (zone shares by season, regular season vs. postseason).

Usage: python scripts/phase1_pull_attack_zones.py --sample
       python scripts/phase1_pull_attack_zones.py [season ...]   (default: all of config.SEASONS)
       python scripts/phase1_pull_attack_zones.py --check
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import attack_zone_pct, attack_zone_search_path, zone_from_pct  # noqa: E402

# pybaseball reads PYBASEBALL_CACHE when it is imported, so set it first (as in checks/step0_pull.py).
os.environ["PYBASEBALL_CACHE"] = str(config.PYBASEBALL_CACHE_DIR)
import pybaseball.datasources.statcast as statcast_ds  # noqa: E402
from pybaseball import cache  # noqa: E402

# pybaseball 2.2.7 fetches with requests.get(url, timeout=None) (its only network call in this
# module), so a request Savant stops answering waits forever. Give that call our timeout: a stalled
# request then raises and fetch_zone retries it. The URL and pybaseball's cache keys are unchanged.
_requests_get = statcast_ds.requests.get
statcast_ds.requests = SimpleNamespace(
    get=lambda url, **kwargs: _requests_get(url, **{**kwargs, "timeout": config.SAVANT_TIMEOUT_S}))

KEY = ["game_pk", "at_bat_number", "pitch_number"]
LOC = ["plate_x", "plate_z", "sz_top", "sz_bot"]
RAW_COLS = KEY + ["game_date", "game_type", "description"] + LOC
ZONES = list(config.ATTACK_ZONE_CODES)


def read_raw(season: int) -> pd.DataFrame:
    """Our own pull of the season (data/statcast_{season}.parquet), with a 'located' flag."""
    raw = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season), columns=RAW_COLS)
    raw[KEY] = raw[KEY].astype("int64")
    raw["game_date"] = pd.to_datetime(raw["game_date"]).dt.date
    raw["located"] = raw[["plate_x", "plate_z"]].notna().all(axis=1)
    return raw


def fetch_zone(zone: str, start: date, end: date) -> tuple[pd.DataFrame, dict, list]:
    """All pitches Savant files under one attack zone between start and end (inclusive).

    Returns the pitches (key, location and game type only), a log entry, and the full list of
    columns Savant sent.
    """
    path, failures = attack_zone_search_path(zone, str(start), str(end)), []
    for attempt in range(config.SAVANT_MAX_TRIES):
        t0 = time.time()
        try:
            df = statcast_ds.get_statcast_data_from_csv_url(path)
            if df is not None and "error" in df.columns:
                raise RuntimeError(f"Savant error: {df['error'].iloc[0]}")
            break
        except Exception as exc:  # a bad reply (HTML page, cut-off CSV, dropped connection): wait, retry
            failures.append(f"{type(exc).__name__}: {str(exc)[:200]}")
            if attempt + 1 == config.SAVANT_MAX_TRIES:
                raise RuntimeError(f"{zone} {start}..{end} failed {len(failures)} times: {failures}") from exc
            wait = config.SAVANT_RETRY_WAIT_S * 2 ** attempt
            print(f"  {start}..{end} {zone:<6} try {attempt + 1} failed ({failures[-1][:80]}); retrying in {wait}s",
                  flush=True)
            time.sleep(wait)
    seconds = time.time() - t0
    keep = KEY + LOC + ["game_type"]
    columns = [] if df is None else list(df.columns)
    df = pd.DataFrame(columns=keep) if df is None or df.empty else df[keep].copy()
    df["savant_zone"] = zone
    df[KEY] = df[KEY].astype("int64")
    return df, {"zone": zone, "start": str(start), "end": str(end), "rows": int(len(df)),
                "seconds": round(seconds, 1), "failed_tries": failures}, columns


def fetch_window(start: date, end: date) -> tuple[pd.DataFrame, list, list]:
    """Savant's label for every pitch in the window: one request per zone, stacked."""
    parts, log, columns = [], [], set()
    for zone in ZONES:
        df, entry, cols = fetch_zone(zone, start, end)
        parts.append(df)
        log.append(entry)
        columns |= set(cols)
        print(f"  {start}..{end} {zone:<6} {entry['rows']:>6,} rows {entry['seconds']:>5.1f}s", flush=True)
    return pd.concat(parts, ignore_index=True), log, sorted(columns)


def coverage(raw: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """How Savant's labels line up with our pull of the same pitches."""
    dup = labels.duplicated(KEY, keep=False)
    m = raw.merge(labels[KEY + ["savant_zone"]].drop_duplicates(KEY), on=KEY, how="left")
    labeled = m["savant_zone"].notna()
    extra = labels.merge(raw[KEY], on=KEY, how="left", indicator=True)
    located, hits = int(raw["located"].sum()), int((m["located"] & labeled).sum())
    return {
        "pitches_in_our_pull": int(len(raw)),
        "located": located,
        "located_and_labeled": hits,
        # A window with no games (e.g. the All-Star break) is complete by definition.
        "share_of_located_labeled": round(hits / located, 6) if located else 1.0,
        "located_but_unlabeled": int((m["located"] & ~labeled).sum()),
        "labeled_but_not_located": int((~m["located"] & labeled).sum()),
        "pitches_in_two_zones": int(labels.loc[dup, KEY].drop_duplicates().shape[0]),
        "labels_not_in_our_pull": int((extra["_merge"] == "left_only").sum()),
        "unlocated_descriptions": m.loc[~m["located"], "description"].value_counts().to_dict(),
    }


def check_sample(raw: pd.DataFrame, labels: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Is the filter working, and are Savant's labels Tango's four zones?"""
    m = raw[raw["located"]].merge(labels.drop_duplicates(KEY), on=KEY, how="inner", suffixes=("", "_savant"))
    out = {"location_fields_max_abs_diff_ft": {
        c: round(float((m[c] - m[f"{c}_savant"]).abs().max()), 6) for c in LOC}}
    # Two readings of where Tango's 100% border is: the zone widened by the ball's radius on every
    # side (his Feb 8, 2026 post: "20 inches wide and 24 inches tall, once you include the width
    # of the ball"), or the bare zone.
    variants = {"border_plus_ball_radius": config.BALL_DIAMETER_IN / 2, "bare_zone": 0.0}
    for name, radius in variants.items():
        pct = attack_zone_pct(m["plate_x"], m["plate_z"], m["sz_top"], m["sz_bot"], radius)
        m[f"pct_{name}"] = pct
        m[f"tango_{name}"] = zone_from_pct(pct)
        agree = m[f"tango_{name}"] == m["savant_zone"]
        out[name] = {
            "agreement_by_season": agree.groupby(m["season"]).mean().round(4).to_dict(),
            "confusion_savant_rows_tango_cols": pd.crosstab(m["savant_zone"], m[f"tango_{name}"])
                                                  .reindex(index=ZONES, columns=ZONES, fill_value=0).to_dict("index"),
            "pct_range_by_savant_zone": m.groupby("savant_zone")[f"pct_{name}"]
                                         .quantile([0, 0.01, 0.99, 1]).unstack().round(1).reindex(ZONES)
                                         .rename(columns=str).to_dict("index"),
        }
    return out, m


def run_sample() -> None:
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {"dates": list(config.ATTACK_ZONE_SAMPLE_DATES), "requests": [], "coverage": {},
              "columns_savant_returns_but_our_pull_lacks": {}}
    frames = []
    for d in config.ATTACK_ZONE_SAMPLE_DATES:
        day = date.fromisoformat(d)
        raw = read_raw(day.year)
        raw = raw[raw["game_date"] == day].assign(season=day.year)
        labels, log, columns = fetch_window(day, day)
        report["requests"] += log
        report["coverage"][d] = coverage(raw, labels)
        # Does Savant's CSV now carry a column our pull lacks (for example, an attack-zone field)?
        ours = pq.read_schema(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=day.year)).names
        report["columns_savant_returns_but_our_pull_lacks"][d] = sorted(set(columns) - set(ours) - {"savant_zone"})
        frames.append((raw, labels))
    raw_all = pd.concat([r for r, _ in frames], ignore_index=True)
    lab_all = pd.concat([lab for _, lab in frames], ignore_index=True)
    report["tango_check"], m = check_sample(raw_all, lab_all)
    secs = [r["seconds"] for r in report["requests"]]
    report["seconds_per_request"] = {"mean": round(float(np.mean(secs)), 1), "max": max(secs)}
    keep = KEY + ["season", "game_date", "description"] + LOC + ["savant_zone"] + \
        [c for c in m.columns if c.startswith(("pct_", "tango_"))]
    m[keep].to_csv(config.PHASE1_RESULTS_DIR / "attack_zone_sample.csv", index=False)
    (config.PHASE1_RESULTS_DIR / "attack_zone_sample.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


def pull_window(raw: pd.DataFrame, start: date, end: date, log: list) -> pd.DataFrame:
    """Labels for [start, end]; split the window in half if Savant's answer looks incomplete."""
    labels, entries, _ = fetch_window(start, end)
    in_window = raw[(raw["game_date"] >= start) & (raw["game_date"] <= end)]
    cov = coverage(in_window, labels)
    if cov["pitches_in_two_zones"]:
        raise RuntimeError(f"{start}..{end}: pitches returned under two zones; the filter isn't working")
    if cov["share_of_located_labeled"] < config.ATTACK_ZONE_MIN_COVERAGE and start < end:
        mid = start + timedelta(days=(end - start).days // 2)
        log.append({"start": str(start), "end": str(end), "split": True, "coverage": cov, "requests": entries})
        return pd.concat([pull_window(raw, start, mid, log), pull_window(raw, mid + timedelta(days=1), end, log)])
    log.append({"start": str(start), "end": str(end), "split": False, "coverage": cov, "requests": entries})
    return labels


def windows(first: date, last: date):
    """Consecutive ATTACK_ZONE_WINDOW_DAYS-day (start, end) windows covering first..last."""
    start = first
    while start <= last:
        end = min(start + timedelta(days=config.ATTACK_ZONE_WINDOW_DAYS - 1), last)
        yield start, end
        start = end + timedelta(days=1)


def season_dates(season: int) -> tuple[date, date]:
    """First and last game date in our pull of the season (regular season and postseason)."""
    d = pd.to_datetime(pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season),
                                       columns=["game_date"])["game_date"]).dt.date
    return d.min(), d.max()


def prefetch(seasons: list) -> None:
    """Send every (window, zone) request of the unsaved seasons through a thread pool.

    Only fills pybaseball's cache; pull_season then reads the answers in order. A request that
    fails every try here is logged and left for pull_season to try again.
    """
    jobs = [(zone, start, end) for s in seasons
            if not (config.DATA_DIR / config.RAW_ATTACK_ZONE_FILE.format(season=s)).exists()
            for start, end in windows(*season_dates(s)) for zone in ZONES]
    print(f"prefetch: {len(jobs)} requests, {config.SAVANT_WORKERS} at a time", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=config.SAVANT_WORKERS) as pool:
        futures = {pool.submit(fetch_zone, *job): job for job in jobs}
        for done, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as exc:  # pull_season retries it; log and keep going
                failed.append(futures[fut])
                print(f"prefetch: {futures[fut]} failed: {str(exc)[:200]}", flush=True)
            if done % 50 == 0:
                print(f"prefetch: {done}/{len(jobs)} done", flush=True)
    print(f"prefetch: finished; {len(failed)} requests left for the sequential pass", flush=True)


def pull_season(season: int) -> None:
    out_path = config.DATA_DIR / config.RAW_ATTACK_ZONE_FILE.format(season=season)
    if out_path.exists():
        print(f"{season}: {out_path.name} exists; skipping (raw pulls are never overwritten)")
        return
    raw = read_raw(season)
    first, last = raw["game_date"].min(), raw["game_date"].max()
    log, parts, t0 = [], [], time.time()
    for start, end in windows(first, last):
        parts.append(pull_window(raw, start, end, log))
    labels = pd.concat(parts, ignore_index=True).drop_duplicates(KEY)
    labels["game_type"] = labels["game_type"].astype(str)
    labels[KEY + ["game_type", "savant_zone"]].to_parquet(out_path, index=False)
    summary = {"season": season, "window": [str(first), str(last)], "coverage": coverage(raw, labels),
               "zone_counts": labels["savant_zone"].value_counts().to_dict(),
               "requests": sum(len(w["requests"]) for w in log), "windows_split": sum(w["split"] for w in log),
               "minutes": round((time.time() - t0) / 60, 1), "windows": log}
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.PHASE1_RESULTS_DIR / f"attack_zone_pull_{season}.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"{season}: {len(labels):,} labels -> {out_path.name}; coverage {summary['coverage']}", flush=True)


def run_check() -> None:
    """Check the saved labels against our pull and against Tango's boundaries (no requests)."""
    report, shares = {}, []
    bounds = np.array(config.ATTACK_ZONE_PCT_BOUNDS)
    for season in config.SEASONS:
        raw = read_raw(season)
        lab = pd.read_parquet(config.DATA_DIR / config.RAW_ATTACK_ZONE_FILE.format(season=season))
        dup = int(lab.duplicated(KEY).sum())
        m = raw.merge(lab.drop_duplicates(KEY)[KEY + ["savant_zone"]], on=KEY, how="left")
        loc, labeled = m["located"], m["savant_zone"].notna()
        pct = attack_zone_pct(m["plate_x"], m["plate_z"], m["sz_top"], m["sz_bot"], config.BALL_DIAMETER_IN / 2)
        formula = pd.Series(zone_from_pct(pct), index=m.index)
        differ = loc & (formula != m["savant_zone"])
        # How close the disagreements sit to a boundary, in % points (10% is about an inch).
        gap = np.min(np.abs(pct[:, None] - bounds[None, :]), axis=1)
        report[season] = {
            "label_rows": int(len(lab)), "duplicate_keys": dup,
            "located_pitches": int(loc.sum()), "located_without_label": int((loc & ~labeled).sum()),
            "unlocated_pitches": int((~loc).sum()), "unlocated_with_label": int((~loc & labeled).sum()),
            "located_missing_sz": int((loc & m[["sz_top", "sz_bot"]].isna().any(axis=1)).sum()),
            "formula_agreement": round(float(1 - differ.sum() / loc.sum()), 6),
            "formula_disagreements": int(differ.sum()),
            "disagreements_savant_to_formula": {
                f"{a} -> {b}": int(n) for (a, b), n in
                pd.crosstab(m.loc[differ, "savant_zone"], formula[differ].fillna("no location")).stack().items()
                if n > 0} if differ.any() else {},
            "disagreement_max_gap_to_boundary_pct":
                round(float(np.nanmax(gap[differ.to_numpy()])), 3) if differ.any() else None,
            "game_types": m.loc[loc, "game_type"].value_counts().to_dict(),
        }
        m["group"] = np.where(m["game_type"].isin(config.REGULAR_SEASON_TYPES), "regular", "postseason")
        t = m[loc].groupby(["group", "savant_zone"]).size().rename("pitches").reset_index().assign(season=season)
        t["share"] = (t["pitches"] / t.groupby("group")["pitches"].transform("sum")).round(4)
        shares.append(t)
        print(season, report[season], flush=True)
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.PHASE1_RESULTS_DIR / "attack_zone_check.json").write_text(json.dumps(report, indent=2, default=str))
    out = pd.concat(shares, ignore_index=True)
    out["savant_zone"] = pd.Categorical(out["savant_zone"], ZONES)
    out = out.sort_values(["group", "season", "savant_zone"])
    out.assign(our_name=out["savant_zone"].map(config.ZONE_NAME))[
        ["season", "group", "savant_zone", "our_name", "pitches", "share"]].to_csv(
        config.PHASE1_RESULTS_DIR / "attack_zone_shares.csv", index=False)
    print(out.to_string(index=False))


def main() -> None:
    if sys.argv[1:] == ["--check"]:
        run_check()
        return
    cache.enable()
    if sys.argv[1:] == ["--sample"]:
        run_sample()
        return
    seasons = [int(s) for s in sys.argv[1:]] or list(config.SEASONS)
    prefetch(seasons)
    for season in seasons:
        pull_season(season)


if __name__ == "__main__":
    main()
