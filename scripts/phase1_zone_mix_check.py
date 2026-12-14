"""How much did the attack-zone mix change in 2026, and what would missing it cost? (Thomas, 2026-11-02.)

The simulator's zone mix is fitted on 2023-2025 during validation, and 2026 has fewer Heart and more Waste
pitches. This reports:

  1. Shares by zone, 2026 vs. 2023-2025, against how much a season normally differs from the others.
  2. The same by count, since the simulator draws zones count by count, split into "more pitches in
     different counts" vs. "different zones within a count".
  3. The cost in runs. Each zone at each count gets a value from 2023-2025: RE288(next pitch) + runs -
     RE288(this pitch), from the Markov-chain RE288. Holding those values fixed and swapping only the
     mix gives the runs per PA a 2023-2025 mix would miss. It is a first-order estimate: each pitch's
     value already includes what it does to later pitches.
  4. Is the shift real, or relabeling? 2026 measures at mid-plate against a height-based zone. This
     re-labels 2025's pitches that way: location projected to mid-plate (brief Check 5's function) against
     each batter's 2026 zone. The change on the same pitches is measurement; what's left is behavior.

Uncertainty comes from resampling whole games (a Poisson bootstrap with a fixed seed).
Writes results/phase1/zone_mix_check.json and zone_mix_by_count.csv, or with --relabeled, the same
comparison on the 2026-rule labels (phase1_relabel_zones.py) as zone_mix_check_relabeled.json and
zone_mix_by_count_relabeled.csv.
Usage: python scripts/phase1_zone_mix_check.py [--relabeled]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY, attack_zone_pct, zone_from_pct  # noqa: E402
from buntrl.rewards import N_RE288_CELLS, markov_re, pitch_transitions  # noqa: E402
from phase1_tables import load_build_pitches  # noqa: E402

RELABELED = "--relabeled" in sys.argv   # compare seasons on the 2026-rule labels from phase1_relabel_zones.py
KEY = PA_KEY + ["pitch_number"]
ZONES = list(config.ATTACK_ZONE_CODES)
COUNTS = [(b, s) for b in range(config.MAX_BALLS + 1) for s in range(config.MAX_STRIKES + 1)]
N_COUNTS, N_ZONES = len(COUNTS), len(ZONES)
REPS, SEED = config.RE_BOOTSTRAP_REPS, config.SEEDS[0]
BUILD, CHECK = list(config.RE_BUILD_SEASONS), config.RE_TABLE_SEASON
SEASONS = list(config.SEASONS)
PHYSICS = ["vx0", "vy0", "vz0", "ax", "ay", "az", "release_pos_x", "release_pos_y", "release_pos_z"]


def zone_labels(season: int) -> pd.DataFrame:
    """Each located pitch's zone, in Savant's names: Savant's own, or the 2026-rule labels with --relabeled."""
    if not RELABELED:
        return pd.read_parquet(config.DATA_DIR / config.RAW_ATTACK_ZONE_FILE.format(season=season), columns=KEY + ["savant_zone"])
    t = pd.read_parquet(config.PITCH_ZONES_FILE, columns=KEY + ["season", "zone"])
    t = t[t["season"] == season]
    back = {ours: savant for savant, ours in config.ZONE_NAME.items()}
    return t[KEY].assign(savant_zone=t["zone"].map(back).to_numpy())


def located_pitches(season: int) -> pd.DataFrame:
    """Regular-season pitches with their zone: game, count cell and zone."""
    df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season), columns=KEY + ["game_type", "balls", "strikes"])
    df = df[df["game_type"].isin(config.REGULAR_SEASON_TYPES)].copy()
    df[KEY] = df[KEY].astype("int64")
    m = df.merge(zone_labels(season), on=KEY)
    m = m[m["balls"].between(0, config.MAX_BALLS) & m["strikes"].between(0, config.MAX_STRIKES)]
    m["count_i"] = m["balls"].astype(int) * (config.MAX_STRIKES + 1) + m["strikes"].astype(int)
    m["zone_i"] = m["savant_zone"].map({z: i for i, z in enumerate(ZONES)})
    return m


def compare(M: np.ndarray, pas: np.ndarray, target: list, base: list, values: np.ndarray) -> dict:
    """Target seasons vs. base seasons, for one array of count x zone pitch counts by season."""
    T, B = M[target].sum(axis=0), M[base].sum(axis=0)
    wt, wb = T.sum(axis=1) / T.sum(), B.sum(axis=1) / B.sum()
    pit, pib = T / T.sum(axis=1, keepdims=True), B / B.sum(axis=1, keepdims=True)
    visits = T.sum(axis=1) / pas[target].sum()     # pitches at each count, per PA, in the target seasons
    return {"share_gap": T.sum(axis=0) / T.sum() - B.sum(axis=0) / B.sum(),
            "gap_within_count": (wt[:, None] * (pit - pib)).sum(axis=0),
            "gap_from_count_mix": ((wt - wb)[:, None] * pib).sum(axis=0),
            "runs_per_pa": float((visits[:, None] * (pit - pib) * values).sum()),
            "runs_per_pa_by_zone": (visits[:, None] * (pit - pib) * values).sum(axis=0)}


def project(df: pd.DataFrame, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Pitch location (ft) at plate depth y: brief Check 5's function, anchored at the release point."""
    v = {c: df[c].astype(float).to_numpy() for c in PHYSICS}

    def time_at(depth):
        a, b, c = 0.5 * v["ay"], v["vy0"], 50.0 - depth
        return (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    tr = time_at(v["release_pos_y"])
    x0 = v["release_pos_x"] - v["vx0"] * tr - 0.5 * v["ax"] * tr ** 2
    z0 = v["release_pos_z"] - v["vz0"] * tr - 0.5 * v["az"] * tr ** 2
    t = time_at(y)
    return x0 + v["vx0"] * t + 0.5 * v["ax"] * t ** 2, z0 + v["vz0"] * t + 0.5 * v["az"] * t ** 2


def relabel_test(shares_actual: dict) -> dict:
    """Re-label 2025's pitches the 2026 way. The change on the same pitches is measurement, not behavior."""
    prior, check = BUILD[-1], CHECK
    cols = KEY + ["game_type", "batter", "plate_x", "plate_z", "sz_top", "sz_bot"] + PHYSICS
    frames = {}
    for s in (prior, check):
        d = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=s), columns=cols)
        d = d[d["game_type"].isin(config.REGULAR_SEASON_TYPES)].copy()
        d[KEY + ["batter"]] = d[KEY + ["batter"]].astype("int64")
        lab = pd.read_parquet(config.DATA_DIR / config.RAW_ATTACK_ZONE_FILE.format(season=s), columns=KEY + ["savant_zone"])
        frames[s] = d.merge(lab, on=KEY).dropna(subset=PHYSICS + ["plate_x", "plate_z", "sz_top", "sz_bot"]).reset_index(drop=True)

    # Brief Check 5, skipped in Phase 0: which plate depth reproduces each season's reported location?
    depth = {}
    for s, d in frames.items():
        row = {}
        for name, y in (("front_of_plate", config.FRONT_OF_PLATE_Y_FT), ("mid_plate", config.MID_PLATE_Y_FT)):
            px, pz = project(d, y)
            row[name] = {"median_abs_error_in_x": round(float(np.median(np.abs(px - d["plate_x"].astype(float).to_numpy()))) * 12, 3),
                         "median_abs_error_in_z": round(float(np.median(np.abs(pz - d["plate_z"].astype(float).to_numpy()))) * 12, 3)}
        row["within_batter_sd_of_zone_top_in"] = round(float(d["sz_top"].astype(float).groupby(d["batter"]).std().median()) * 12, 3)
        row["within_batter_sd_of_zone_bottom_in"] = round(float(d["sz_bot"].astype(float).groupby(d["batter"]).std().median()) * 12, 3)
        depth[s] = row

    d, zones26 = frames[prior], frames[check].groupby("batter")[["sz_top", "sz_bot"]].median().astype(float)
    d = d[d["batter"].isin(zones26.index)].reset_index(drop=True)
    r = config.BALL_DIAMETER_IN / 2
    mx, mz = project(d, config.MID_PLATE_Y_FT)
    top26, bot26 = d["batter"].map(zones26["sz_top"]).to_numpy(), d["batter"].map(zones26["sz_bot"]).to_numpy()
    top, bot = d["sz_top"].astype(float).to_numpy(), d["sz_bot"].astype(float).to_numpy()
    x, z = d["plate_x"].astype(float).to_numpy(), d["plate_z"].astype(float).to_numpy()
    shares = lambda lab: {zn: round(100 * float((lab == zn).mean()), 2) for zn in ZONES}  # noqa: E731
    as_labeled = shares(d["savant_zone"].to_numpy())
    formula = shares(zone_from_pct(attack_zone_pct(x, z, top, bot, r)))
    mid_only = shares(zone_from_pct(attack_zone_pct(mx, mz, top, bot, r)))
    zone_only = shares(zone_from_pct(attack_zone_pct(x, z, top26, bot26, r)))
    both = zone_from_pct(attack_zone_pct(mx, mz, top26, bot26, r))
    both_s = shares(both)
    moved = float((both != d["savant_zone"].to_numpy()).mean())
    measure = {zn: round(both_s[zn] - as_labeled[zn], 2) for zn in ZONES}
    actual = {zn: round(shares_actual[check][zn] - shares_actual[prior][zn], 2) for zn in ZONES}
    return {"check_5_plate_depth": depth,
            "pitches_2025_with_batter_in_2026": int(len(d)), "pitches_2025_all_located": int(len(frames[prior])),
            "2025_as_labeled_pct": as_labeled, "2025_formula_check_pct": formula, "2025_mid_plate_only_pct": mid_only,
            "2025_2026_style_zone_only_pct": zone_only, "2025_both_pct": both_s,
            "pct_of_2025_pitches_that_change_zone": round(100 * moved, 2),
            "actual_shift_2025_to_2026_pts": actual, "measurement_effect_pts": measure,
            "left_over_pts": {zn: round(actual[zn] - measure[zn], 2) for zn in ZONES}}


def main() -> None:
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group", "game_pk", "at_bat_number"])
    rng = np.random.default_rng(SEED)
    data = {s: located_pitches(s) for s in SEASONS}
    pa_reg = pa[pa["group"] == "regular"]
    M = np.zeros((len(SEASONS), N_COUNTS, N_ZONES))
    pas = np.zeros(len(SEASONS))
    agg = {}
    for i, s in enumerate(SEASONS):
        d = data[s]
        M[i] = np.bincount(d["count_i"].to_numpy() * N_ZONES + d["zone_i"].to_numpy(), minlength=N_COUNTS * N_ZONES).reshape(N_COUNTS, N_ZONES)
        pas[i] = (pa_reg["season"] == s).sum()
        g = d.groupby(["game_pk", "count_i", "zone_i"]).size().rename("n").reset_index()
        games = sorted(set(g["game_pk"]) | set(pa_reg.loc[pa_reg["season"] == s, "game_pk"]))
        idx = {int(k): j for j, k in enumerate(games)}
        pa_by_game = pa_reg[pa_reg["season"] == s].groupby("game_pk").size()
        agg[s] = (g["game_pk"].map(idx).to_numpy(), g["count_i"].to_numpy() * N_ZONES + g["zone_i"].to_numpy(), g["n"].to_numpy().astype(float),
                  np.array([pa_by_game.get(k, 0) for k in games], dtype=float), len(games))

    # Each zone's value at each count, from 2023-2025 (innings 1-8), using the Markov-chain RE288.
    pa_keys = pd.read_parquet(config.PA_TABLE_FILE)
    p = load_build_pitches(pa_keys)
    p8 = p[p["inning"] <= config.RE_TABLE_MAX_INNING].reset_index(drop=True)
    legal = p8["balls"].between(0, config.MAX_BALLS) & p8["strikes"].between(0, config.MAX_STRIKES)
    q = p8[legal].reset_index(drop=True)
    t = pitch_transitions(p8)
    chain = markov_re(t["from_cell"].to_numpy(), t["to_cell"].to_numpy(), t["runs"].to_numpy(), n_states=N_RE288_CELLS)
    v = np.append(chain, 0.0)
    q["pitch_value"] = v[t["to_cell"].to_numpy()] + t["runs"].to_numpy() - v[t["from_cell"].to_numpy()]
    q[KEY] = q[KEY].astype("int64")
    q = q.merge(pd.concat([zone_labels(s) for s in BUILD]), on=KEY)
    q["count_i"] = q["balls"].astype(int) * (config.MAX_STRIKES + 1) + q["strikes"].astype(int)
    q["zone_i"] = q["savant_zone"].map({z: i for i, z in enumerate(ZONES)})
    values = (q.groupby(["count_i", "zone_i"])["pitch_value"].mean().unstack().reindex(index=range(N_COUNTS), columns=range(N_ZONES))).to_numpy()
    zone_value = q.groupby("savant_zone")["pitch_value"].mean().reindex(ZONES)

    idx = {s: i for i, s in enumerate(SEASONS)}
    folds = {"2026_vs_2023_2025": ([idx[CHECK]], [idx[s] for s in BUILD])}
    for s in BUILD:
        folds[f"{s}_vs_other_two"] = ([idx[s]], [idx[o] for o in BUILD if o != s])
    point = {name: compare(M, pas, a, b, values) for name, (a, b) in folds.items()}
    boots = {name: {"gap": np.zeros((REPS, N_ZONES)), "runs": np.zeros(REPS), "cell": np.zeros((REPS, N_COUNTS, N_ZONES))} for name in folds}
    for r in range(REPS):
        Mr, pr = np.zeros_like(M), np.zeros_like(pas)
        for i, s in enumerate(SEASONS):
            gi, ci, ni, pg, n_games = agg[s]
            w = rng.poisson(1.0, n_games).astype(float)
            Mr[i] = np.bincount(ci, weights=w[gi] * ni, minlength=N_COUNTS * N_ZONES).reshape(N_COUNTS, N_ZONES)
            pr[i] = (w * pg).sum()
        for name, (a, b) in folds.items():
            res = compare(Mr, pr, a, b, values)
            boots[name]["gap"][r], boots[name]["runs"][r] = res["share_gap"], res["runs_per_pa"]
            T, B = Mr[a].sum(axis=0), Mr[b].sum(axis=0)
            boots[name]["cell"][r] = T / T.sum(axis=1, keepdims=True) - B / B.sum(axis=1, keepdims=True)

    shares_by_season = {s: {z: round(100 * float(M[i, :, k].sum() / M[i].sum()), 2) for k, z in enumerate(ZONES)} for i, s in enumerate(SEASONS)}
    B = M[[idx[s] for s in BUILD]].sum(axis=0)
    out = {"reps": REPS, "seed": SEED, "shares_pct_by_season": shares_by_season,
           "shares_pct_2023_2025": {z: round(100 * float(B[:, k].sum() / B.sum()), 2) for k, z in enumerate(ZONES)},
           "comparisons": {}, "value_per_pitch_by_zone_runs": zone_value.round(4).to_dict()}
    for name, res in point.items():
        gap_se = boots[name]["gap"].std(axis=0, ddof=1)
        out["comparisons"][name] = {
            "share_gap_pts": {z: round(100 * float(res["share_gap"][k]), 2) for k, z in enumerate(ZONES)},
            "se_pts": {z: round(100 * float(gap_se[k]), 3) for k, z in enumerate(ZONES)},
            "gap_within_count_pts": {z: round(100 * float(res["gap_within_count"][k]), 2) for k, z in enumerate(ZONES)},
            "gap_from_count_mix_pts": {z: round(100 * float(res["gap_from_count_mix"][k]), 2) for k, z in enumerate(ZONES)},
            "runs_per_pa": round(res["runs_per_pa"], 5), "se_runs_per_pa": round(float(boots[name]["runs"].std(ddof=1)), 5),
            "runs_per_600_pas": round(res["runs_per_pa"] * config.SEASON_PAS, 2),
            "runs_per_pa_by_zone": {z: round(float(res["runs_per_pa_by_zone"][k]), 5) for k, z in enumerate(ZONES)}}

    # By count.
    A = M[idx[CHECK]]
    pia, pib = A / A.sum(axis=1, keepdims=True), B / B.sum(axis=1, keepdims=True)
    cell_se = boots["2026_vs_2023_2025"]["cell"].std(axis=0, ddof=1)
    rows = [{"count": f"{b}-{s}", "zone": z, "pitches_2026": int(A[c, k]), "pct_2023_2025": round(100 * float(pib[c, k]), 2),
             "pct_2026": round(100 * float(pia[c, k]), 2), "gap_pts": round(100 * float(pia[c, k] - pib[c, k]), 2),
             "se_pts": round(100 * float(cell_se[c, k]), 2), "value_per_pitch_runs": round(float(values[c, k]), 4)}
            for c, (b, s) in enumerate(COUNTS) for k, z in enumerate(ZONES)]
    t_count = pd.DataFrame(rows)
    suffix = "_relabeled" if RELABELED else ""
    t_count.to_csv(config.PHASE1_RESULTS_DIR / f"zone_mix_by_count{suffix}.csv", index=False)
    out["largest_gaps_by_count"] = t_count.reindex(t_count["gap_pts"].abs().sort_values(ascending=False).index).head(8).to_dict("records")
    out["heart_and_waste_by_count"] = t_count[t_count["zone"].isin(["Heart", "Waste"])].pivot(index="count", columns="zone", values="gap_pts").to_dict("index")
    if not RELABELED:
        out["relabel_test"] = relabel_test(shares_by_season)

    (config.PHASE1_RESULTS_DIR / f"zone_mix_check{suffix}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
