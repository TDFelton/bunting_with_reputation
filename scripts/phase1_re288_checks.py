"""Calibration checks on RE288, the per-count table (Thomas's picks, 2026-11-02).

Run `python scripts/phase1_tables.py re` first. Nothing here changes a table.

  1. Out of sample: predict each season's cells from the other build seasons, and 2026 from 2023-2025.
     Also: do the wrong-way comparisons in the pooled table show up again in other seasons?
  2. Run totals: Statcast's scores vs. official league runs, and runs scored by count before the
     pitch, which should add up to the same totals.
  4. Carry-over: RE288 by pitcher role (the game's first pitcher vs. a reliever), and how much of
     the extra scoring after a leadoff homer is who is on the field, not what just happened.
  5. Internal consistency at the pitch level: in each cell, the mean of RE(next pitch) + runs -
     RE(this pitch) should be 0 if only the current cell matters. The Bellman residual.
  B3. The Markov-chain version of RE288, solved from pitch-to-pitch transitions: how it differs,
     whether the wrong-way comparisons go away, and whether it predicts held-out seasons better.

Uncertainty comes from resampling whole half-innings (a Poisson bootstrap with a fixed seed).

Writes results/phase1/re288_checks.json, re288_loso_cells.csv, re288_bellman.csv,
re288_markov_chain.csv, re288_by_pitcher_role.csv and run_totals.csv.
Usage: python scripts/phase1_re288_checks.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import BASE_OUT_STATES, HALF_INNING, PA_KEY  # noqa: E402
from buntrl.rewards import N_RE288_CELLS, half_inning_transitions, markov_re, pitch_cell, pitch_transitions  # noqa: E402
from phase1_tables import load_build_pitches  # noqa: E402

COUNTS = [(b, s) for b in range(config.MAX_BALLS + 1) for s in range(config.MAX_STRIKES + 1)]
N_COUNTS = len(COUNTS)
N = N_RE288_CELLS
REPS, SEED = config.RE_BOOTSTRAP_REPS, config.SEEDS[0]
BUILD = list(config.RE_BUILD_SEASONS)
ALL = list(config.SEASONS)
CHECK_SEASON = config.RE_TABLE_SEASON


def cell_label(c: int) -> tuple[str, str]:
    b, s = COUNTS[c % N_COUNTS]
    return BASE_OUT_STATES[c // N_COUNTS], f"{b}-{s}"


def sums(cell: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted sum of y and of the weights, in each RE288 cell."""
    if w is None:
        return np.bincount(cell, weights=y, minlength=N), np.bincount(cell, minlength=N).astype(float)
    return np.bincount(cell, weights=w * y, minlength=N), np.bincount(cell, weights=w, minlength=N)


def monotonic_pairs() -> list:
    """Every RE288 comparison that should rise with a ball or fall with a strike: (from, to, sign)."""
    pairs = []
    for st in range(len(BASE_OUT_STATES)):
        for ci, (b, s) in enumerate(COUNTS):
            for db, ds, sign in ((1, 0, 1), (0, 1, -1)):
                if b + db <= config.MAX_BALLS and s + ds <= config.MAX_STRIKES:
                    pairs.append((st * N_COUNTS + ci, st * N_COUNTS + COUNTS.index((b + db, s + ds)), sign))
    return pairs


def wrong_way(table: np.ndarray, pairs: list) -> np.ndarray:
    """True where a comparison goes the wrong way in this table."""
    return np.array([sign * (table[b] - table[a]) < 0 for a, b, sign in pairs])


def check_1(data: dict, boot_s: np.ndarray, boot_n: np.ndarray, out: dict) -> tuple[pd.DataFrame, list]:
    """Predict each held-out season's cells from the others."""
    point_s = {s: sums(data[s]["cell"], data[s]["y"])[0] for s in ALL}
    point_n = {s: sums(data[s]["cell"], data[s]["y"])[1] for s in ALL}
    folds = [(s, [t for t in BUILD if t != s]) for s in BUILD] + [(CHECK_SEASON, BUILD)]
    cells, summary, bins = [], {}, []
    for held, train in folds:
        ti = [ALL.index(t) for t in train]
        hi = ALL.index(held)
        pred = sum(point_s[t] for t in train) / sum(point_n[t] for t in train)
        obs = point_s[held] / np.where(point_n[held] > 0, point_n[held], np.nan)
        bp = boot_s[:, ti].sum(axis=1) / boot_n[:, ti].sum(axis=1)
        bo = boot_s[:, hi] / np.where(boot_n[:, hi] > 0, boot_n[:, hi], np.nan)
        sd = np.nanstd(bo - bp, axis=0, ddof=1)
        z = (obs - pred) / sd
        n = point_n[held]
        w = n / n.sum()
        ok = ~np.isnan(obs)
        zero = np.arange(N) % N_COUNTS == 0   # the 0-0 row is RE24
        summary[f"{held}_from_{'_'.join(map(str, train))}"] = {
            "cells": int(ok.sum()), "cells_over_2_se": int((np.abs(z[ok]) > 2).sum()),
            "expected_by_chance": round(0.05 * ok.sum(), 1), "largest_abs_z": round(float(np.nanmax(np.abs(z))), 2),
            "pitch_weighted_mean_gap_runs": round(float(np.nansum((obs - pred) * w)), 4),
            "pitch_weighted_mean_abs_gap_runs": round(float(np.nansum(np.abs(obs - pred) * w)), 4),
            "weighted_slope_observed_on_predicted": round(float(np.polyfit(pred[ok], obs[ok], 1, w=np.sqrt(n[ok]))[0]), 3),
            "re24_row_cells_over_2_se": int((np.abs(z[zero]) > 2).sum())}
        for c in range(N):
            state, count = cell_label(c)
            cells.append({"held_out": held, "base_out": state, "count": count, "pitches": int(n[c]),
                          "predicted": round(float(pred[c]), 4), "observed": round(float(obs[c]), 4) if ok[c] else None,
                          "z": round(float(z[c]), 2) if ok[c] else None})
        # Calibration by predicted run expectancy: 8 equal-sized bands of pitches.
        order = np.argsort(pred)
        cum = np.cumsum(n[order]) / n.sum()
        band = np.minimum((cum * 8).astype(int), 7)
        for b in range(8):
            idx = order[band == b]
            if len(idx) and n[idx].sum():
                bins.append({"held_out": held, "band": b + 1, "pitches": int(n[idx].sum()),
                             "mean_predicted": round(float((pred[idx] * n[idx]).sum() / n[idx].sum()), 3),
                             "mean_observed": round(float(np.nansum(obs[idx] * n[idx]) / n[idx].sum()), 3)})
    out["check_1_out_of_sample"] = {"folds": summary, "calibration_bands_2026": [x for x in bins if x["held_out"] == CHECK_SEASON]}

    # Do the pooled table's wrong-way comparisons repeat in other seasons?
    pairs = monotonic_pairs()
    pooled = sum(point_s[t] for t in BUILD) / sum(point_n[t] for t in BUILD)
    flagged = wrong_way(pooled, pairs)
    states = {a // N_COUNTS for (a, _, _), f in zip(pairs, flagged) if f}
    same_states = np.array([a // N_COUNTS in states for a, _, _ in pairs]) & ~flagged
    repeat = {}
    for s in ALL:
        table = point_s[s] / np.where(point_n[s] > 0, point_n[s], np.nan)
        ww = np.array([sign * (table[b] - table[a]) < 0 if not (np.isnan(table[a]) or np.isnan(table[b])) else False
                       for a, b, sign in pairs])
        repeat[s] = {"pooled_wrong_way_also_wrong_here": int(ww[flagged].sum()), "of": int(flagged.sum()),
                     "rate": round(float(ww[flagged].mean()), 3),
                     "rate_for_other_comparisons_in_the_same_states": round(float(ww[same_states].mean()), 3),
                     "rate_for_all_other_comparisons": round(float(ww[~flagged].mean()), 3)}
    out["check_1_wrong_way_repeat"] = {
        "note": "2026 is the clean test: it played no part in choosing which comparisons were flagged.",
        "by_season": repeat}
    return pd.DataFrame(cells), pairs


def check_2(pa: pd.DataFrame, out: dict) -> None:
    """Statcast's scores vs. official runs, and runs by the count before the pitch."""
    rows, by_count = [], {}
    for season in ALL:
        df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season),
                             columns=PA_KEY + ["game_type", "pitch_number", "inning", "inning_topbot", "balls", "strikes",
                                               "bat_score", "post_bat_score", "post_home_score", "post_away_score"])
        df = df[df["game_type"].isin(config.REGULAR_SEASON_TYPES)].sort_values(PA_KEY + ["pitch_number"], ignore_index=True)
        g = df.groupby("game_pk")
        final = int((g["post_home_score"].max() + g["post_away_score"].max()).sum())
        on_pitch = df["post_bat_score"] - df["bat_score"]
        same = (df[HALF_INNING].shift(-1) == df[HALF_INNING]).all(axis=1)
        between = (df["bat_score"].shift(-1) - df["post_bat_score"]).where(same, 0)
        count_runs = on_pitch.groupby([df["balls"], df["strikes"]]).sum()
        credited = int(pa.loc[(pa["season"] == season) & (pa["group"] == "regular"), "runs_in_pa"].sum())
        rows.append({"season": season, "official_runs": config.OFFICIAL_RUNS[season], "statcast_final_scores": final,
                     "diff": final - config.OFFICIAL_RUNS[season], "runs_on_pitches": int(on_pitch.sum()),
                     "runs_between_pitches": int(between.sum()), "pitches_plus_between": int(on_pitch.sum() + between.sum()),
                     "credited_to_a_pa": credited, "not_credited_to_a_pa": final - credited})
        by_count[season] = {f"{int(b)}-{int(s)}": int(v) for (b, s), v in count_runs.items()}
    totals = pd.DataFrame(rows)
    totals.to_csv(config.PHASE1_RESULTS_DIR / "run_totals.csv", index=False)
    combined = pd.DataFrame(by_count).fillna(0).astype(int)
    combined.rename_axis("count").reset_index().to_csv(config.PHASE1_RESULTS_DIR / "runs_by_count.csv", index=False)
    all_runs = combined.sum(axis=1)
    out["check_2_run_totals"] = {"by_season": rows,
                                 "share_of_runs_by_count_before_pitch": (all_runs / all_runs.sum()).round(4).to_dict(),
                                 "note": "Official sources don't publish runs by count, so that split only adds up internally."}


def check_4(pa: pd.DataFrame, p8: pd.DataFrame, data: dict, rng: np.random.Generator, out: dict) -> None:
    """RE288 by pitcher role, and how much of the post-homer bump is who is on the field."""
    b = p8[p8["season"].isin(BUILD) & p8["is_pa"]].copy()
    first_pitcher = p8.sort_values(PA_KEY + ["pitch_number"]).groupby(["game_pk", "inning_topbot"])["pitcher"].first().rename("first_pitcher")
    b = b.join(first_pitcher, on=["game_pk", "inning_topbot"])
    b["role"] = np.where(b["pitcher"] == b["first_pitcher"], "first_pitcher", "reliever")
    legal = b["balls"].between(0, config.MAX_BALLS) & b["strikes"].between(0, config.MAX_STRIKES)
    b = b[legal]
    cell = pitch_cell(b)
    y = b["runs_to_end_of_half"].astype(float).to_numpy()
    half = b.groupby(HALF_INNING, sort=False).ngroup().to_numpy()
    is_first = (b["role"] == "first_pitcher").to_numpy()
    n_half = int(half.max()) + 1
    # A half-inning can have both roles, so resample half-innings and split afterward.
    gap_boot = np.zeros((REPS, N))
    for r in range(REPS):
        w = rng.poisson(1.0, n_half).astype(float)[half]
        s1, n1 = sums(cell[is_first], y[is_first], w[is_first])
        s2, n2 = sums(cell[~is_first], y[~is_first], w[~is_first])
        gap_boot[r] = s2 / np.where(n2 > 0, n2, np.nan) - s1 / np.where(n1 > 0, n1, np.nan)
    s1, n1 = sums(cell[is_first], y[is_first])
    s2, n2 = sums(cell[~is_first], y[~is_first])
    re1, re2 = s1 / np.where(n1 > 0, n1, np.nan), s2 / np.where(n2 > 0, n2, np.nan)
    gap = re2 - re1
    sd = np.nanstd(gap_boot, axis=0, ddof=1)
    z = gap / sd
    t = pd.DataFrame({"base_out": [cell_label(c)[0] for c in range(N)], "count": [cell_label(c)[1] for c in range(N)],
                      "first_pitcher": re1, "n_first_pitcher": n1.astype(int), "reliever": re2, "n_reliever": n2.astype(int),
                      "reliever_minus_first": gap, "se": sd, "z": z}).round(3)
    t.to_csv(config.PHASE1_RESULTS_DIR / "re288_by_pitcher_role.csv", index=False)
    w = (n1 + n2) / (n1 + n2).sum()
    zero = np.arange(N) % N_COUNTS == 0
    roll = pd.DataFrame({"base_out": BASE_OUT_STATES, "first_pitcher": re1[zero], "reliever": re2[zero],
                         "gap": gap[zero], "se": sd[zero], "z": z[zero],
                         "share_of_pas_vs_reliever": n2[zero] / (n1[zero] + n2[zero])}).round(3)
    role = {"share_of_pitches_to_first_pitcher": round(float(is_first.mean()), 3),
            "pitch_weighted_mean_gap_reliever_minus_first_runs": round(float(np.nansum(gap * w)), 4),
            "cells_over_2_se": int((np.abs(z) > 2).sum()), "expected_by_chance": round(0.05 * N, 1),
            "largest_abs_z": round(float(np.nanmax(np.abs(z))), 2), "re24_row_by_role": roll.to_dict("records"),
            "note": "An opener counts as the first pitcher. Later innings mix in lineup position and score, so this isn't a clean effect of the role."}

    # Why do later visits to bases-empty, 0-outs score more? What selection would predict vs. what happened.
    a = pa[pa["season"].isin(BUILD) & (pa["group"] == "regular") & (pa["inning"] <= config.RE_TABLE_MAX_INNING)].copy()
    a["is_first"] = a.groupby(HALF_INNING)["at_bat_number"].transform("min") == a["at_bat_number"]
    a["half_id"] = a.groupby(HALF_INNING, sort=False).ngroup()
    e = a[a["base_out"] == "___ 0"].copy()
    e["y"] = e["runs_to_end_of_half"].astype(float)
    firsts, later = e[e["is_first"]], e[~e["is_first"]].copy()
    mu = float(firsts["y"].mean())

    # Each baseline is the mean among first PAs of OTHER half-innings: a homer that started this
    # half-inning must not count toward what this half-inning is compared with.
    def baseline(keys: list) -> pd.Series:
        g = firsts.groupby(keys)["y"].agg(["sum", "count"])
        j = later[keys].join(g, on=keys)
        same = later[["half_id"]].merge(firsts[["half_id", "y"] + keys], on="half_id", how="left", suffixes=("", "_first"))
        own = same["y"].fillna(0).to_numpy()
        match = np.all([same[f"{k}"].to_numpy() == later[k].to_numpy() for k in keys], axis=0)
        s = j["sum"].fillna(0).to_numpy() - np.where(match, own, 0)
        c = j["count"].fillna(0).to_numpy() - np.where(match, 1, 0)
        return pd.Series(np.where(c > 0, s / np.where(c > 0, c, 1), mu), index=later.index)

    later["b_pitcher"] = baseline(["pitcher", "season"])
    later["b_team"] = baseline(["batting_team", "season"])
    later["b_slot"] = baseline(["lineup_slot"])
    later["expected"] = mu + (later["b_pitcher"] - mu) + (later["b_team"] - mu) + (later["b_slot"] - mu)
    d = later["y"] - later["expected"]
    d_half = d.groupby(later["half_id"]).sum()
    se_excess = float(np.sqrt(((d_half - d.mean() * later.groupby("half_id").size()) ** 2).sum()) / len(later))
    obs = float(later["y"].mean())
    role["after_a_leadoff_homer"] = {
        "first_pa_mean_runs": round(mu, 4), "later_visits": int(len(later)), "later_visit_mean_runs": round(obs, 4),
        "gap": round(obs - mu, 4),
        "predicted_from_pitcher_season": round(float(later["b_pitcher"].mean()), 4),
        "predicted_from_batting_team_season": round(float(later["b_team"].mean()), 4),
        "predicted_from_lineup_slot": round(float(later["b_slot"].mean()), 4),
        "predicted_from_all_three": round(float(later["expected"].mean()), 4),
        "left_unexplained_runs": round(float(d.mean()), 4), "se_of_unexplained": round(se_excess, 4),
        "z_unexplained": round(float(d.mean() / se_excess), 2)}
    out["check_4_carry_over"] = role
    print("check 4 done", flush=True)


def check_5_and_chain(data: dict, trans: dict, pairs: list, rng: np.random.Generator, out: dict) -> None:
    """Pitch-level Bellman residuals of the empirical table, and the Markov-chain RE288."""
    t = pd.concat([trans[s] for s in BUILD], ignore_index=True)
    offset, parts = 0, []
    for s in BUILD:
        parts.append(trans[s]["half"].to_numpy() + offset)
        offset = parts[-1].max() + 1
    th, tf, tt, tr = np.concatenate(parts), t["from_cell"].to_numpy(), t["to_cell"].to_numpy(), t["runs"].to_numpy()
    tp = t["is_pa"].to_numpy()
    cell = np.concatenate([data[s]["cell"] for s in BUILD])
    y = np.concatenate([data[s]["y"] for s in BUILD])
    offset, hp = 0, []
    for s in BUILD:
        hp.append(data[s]["half"] + offset)
        offset = hp[-1].max() + 1
    half = np.concatenate(hp)
    n_half = int(max(half.max(), th.max())) + 1

    s0, n0 = sums(cell, y)
    emp = s0 / np.where(n0 > 0, n0, np.nan)
    chain = markov_re(tf, tt, tr, n_states=N)

    def residual(table: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        v = np.append(table, 0.0)
        td = v[tt[tp]] + tr[tp] - v[tf[tp]]
        ww = np.ones(tp.sum()) if w is None else w[tp]
        return np.bincount(tf[tp], weights=ww * td, minlength=N) / np.bincount(tf[tp], weights=ww, minlength=N)

    res = residual(emp)
    boot_emp, boot_chain, boot_res = np.zeros((REPS, N)), np.zeros((REPS, N)), np.zeros((REPS, N))
    for r in range(REPS):
        w = rng.poisson(1.0, n_half).astype(float)
        se, ne = sums(cell, y, w[half])
        boot_emp[r] = se / ne
        boot_chain[r] = markov_re(tf, tt, tr, w[th], n_states=N)
        boot_res[r] = residual(boot_emp[r], w[th])
        if (r + 1) % 100 == 0:
            print(f"  chain bootstrap {r + 1}/{REPS}", flush=True)
    sd_res = boot_res.std(axis=0, ddof=1)
    z = res / sd_res
    se_emp, se_chain = boot_emp.std(axis=0, ddof=1), boot_chain.std(axis=0, ddof=1)
    w = n0 / n0.sum()
    t5 = pd.DataFrame({"base_out": [cell_label(c)[0] for c in range(N)], "count": [cell_label(c)[1] for c in range(N)],
                       "pitches": n0.astype(int), "re288": emp, "mean_residual": res, "se": sd_res, "z": z}).round(4)
    t5.to_csv(config.PHASE1_RESULTS_DIR / "re288_bellman.csv", index=False)
    by_count = t5.assign(w=w, wr=res * w).groupby("count").agg(pitches=("pitches", "sum"), wr=("wr", "sum"), w=("w", "sum"))
    by_count_res = (by_count["wr"] / by_count["w"]).round(4)
    worst = t5.reindex(t5["z"].abs().sort_values(ascending=False).index).head(10)
    out["check_5_bellman"] = {
        "cells": N, "cells_over_2_se": int((np.abs(z) > 2).sum()), "expected_by_chance": round(0.05 * N, 1),
        "cells_over_3_se": int((np.abs(z) > 3).sum()), "largest_abs_z": round(float(np.abs(z).max()), 2),
        "pitch_weighted_mean_residual_runs": round(float((res * w).sum()), 5),
        "pitch_weighted_mean_abs_residual_runs": round(float((np.abs(res) * w).sum()), 4),
        "pitch_weighted_mean_residual_by_count": by_count_res.to_dict(),
        "largest": worst[["base_out", "count", "pitches", "re288", "mean_residual", "se", "z"]].to_dict("records")}

    # B3: the chain.
    ww_emp, ww_chain = wrong_way(emp, pairs), wrong_way(chain, pairs)
    diff = chain - emp
    t6 = pd.DataFrame({"base_out": [cell_label(c)[0] for c in range(N)], "count": [cell_label(c)[1] for c in range(N)],
                       "pitches": n0.astype(int), "empirical": emp, "se_empirical": se_emp,
                       "markov_chain": chain, "se_markov_chain": se_chain, "chain_minus_empirical": diff}).round(4)
    t6.to_csv(config.PHASE1_RESULTS_DIR / "re288_markov_chain.csv", index=False)
    matrix = pd.DataFrame(chain.reshape(len(BASE_OUT_STATES), N_COUNTS), index=BASE_OUT_STATES,
                          columns=[f"{b}-{s}" for b, s in COUNTS]).round(3)
    matrix.rename_axis("base_out").reset_index().to_csv(config.PHASE1_RESULTS_DIR / "re288_markov_chain_matrix.csv", index=False)
    wrong_chain = [{"state": cell_label(a)[0], "from": cell_label(a)[1], "to": cell_label(b)[1],
                    "re_from": round(float(chain[a]), 3), "re_to": round(float(chain[b]), 3),
                    "pitches_from": int(n0[a]), "pitches_to": int(n0[b])}
                   for (a, b, _), f in zip(pairs, ww_chain) if f]
    # RE24 implied by the chain's 0-0 row vs. the PA-level chain.
    keys = np.concatenate([data[s]["re24_from"] for s in BUILD])
    kt = np.concatenate([data[s]["re24_to"] for s in BUILD])
    kr = np.concatenate([data[s]["re24_runs"] for s in BUILD])
    chain24 = markov_re(keys, kt, kr)
    zero = np.arange(N) % N_COUNTS == 0
    out["b3_markov_chain_re288"] = {
        "what": "RE = r + P RE over 288 cells, with P and r from every pitch-to-pitch transition in 2023-2025, innings 1-8.",
        "mean_se_ratio_chain_to_empirical": round(float(np.nanmean(se_chain / se_emp)), 3),
        "se_ratio_smallest_50_cells": round(float(np.nanmean((se_chain / se_emp)[np.argsort(n0)[:50]])), 3),
        "pitch_weighted_mean_abs_chain_minus_empirical_runs": round(float((np.abs(diff) * w).sum()), 4),
        "largest_abs_chain_minus_empirical_runs": round(float(np.abs(diff).max()), 3),
        "state_count_of_largest": list(cell_label(int(np.abs(diff).argmax()))),
        "wrong_way_comparisons": {"empirical": int(ww_emp.sum()), "markov_chain": int(ww_chain.sum()), "of": len(pairs)},
        "chain_wrong_way_cells": wrong_chain,
        "max_abs_gap_0_0_row_vs_pa_level_chain_runs": round(float(np.abs(chain[zero] - chain24).max()), 4),
        "note": "The chain treats each cell as a fresh start, so anything hidden, such as a good hitter being the one who reached 3-0, is averaged away."}
    print("check 5 and chain done", flush=True)


def scoring(data: dict, trans: dict, out: dict) -> None:
    """Which table predicts held-out pitches better? Paired squared error, with half-inning errors."""
    res = {}
    folds = [(s, [t for t in BUILD if t != s]) for s in BUILD] + [(CHECK_SEASON, BUILD)]
    for held, train in folds:
        cell = np.concatenate([data[s]["cell"] for s in train])
        y = np.concatenate([data[s]["y"] for s in train])
        s0, n0 = sums(cell, y)
        emp = s0 / np.where(n0 > 0, n0, np.nan)
        emp = np.where(np.isnan(emp), np.nanmean(emp), emp)
        t = pd.concat([trans[s] for s in train], ignore_index=True)
        chain = markov_re(t["from_cell"].to_numpy(), t["to_cell"].to_numpy(), t["runs"].to_numpy(), n_states=N)
        hc, hy, hh = data[held]["cell"], data[held]["y"], data[held]["half"]
        d = (hy - emp[hc]) ** 2 - (hy - chain[hc]) ** 2
        by_half = np.bincount(hh, weights=d)
        size = np.bincount(hh).astype(float)
        mean = d.mean()
        se = float(np.sqrt(((by_half - mean * size) ** 2).sum()) / len(d))
        # RE24: same comparison at the PA level.
        f24 = np.concatenate([data[s]["re24_from"] for s in train])
        t24 = np.concatenate([data[s]["re24_to"] for s in train])
        r24 = np.concatenate([data[s]["re24_runs"] for s in train])
        chain24 = markov_re(f24, t24, r24)
        pc, py, ph = data[held]["pa_cell"], data[held]["pa_y"], data[held]["pa_half"]
        tc, ty = np.concatenate([data[s]["pa_cell"] for s in train]), np.concatenate([data[s]["pa_y"] for s in train])
        emp24 = np.bincount(tc, weights=ty, minlength=24) / np.bincount(tc, minlength=24)
        d24 = (py - emp24[pc]) ** 2 - (py - chain24[pc]) ** 2
        bh24 = np.bincount(ph, weights=d24)
        sz24 = np.bincount(ph).astype(float)
        se24 = float(np.sqrt(((bh24 - d24.mean() * sz24) ** 2).sum()) / len(d24))
        res[held] = {"re288_chain_better_by_runs_squared_per_pitch": round(float(mean), 6), "se": round(se, 6),
                     "z": round(float(mean / se), 2),
                     "re24_chain_better_by_runs_squared_per_pa": round(float(d24.mean()), 6), "se_re24": round(se24, 6),
                     "z_re24": round(float(d24.mean() / se24), 2)}
    out["b3_out_of_sample_scoring"] = {"note": "Positive means the Markov chain predicted the held-out season's runs better.", "by_held_out_season": res}


def main() -> None:
    pa = pd.read_parquet(config.PA_TABLE_FILE)
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    out = {"reps": REPS, "seed": SEED}

    p = load_build_pitches(pa, seasons=ALL, extra_cols=["pitcher"])
    p8 = p[p["inning"] <= config.RE_TABLE_MAX_INNING].reset_index(drop=True)
    data, trans = {}, {}
    pa8 = pa[(pa["group"] == "regular") & (pa["inning"] <= config.RE_TABLE_MAX_INNING)]
    index = {s: i for i, s in enumerate(BASE_OUT_STATES)}
    for s in ALL:
        ps = p8[p8["season"] == s].reset_index(drop=True)
        legal = ps["balls"].between(0, config.MAX_BALLS) & ps["strikes"].between(0, config.MAX_STRIKES)
        b = ps[ps["is_pa"] & legal]
        trans[s] = pitch_transitions(ps)
        k = half_inning_transitions(ps)
        a = pa8[pa8["season"] == s]
        data[s] = {"cell": pitch_cell(b), "y": b["runs_to_end_of_half"].astype(float).to_numpy(),
                   "half": b.groupby(HALF_INNING, sort=False).ngroup().to_numpy(),
                   "re24_from": k["from_state"].to_numpy(), "re24_to": k["to_state"].to_numpy(), "re24_runs": k["runs"].to_numpy(),
                   "pa_cell": a["base_out"].map(index).to_numpy(), "pa_y": a["runs_to_end_of_half"].astype(float).to_numpy(),
                   "pa_half": a.groupby(HALF_INNING, sort=False).ngroup().to_numpy()}
    print("loaded", {s: len(d["y"]) for s, d in data.items()}, flush=True)

    # Resampled sums per season, in one go, so every fold can reuse them.
    boot_s = np.zeros((REPS, len(ALL), N))
    boot_n = np.zeros((REPS, len(ALL), N))
    for r in range(REPS):
        for i, s in enumerate(ALL):
            d = data[s]
            w = rng.poisson(1.0, int(d["half"].max()) + 1).astype(float)[d["half"]]
            boot_s[r, i], boot_n[r, i] = sums(d["cell"], d["y"], w)
    print("season bootstrap done", flush=True)

    cells, pairs = check_1(data, boot_s, boot_n, out)
    cells.to_csv(config.PHASE1_RESULTS_DIR / "re288_loso_cells.csv", index=False)
    check_2(pa, out)
    print("checks 1, 2 done", flush=True)
    check_4(pa, p8, data, rng, out)
    check_5_and_chain(data, trans, pairs, rng, out)
    scoring(data, trans, out)
    (config.PHASE1_RESULTS_DIR / "re288_checks.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
