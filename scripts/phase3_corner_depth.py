"""Phase 3 follow-up (Thomas, 2026-12-02, D235-D236): first- and third-base depth, and whether depth predicts P(safe).

Depth = distance in feet from home plate to the fielder's start point (Savant batter-positioning page, 2023-26 pull).
Savant's points have no game or date, so they are matched to PAs only as averages: one cell = season x batter x bat side x
runner group (empty / first only / other). The model is linear in the PA's as-of features, so the cell's average depth is the
same linear function of the cell's average features; the fit recovers the PA-level coefficients (weights = points in the cell,
errors clustered by batter).

1. DEPTH FIT. Controls: bat side x runner group, share of PAs labeled Strategic, runner on third, outs. Then speed and xwOBA,
   then the bunt rate b_f (last 300 PAs), then the safe rate on earlier fair bunts (as-of, measured from the league rate for the
   same situation, shrunk by n / (n + k); history starts in 2023). Form of b_f (linear or square root, one slope or one per
   runner group) chosen by fitting 2023-24 and scoring 2025. Final fit 2023-25, scored on 2026.
2. P(SAFE) TEST. Logits on fair bunts (sacrifices and bunts for a hit) and on grounders toward the corner, with and without
   depth, controls: speed, Strategic, bat side, runner group, runner on third, outs, bunt situation,
   season. Three versions of depth:
     predicted  from fit 1 (what the MDP could use)
     prior      the hitter's measured depth LAST season relative to the controls-only fit, shrunk (real data, as-of; 2024-26)
     same       the same for the SAME season (descriptive: includes later games)
   Coefficients are per 10 ft deeper. Out of sample: log loss on 2026 of models fitted on 2023-25 (season terms left out), with a
   batter bootstrap. Associations, not causal effects. Nothing here changes the MDP.
Writes results/phase3/corner_depth.json and corner_depth_hitters_2026.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.genmod import families as sm_families  # direct imports: statsmodels.api's tsa is blocked (D223)
from statsmodels.genmod.generalized_linear_model import GLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402

FIT, TEST = list(config.SIM_FIT_SEASONS), config.MDP_SEASON
CORNERS = {"3b": "5", "1b": "3"}
CELL = ["season", "batter", "stand", "g"]
EV_SLOW = 60                                # mph, the cutoff behind the 0.189 speed slope (D236)
SPEED0, XWOBA0 = 27.0, 0.320                # centers only; they move the intercept, not the slopes
BOOT, SEED = 2000, 0
SITUATION = ("on3", "outs1", "outs2")      # predicted depth depends on these, so the P(safe) test must control for them
FORMS = {"linear": ("b_f", False), "sqrt": ("sqrt_b_f", False), "linear x runners": ("b_f", True), "sqrt x runners": ("sqrt_b_f", True)}


def fit_glm(y, x: pd.DataFrame, groups, family, weights=None):
    return GLM(np.asarray(y, float), x.to_numpy(float), family=family, var_weights=weights).fit(
        cov_type="cluster", cov_kwds={"groups": np.asarray(groups)})


def moment_k(d: pd.DataFrame, value: str, group) -> float:
    """Shrinkage constant: within-batter variance over between-batter variance (method of moments, one-way layout)."""
    s = d.groupby(group)[value].agg(["size", "mean", "var"]).query("size > 1")
    within = ((s["size"] - 1) * s["var"]).sum() / (s["size"] - 1).sum()
    n, m = s["size"], np.average(s["mean"], weights=s["size"])
    n0 = (n.sum() - (n ** 2).sum() / n.sum()) / (len(s) - 1)
    between = ((n * (s["mean"] - m) ** 2).sum() / (len(s) - 1) - within) / n0
    return float(within / between) if between > 0 else np.inf


def load_pas() -> tuple[pd.DataFrame, dict]:
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=PA_KEY + ["season", "group", "batter", "stand", "bases", "outs", "alignment"])
    pa = pa[(pa["group"] == "regular") & pa["season"].isin(FIT + [TEST])].drop(columns="group")
    pa = pa.merge(pd.read_parquet(config.DERIVED_DIR / "batter_features.parquet", columns=PA_KEY + ["speed", "xwoba"]), on=PA_KEY)
    pa = pa.merge(pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + [f"bw_{config.TEST1_RESPONSE_BELIEF_WINDOW}"])
                  .rename(columns={f"bw_{config.TEST1_RESPONSE_BELIEF_WINDOW}": "b_f"}), on=PA_KEY)
    pa = pa.merge(pd.read_parquet(config.BUNT_HISTORY_FILE, columns=PA_KEY + ["seq"]), on=PA_KEY)
    b = pd.read_parquet(config.DERIVED_DIR / "test2_bunts.parquet", columns=PA_KEY + ["season", "batter", "situation", "safe"])
    rate = b[b["season"].isin(FIT)].groupby("situation")["safe"].mean()
    b["excess"] = b["safe"] - b["situation"].map(rate)
    k = moment_k(b[b["season"].isin(FIT)], "excess", "batter")
    pa = pa.merge(b[PA_KEY + ["excess"]], on=PA_KEY, how="left").sort_values(["batter", "seq"])
    fair = pa["excess"].notna().astype(float)
    e = pa["excess"].fillna(0.0)
    pa["n_before"] = fair.groupby(pa["batter"]).cumsum() - fair          # strictly earlier PAs only (D054)
    pa["safe_x"] = (e.groupby(pa["batter"]).cumsum() - e) / (pa["n_before"] + k) if np.isfinite(k) else 0.0
    info = dict(league_safe_by_situation=rate.to_dict(), shrink_k=k, share_pas_with_an_earlier_fair_bunt=float((pa["n_before"] > 0).mean()))
    pa["g"] = np.select([pa["bases"] == "___", pa["bases"] == "1__"], ["0", "1"], "27")
    pa["sqrt_b_f"] = np.sqrt(pa["b_f"])
    pa["strategic"] = (pa["alignment"] == "Strategic").astype(float)
    pa["on3"] = pa["bases"].str[2].eq("3").astype(float)
    pa["on3_lt2"] = pa["on3"] * (pa["outs"] < 2)
    pa["outs1"], pa["outs2"] = (pa["outs"] == 1).astype(float), (pa["outs"] == 2).astype(float)
    return pa.dropna(subset=["speed", "xwoba", "b_f", "alignment"]), info


FEATURES = ["speed", "xwoba", "b_f", "sqrt_b_f", "safe_x", "strategic", "on3", "on3_lt2", "outs1", "outs2"]


def design(d: pd.DataFrame, level: int, form: str) -> pd.DataFrame:
    """Depth design. level 0 = controls; 1 = + speed, xwOBA; 2 = + bunt rate; 3 = + safe rate on earlier bunts."""
    x = {f"{s}{g}": ((d["stand"] == s) & (d["g"] == g)).astype(float) for s in "LR" for g in ("0", "1", "27")}
    for c in ("strategic", "on3", "on3_lt2", "outs1", "outs2"):
        x[c] = d[c]
    if level >= 1:
        x["speed"], x["xwoba"] = d["speed"] - SPEED0, d["xwoba"] - XWOBA0
    if level >= 2:
        col, by_g = FORMS[form]
        if by_g:
            x.update({f"{col}|{g}": d[col] * (d["g"] == g) for g in ("0", "1", "27")})
        else:
            x[col] = d[col]
    if level >= 3:
        x["safe_x"] = d["safe_x"]
    return pd.DataFrame(x, index=d.index).astype(float)


def r2(y, p, w) -> float:
    return float(1 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))


def depth_fits(cells: pd.DataFrame, corner: str) -> tuple[dict, dict]:
    c = cells.dropna(subset=[f"depth_{corner}"])
    gauss = sm_families.Gaussian()

    def run(train, test, level, form):
        tr, te = c[c["season"].isin(train)], c[c["season"].isin(test)]
        m = fit_glm(tr[f"depth_{corner}"], design(tr, level, form), tr["batter"], gauss, tr["points"].to_numpy(float))
        return m, r2(te[f"depth_{corner}"], design(te, level, form).to_numpy() @ m.params, te["points"])

    sel = {f: run(FIT[:-1], FIT[-1:], 3, f)[1] for f in FORMS}
    form = max(sel, key=sel.get)
    out, models = dict(form_r2_2025=sel, form=form, levels=[]), {}
    for level, name in enumerate(("controls", "+ speed, xwOBA", "+ bunt rate", "+ bunt safe rate")):
        m, test_r2 = run(FIT, [TEST], level, form)
        x = design(c.head(1), level, form).columns
        models[level] = m.params
        out["levels"].append(dict(model=name, r2_2026=test_r2, coefs={n: dict(coef=float(b), se=float(s), p=float(p))
                                  for n, b, s, p in zip(x, m.params, m.bse, m.pvalues) if n[:2] not in ("L0", "L1", "L2", "R0", "R1", "R2")}))
    m26, _ = run([TEST], [TEST], 3, form)            # same model refitted on 2026 alone: do the slopes hold?
    out["refit_2026"] = {n: dict(coef=float(b), se=float(s)) for n, b, s in zip(design(c.head(1), 3, form).columns, m26.params, m26.bse)
                         if n.startswith(("speed", "xwoba", "b_f", "sqrt", "safe_x"))}
    return out, dict(form=form, models=models)


def logloss(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def safe_test(d: pd.DataFrame, depth_cols: list[str], bunts: bool) -> dict:
    """Logit of safe on controls, with and without depth_cols (feet, entered per 10 ft)."""
    d = d.dropna(subset=depth_cols)

    def x_of(t, depth, seasons):
        x = {"const": np.ones(len(t)), "speed": t["speed"] - SPEED0, "strategic": t["strategic"], "left": (t["stand"] == "L"),
             "g1": t["g"] == "1", "g27": t["g"] == "27", **{c: t[c] for c in SITUATION}}
        if bunts and d["situation"].nunique() > 1:
            x["for_hit"] = t["situation"] == "bunt_for_hit"
        for s in seasons[1:]:
            x[f"s{s}"] = t["season"] == s
        for c in depth_cols if depth else []:
            x[c] = t[c] / 10
        x = pd.DataFrame(x, index=t.index).astype(float)
        return x

    binom, out = sm_families.Binomial(), {}
    tr, te = d[d["season"].isin(FIT)], d[d["season"] == TEST]
    for period, t in (("2023-25", tr), ("2026", te)):
        x = x_of(t, True, sorted(t["season"].unique()))
        x = x.loc[:, (x != 0).any()]                  # e.g. no bases-empty sacrifices
        if "g1" in x and "g27" in x and (x["g1"] + x["g27"] == 1).all():
            x = x.drop(columns="g27")
        m = fit_glm(t["safe"], x, t["batter"], binom)
        i = list(x.columns)
        out[period] = dict(n=len(t), batters=int(t["batter"].nunique()), safe=float(t["safe"].mean()),
                           **{c: dict(coef=float(m.params[i.index(c)]), se=float(m.bse[i.index(c)]), p=float(m.pvalues[i.index(c)])) for c in ["speed"] + depth_cols})
    loss = {}
    for depth in (False, True):
        x = x_of(tr, depth, [0])
        keep = [c for c in x if (x[c] != 0).any()]
        if "g1" in keep and "g27" in keep and (x["g1"] + x["g27"] == 1).all():
            keep.remove("g27")
        m = fit_glm(tr["safe"], x[keep], tr["batter"], binom)
        p = 1 / (1 + np.exp(-(x_of(te, depth, [0])[keep].to_numpy() @ m.params)))
        loss[depth] = logloss(te["safe"].to_numpy(float), p)
    gain = pd.DataFrame(dict(b=te["batter"].to_numpy(), g=loss[False] - loss[True])).groupby("b")["g"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(SEED)
    ix = rng.integers(0, len(gain), (BOOT, len(gain)))
    bs = gain[ix, 0].sum(1) / gain[ix, 1].sum(1)
    out["test_2026"] = dict(logloss_without=float(loss[False].mean()), logloss_with=float(loss[True].mean()),
                            gain=float(gain[:, 0].sum() / gain[:, 1].sum()), gain_ci=[float(v) for v in np.percentile(bs, [2.5, 97.5])])
    return out


def main() -> None:
    pa, info = load_pas()
    pos = pd.concat([pd.read_parquet(config.DATA_DIR / f"savant_fielder_positions_{y}.parquet") for y in FIT + [TEST]])
    pos = pos[pos["pos_id"].isin(CORNERS.values())].rename(columns={"bat_side": "stand", "group_runners_on_cd": "g"})
    pos["depth"] = np.hypot(pos["start_pos_x"].astype(float), pos["start_pos_y"].astype(float))
    cells = pa.groupby(CELL)[FEATURES].mean().join(pa.groupby(CELL).size().rename("pas"))
    for corner, pid in CORNERS.items():
        a = pos[pos["pos_id"] == pid].groupby(CELL)["depth"].agg(["mean", "size"])
        a.index = a.index.set_levels([a.index.levels[0].astype("int64"), a.index.levels[1].astype("int64"), *a.index.levels[2:]])
        cells = cells.join(a.rename(columns={"mean": f"depth_{corner}", "size": "points"})[[f"depth_{corner}"] + (["points"] if corner == "3b" else [])])
    cells = cells.reset_index()
    info.update(cells=len(cells), cells_without_points=int(cells["points"].isna().sum()), points_matched=float(cells["points"].sum() / (len(pos) / 2)))
    cells = cells.dropna(subset=["points"])
    out, pieces = dict(decision="D237", info=info, depth={}), {}
    for corner in CORNERS:
        out["depth"][corner], pieces[corner] = depth_fits(cells, corner)

    # depth versions for the P(safe) test
    for corner, pc in pieces.items():
        pa[f"pred_{corner}"] = design(pa, 3, pc["form"]).to_numpy() @ pc["models"][3]
        cells[f"res_{corner}"] = cells[f"depth_{corner}"] - design(cells, 0, pc["form"]).to_numpy() @ pc["models"][0]
        t = cells.assign(wr=cells[f"res_{corner}"] * cells["points"]).groupby(["season", "batter"])[["wr", "points"]].sum()
        within = float((pos[pos["pos_id"] == CORNERS[corner]].groupby(CELL)["depth"].var() * cells.set_index(CELL)["points"]).sum() / cells["points"].sum())
        raw = t["wr"] / t["points"]
        big = t["points"] >= 100
        k = within / max(raw[big].var() - (within / t["points"][big]).mean(), 1e-9)
        s = (t["wr"] / (t["points"] + k)).rename(f"same_{corner}").reset_index()
        pr = s.assign(season=s["season"] + 1).rename(columns={f"same_{corner}": f"prior_{corner}"})
        pa = pa.merge(s, on=["season", "batter"], how="left").merge(pr, on=["season", "batter"], how="left")
        j = s.merge(pr, on=["season", "batter"]).merge(t["points"].reset_index(), on=["season", "batter"]).query("points >= 100")
        out["depth"][corner].update(shrink_k_points=k, sd_between_hitters_ft=float(raw[big].std()),
                                    year_to_year_corr=float(j[f"same_{corner}"].corr(j[f"prior_{corner}"])))
    keep = PA_KEY + ["g", *SITUATION] + [f"{v}_{c}" for v in ("pred", "prior", "same") for c in CORNERS]
    ev = pd.concat([pd.read_parquet(config.DATA_DIR / f"statcast_{y}.parquet", columns=PA_KEY + ["pitch_number", "launch_speed"]) for y in FIT + [TEST]])
    b = pd.read_parquet(config.DERIVED_DIR / "test2_bunts.parquet").dropna(subset=["speed", "alignment"]).merge(pa[keep], on=PA_KEY)
    g = pd.read_parquet(config.DERIVED_DIR / "test2_grounders.parquet").dropna(subset=["speed", "alignment"]).merge(pa[keep], on=PA_KEY)
    g = g.merge(ev, on=PA_KEY + ["pitch_number"], how="left").dropna(subset=["launch_speed"])
    slow = g["launch_speed"] < EV_SLOW
    sets = {"bunts: for a hit + sacrifice": (b[b["situation"].isin(["bunt_for_hit", "sacrifice"])], ["3b", "1b"], True),
            "bunts for a hit": (b[b["situation"] == "bunt_for_hit"], ["3b", "1b"], True),
            "sacrifices": (b[b["situation"] == "sacrifice"], ["3b", "1b"], True),
            "slow grounders, 3b lane": (g[slow & (g["lane"] == "3b")], ["3b"], False),
            "slow grounders, 1b lane": (g[slow & (g["lane"] == "1b")], ["1b"], False),
            "all grounders, 3b lane": (g[g["lane"] == "3b"], ["3b"], False),
            "all grounders, 1b lane": (g[g["lane"] == "1b"], ["1b"], False)}
    out["p_safe"] = {v: {n: safe_test(d, [f"{v}_{c}" for c in cs], is_b) for n, (d, cs, is_b) in sets.items()} for v in ("pred", "prior", "same")}
    (config.PHASE3_RESULTS_DIR / "corner_depth.json").write_text(json.dumps(jsonable(out), indent=1))

    # face check: the hitters who bunt most in 2026, bases empty
    # GitHub copy: the names come from an older model version's hitter file (midpoint_safe), which a fresh rebuild does not
    # make. The check is only printed and saved, nothing reads it, so it is skipped when that file is missing.
    face = config.MDP_HITTERS_FILE["midpoint_safe"].exists()
    if face:
        names = pd.read_parquet(config.MDP_HITTERS_FILE["midpoint_safe"], columns=["batter", "name", "pas_2026", "bunt_attempt_rate_2026"])
        e = cells[(cells["season"] == TEST) & (cells["g"] == "0")].copy()
        for corner, pc in pieces.items():
            e[f"pred_{corner}"] = design(e, 3, pc["form"]).to_numpy() @ pc["models"][3]
        cols = ["speed", "b_f"] + [f"{v}_{c}" for c in CORNERS for v in ("depth", "pred")]
        e = e.groupby("batter").apply(lambda t: pd.Series({c: np.average(t[c], weights=t["points"]) for c in cols}), include_groups=False).reset_index()
        e = names.merge(e, on="batter").sort_values("bunt_attempt_rate_2026", ascending=False)
        e.to_csv(config.PHASE3_RESULTS_DIR / "corner_depth_hitters_2026.csv", index=False)

    pd.set_option("display.width", 220)
    print(json.dumps(jsonable(info)))
    for corner, d in out["depth"].items():
        print(f"\n== {corner} depth: form {d['form']}", {k: round(v, 4) for k, v in d["form_r2_2025"].items()},
              f"hitter SD {d['sd_between_hitters_ft']:.1f} ft, year-to-year r {d['year_to_year_corr']:.2f}, k {d['shrink_k_points']:.1f}")
        for lv in d["levels"]:
            print(f"{lv['model']:18s} R2 2026 {lv['r2_2026']:.4f} ", {n: f"{v['coef']:.2f} ({v['se']:.2f})" for n, v in lv["coefs"].items()})
        print("refit on 2026", {n: f"{v['coef']:.2f} ({v['se']:.2f})" for n, v in d["refit_2026"].items()})
    rows = [dict(depth=v, data=n, n25=r["2023-25"]["n"], n26=r["2026"]["n"],
                 **{f"{c[-2:]}_{p}": f"{r[p][c]['coef']:+.2f} ({r[p][c]['se']:.2f})" for p in ("2023-25", "2026") for c in r[p] if c.startswith(v)},
                 gain_x1000=f"{1000 * r['test_2026']['gain']:+.2f} [{1000 * r['test_2026']['gain_ci'][0]:+.2f}, {1000 * r['test_2026']['gain_ci'][1]:+.2f}]")
            for v, t in out["p_safe"].items() for n, r in t.items()]
    print(pd.DataFrame(rows).fillna("").to_string(index=False))
    if face:
        print(e[e["pas_2026"] >= 200].head(14).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
