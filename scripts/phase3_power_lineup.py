"""Phase 3, D250 (Thomas): try power and lineup context in the model, on the 2023-2025 pieces and hitters entering 2026.

Power: the ball-in-play logit gets a spline of the hitter's as-of barrel rate (phase3_power_test.py), fitted on 2023-25, value entering 2026.
Lineup: the run value of an end state depends on who bats next. At every 2023-25 PA start (innings 1-8), runs to the end of the half are
regressed on the mean as-of xwOBA of that batter and the two after him, one slope per base-out state, shrunk toward the mean slope of
states with the same outs (normal-normal, between-state variance by the method of moments). A hitter's RE24 is the league table plus
slope x (L - league mean), L = the mean as-of xwOBA of the 3 hitters who batted after him in 2026 PAs in his most common spot
(2026 lineups, as the MDP already uses his 2026 spot and base-out mix). Runs stay RE24 against that lineup's own table.
Variants, all depth35_full_no3 otherwise: base, lineup, power, both. Both need only two chain solves per hitter (old and new ball-in-play
model); the lineup only re-prices the endings.
Hitters: the 30 of D246 and the 16 stars of D249.
Steps: --fit; --save (pieces for the main model, D255); --part i/n (several at once, resumable); --summary. Writes results/phase3/power_lineup.json and power_lineup_hitters.csv; per-hitter
rewards in data/derived/mdp_partial/power_lineup/.
"""
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config, mdp  # noqa: E402
from buntrl.bip import BIP_CLASSES  # noqa: E402
from buntrl.data import BASE_OUT_STATES, PA_KEY  # noqa: E402
from buntrl.dp import HitterMDP, constrained_optimum_both  # noqa: E402
from buntrl.pa_chain import SimModels, advancement_values, ending_values, expected_re24  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402
from phase3_mdp_inputs import mdp_rho_f  # noqa: E402
from phase3_power_test import PowerBip, add_as_of, contact, power_priors  # noqa: E402
from phase3_solve import SCALE, searched, season_cap  # noqa: E402
from phase3_version_compare import clustered_mean, real_pas  # noqa: E402

V, VARIANTS = "depth35_full_no3", ("base", "lineup", "power", "both")
PART = config.MDP_PARTIAL_DIR / "power_lineup"
PIECES, FITJSON = PART / "pieces.pkl", config.PHASE3_RESULTS_DIR / "power_lineup_fit.json"


def next_three(pa: pd.DataFrame, lead: int) -> pd.Series:
    """Mean as-of xwOBA of three consecutive hitters in the team's batting order, starting `lead` PAs after this one (same game)."""
    g = pa.groupby(["game_pk", "batting_team"])["xwoba"]
    return sum(g.shift(-(lead + j)) for j in range(3)) / 3


def fit() -> None:
    PART.mkdir(parents=True, exist_ok=True)
    t = contact(config.SIM_FIT_SEASONS)
    pri = power_priors(t)
    tot = t.groupby("batter")[["tracked", "is_barrel"]].sum()
    entering = (tot["is_barrel"] + pri["barrel"]["k"] * pri["barrel"]["mu"]) / (tot["tracked"] + pri["barrel"]["k"])
    d = add_as_of(t, pri)
    d = d[d["in_simulator"] & d["speed"].notna()].reset_index(drop=True)
    bip = PowerBip(len(BIP_CLASSES), ("barrel",)).fit(d, d["bip_class"].map({c: i for i, c in enumerate(BIP_CLASSES)}).to_numpy())
    log(f"power ball-in-play model: {len(d):,} balls, {bip.n_iter} iterations")

    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("group", "==", "regular")], columns=PA_KEY + ["season", "batter", "batting_team", "lineup_slot", "inning", "base_out", "runs_to_end_of_half"])
    pa = pa.merge(pd.read_parquet(config.BATTER_FEATURES_FILE, columns=PA_KEY + ["xwoba"]), on=PA_KEY, how="left").sort_values(["game_pk", "batting_team", "at_bat_number"])
    pa["here3"], pa["behind3"] = next_three(pa, 0), next_three(pa, 1)
    e = pa[pa["season"].isin(config.SIM_FIT_SEASONS) & (pa["inning"] <= 8) & pa["here3"].notna()]
    mean = float(e["here3"].mean())
    rows = []
    for s in BASE_OUT_STATES:
        g = e[e["base_out"] == s]
        x, y = g["here3"].to_numpy() - g["here3"].mean(), g["runs_to_end_of_half"].to_numpy(float)
        b = float(x @ y / (x @ x))
        u = pd.Series(x * (y - y.mean() - b * x)).groupby(g["game_pk"].to_numpy()).sum()
        rows.append(dict(state=s, outs=int(s[-1]), pas=len(g), raw=b, se=float(np.sqrt((u ** 2).sum()) / (x @ x))))
    s = pd.DataFrame(rows)
    for o, g in s.groupby("outs"):
        w = 1 / g["se"] ** 2
        c = float((w * g["raw"]).sum() / w.sum())
        tau2 = max(0.0, float(((w * (g["raw"] - c) ** 2).sum() - (len(g) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())))
        w2 = 1 / (g["se"] ** 2 + tau2)
        c = float((w2 * g["raw"]).sum() / w2.sum())
        s.loc[g.index, "slope"] = (tau2 * g["raw"] + g["se"] ** 2 * c) / (tau2 + g["se"] ** 2)
        s.loc[g.index, ["center", "tau"]] = c, np.sqrt(tau2)
    y = pa[pa["season"] == config.MDP_SEASON]
    # GitHub copy: the original read the hitter list and lineup slots from an older model version's hitter file
    # (mdp_hitters_depth35_full.parquet), which a fresh rebuild does not make. The same slot comes from the batter records
    # (most common 2026 lineup slot, as phase3_mdp_inputs uses). Checked 2026-12-13: the has_mdp rows are the same 612
    # hitters with the same slots, so the fitted pieces are unchanged.
    rec = pd.read_csv(config.BATTER_RECORDS_FILE)
    h = rec.loc[rec["has_mdp"], ["batter"]].assign(slot=rec.loc[rec["has_mdp"], "most_common_lineup_slot"].astype(int))
    L = {}
    for b, g in y[y["batter"].isin(h["batter"])].groupby("batter"):
        g = g[(g["lineup_slot"] == int(h.loc[h["batter"] == b, "slot"].iloc[0]))]
        L[b] = float(g["behind3"].mean()) if g["behind3"].notna().any() else mean
    pickle.dump(dict(bip=bip, entering=entering.to_dict(), mu=pri["barrel"]["mu"], slope=s.set_index("state")["slope"], mean=mean, L=L), open(PIECES, "wb"))
    FITJSON.write_text(json.dumps(jsonable({"decision": "D250", "barrel_prior": pri["barrel"], "lineup_mean_xwoba": mean, "slopes": s.to_dict("records"),
                                           "L_quantiles": pd.Series(L).quantile([0, .05, .5, .95, 1]).to_dict()}), indent=1))
    print(s.round(3).to_string(index=False)); print("league mean", round(mean, 4), "L", pd.Series(L).describe().round(4).to_dict())


def save() -> None:
    """D255: the fitted pieces for the main model, read by buntrl.hitter_context (same fit, stored under the library's class)."""
    from buntrl import hitter_context as hc
    P = pickle.load(open(PIECES, "rb"))
    m = hc.PowerBip(len(BIP_CLASSES), ("barrel",))
    m.__dict__.update(P["bip"].__dict__)
    with open(config.POWER_LINEUP_PKL, "wb") as f:
        pickle.dump(dict(bip=m, slope=P["slope"], mean=P["mean"], barrel=P["entering"], barrel_mu=P["mu"], lineup=P["L"]), f)
    log(f"saved {config.POWER_LINEUP_PKL.name}")


def chosen() -> list:
    stars = {x["name"] for x in json.loads((config.PHASE3_RESULTS_DIR / "star_lineup_context.json").read_text())["stars"]}
    h = pd.read_parquet(config.MDP_HITTERS_FILE[V])
    thirty = pd.read_csv(config.PHASE3_RESULTS_DIR / "rates_2023_2026_depth35_full_no3.csv")["batter"].tolist()
    return thirty + [b for b in h.loc[h["name"].isin(stars), "batter"] if b not in thirty]


class WithPower:
    """The power model with one hitter's barrel rate filled in, so SimModels.solve_many can call it as before."""

    def __init__(self, m, barrel: float):
        self.m, self.barrel = m, barrel

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(d.assign(barrel=self.barrel))


def endings_grid(sim, h: dict, zone: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """mdp.rewards' grid of PAs and their ending probabilities."""
    keep = {}
    solve = sim.solve_many

    def spy(d, zone=None, log=None):
        r = solve(d, zone=zone, log=log)
        keep.update(d=d[["state"]].copy(), e=r["endings"], x=r["expected_re24"])
        return r
    sim.solve_many = spy
    try:
        r = mdp.rewards(sim, h, zone)
    finally:
        del sim.solve_many
    return keep["d"], keep["e"], r


def part(i: int, n: int) -> None:
    keep_awake()
    P = pickle.load(open(PIECES, "rb"))
    pieces = config.MDP_VERSION_PIECES[V]
    sim = SimModels.load(zone_mix_file=getattr(config, pieces["zone"]), bunt_success=pieces["bunt_success"], bunt_speed=pieces.get("bunt_speed", False),
                         bunt_safe_pooled=pieces["bunt_safe_pooled"])
    old_bip, re0 = sim.bip, sim.re24
    bt, ut = pd.read_csv(config.RUNNER_ADVANCEMENT_FILE), pd.read_csv(config.BUNT_ADVANCEMENT_FILE)
    inp, h = np.load(config.MDP_INPUTS_FILE[V]), pd.read_parquet(config.MDP_HITTERS_FILE[V])
    zones, saved = inp["zone"], inp["rewards"]
    for b in chosen()[i::n]:
        f = PART / f"{b}.npz"
        if f.exists():
            continue
        t0, j = time.perf_counter(), h.index[h["batter"] == b][0]
        re_l = re0 + P["slope"].reindex(re0.index) * (P["L"].get(b, P["mean"]) - P["mean"])
        price = {s: ending_values(s, re_l, advancement_values(bt, re_l, "bip_class"), advancement_values(ut, re_l, "bip_class")) for s in BASE_OUT_STATES}
        out = {}
        for name, bip in (("base", old_bip), ("power", WithPower(P["bip"], P["entering"].get(b, P["mu"])))):
            sim.bip = bip
            d, e, r = endings_grid(sim, h.loc[j].to_dict(), zones[j])
            out[name] = r
            out["lineup" if name == "base" else "both"] = np.array([expected_re24(x, price[s]) for s, x in zip(d["state"], e)]).reshape(r.shape)
        assert np.abs(out["base"] - saved[j]).max() < 1e-9, "the base variant must equal the saved rewards"
        np.savez(f, **out)
        log(f"{h['name'][j].encode('ascii', 'replace').decode()}: {time.perf_counter() - t0:.0f} s")


def summary() -> None:
    P = pickle.load(open(PIECES, "rb"))
    inp, h = np.load(config.MDP_INPUTS_FILE[V]), pd.read_parquet(config.MDP_HITTERS_FILE[V])
    allowed = np.array([s not in config.no_bunt_states(V) for s in BASE_OUT_STATES])
    cap, rho, slots, g = season_cap(config.MDP_SEASON)["cap"], mdp_rho_f(V), list(inp["slots"]), inp["b_grid"]
    stars = {x["name"] for x in json.loads((config.PHASE3_RESULTS_DIR / "star_lineup_context.json").read_text())["stars"]}
    ids, rows, res = chosen(), [], []
    r = real_pas(set(ids))
    for b in ids:
        j, z = h.index[h["batter"] == b][0], np.load(PART / f"{b}.npz")
        x = h.loc[j]
        row = dict(batter=b, name=x["name"], star=x["name"] in stars, speed=x["speed"], xwoba=x["xwoba"], barrel=P["entering"].get(b, P["mu"]), xwoba_behind=P["L"].get(b, P["mean"]),
                   real=x["bunt_attempt_rate_2026"])
        q = r[r["batter"] == b]
        k = np.clip(np.rint((q["b_f"].to_numpy() - g[0]) / config.B_STEP).astype(int), 0, len(g) - 1)
        s, f = pd.Categorical(q["base_out"], BASE_OUT_STATES).codes, (q["alignment"] == "Strategic").to_numpy(int)
        for v in VARIANTS:
            m = HitterMDP(z[v], inp["q_slot"][slots.index(x["slot"])], inp["p_strategic"][j], g, rho, bunt_allowed=allowed)
            d0 = m.start_distribution(x["b_f_start"])
            c = searched(m, d0, cap, constrained_optimum_both(m, d0, cap))
            my = constrained_optimum_both(m, d0, cap, planner="myopic")
            row.update({f"rate_{v}": c["rates_mix"]["long_run"], f"planning_{v}": (c["v_mix"] - my["v_mix"]) * SCALE, f"cap_{v}": bool(c["binding"])})
            res.append(q.assign(variant=v, star=row["star"], resid=q["pa_run_value"].to_numpy() - z[v][s, k, f, 0], edge=z[v][s, k, f, 1] - z[v][s, k, f, 0]))
        rows.append(row)
    t, e = pd.DataFrame(rows), pd.concat(res)
    t.to_csv(config.PHASE3_RESULTS_DIR / "power_lineup_hitters.csv", index=False)
    e = e[e["bunt_attempt"] == 0]
    out = {"decision": "D250", "hitters": len(t), "by_variant": {v: {"mean_rate_stars": float(t.loc[t["star"], f"rate_{v}"].mean()), "mean_rate_others": float(t.loc[~t["star"], f"rate_{v}"].mean()),
           "cap_binding": int(t[f"cap_{v}"].sum()), **{f"{n}_{w}": {"swing_gap": clustered_mean(d["resid"], d["batter"]), "claimed_bunt_edge": float(d["edge"].mean())}
           for n, m in (("stars", e["star"]), ("others", ~e["star"])) for w, d in (("empty_0_out", e[m & (e["base_out"] == "___ 0") & (e["variant"] == v)]), ("all_states", e[m & (e["variant"] == v)]))}}
           for v in VARIANTS}}
    (config.PHASE3_RESULTS_DIR / "power_lineup.json").write_text(json.dumps(jsonable(out), indent=1))
    pd.set_option("display.width", 250)
    print(t[["name", "star", "speed", "xwoba", "barrel", "xwoba_behind", "real"] + [f"rate_{v}" for v in VARIANTS] + ["planning_base", "planning_both"]].round(3).to_string(index=False))
    for v, x in out["by_variant"].items():
        print(v, {a: (round(y, 4) if not isinstance(y, dict) else (round(y["swing_gap"]["mean"], 4), round(y["swing_gap"]["se"], 4), "edge", round(y["claimed_bunt_edge"], 4))) for a, y in x.items()})


if __name__ == "__main__":
    if "--fit" in sys.argv:
        fit()
    elif "--save" in sys.argv:
        save()
    elif "--part" in sys.argv:
        part(*map(int, sys.argv[sys.argv.index("--part") + 1].split("/")))
    elif "--summary" in sys.argv:
        summary()
