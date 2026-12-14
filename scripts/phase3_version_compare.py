"""Phase 3, D241: side-by-side comparison of solved MDP versions, and whether their bunt advice fits real 2026 results.

Per version:
1. Recommended long-run bunt rates (after the cap) vs. real 2026 rates: league quantiles, by sprint-speed quartile, and
   for the named hitters of the quick test. Rates use hitters with 200+ real 2026 PAs where they are compared with real ones.
2. Calibration on real 2026 PAs (same PAs as the gate, phase3_validation.py), by what the version's policy says and what the
   batter did: residual = actual RE24 - the model's reward for the action taken (runs per PA), with a batter-clustered SE.
   A positive residual means the action was worth more than the model thinks.
3. The edge the model claims where it says bunt: mean (bunt reward - swing reward) over those PAs, next to the residuals of
   the PAs where the batter swung. If swings beat the model by as much as the claimed edge, the advice is not supported.
The PAs are not an experiment: batters choose when to bunt, so these are associations.
Writes results/phase3/version_compare.json and version_compare_hitters.csv.
Usage: python scripts/phase3_version_compare.py --version midpoint_safe --version depth35_full [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import BASE_OUT_STATES, PA_KEY  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402

NAMED = {595879: "Baez", 691718: "Crow-Armstrong", 802415: "Simpson", 666152: "Hamilton", 670764: "Walls"}
MIN_PAS = 200                                # real 2026 PAs for a hitter's real bunt rate to be compared


def clustered_mean(x: pd.Series, g: pd.Series) -> dict:
    """Mean and its batter-clustered standard error."""
    m = float(x.mean())
    s = (x - m).groupby(g).sum()
    c = len(s)
    return {"pas": len(x), "batters": c, "mean": m, "se": float(np.sqrt(c / (c - 1) * (s ** 2).sum()) / len(x)) if c > 1 else np.nan}


def real_pas(batters, window: int = config.TEST1_RESPONSE_BELIEF_WINDOW) -> pd.DataFrame:
    """The gate's real 2026 PAs (same filters), each with the b_f entering it."""
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("season", "==", config.MDP_SEASON)],
                         columns=PA_KEY + ["group", "batter", "base_out", "alignment", "bunt_attempt", "pa_run_value", "events"])
    pa = pa[(pa["group"] == "regular") & pa["alignment"].notna() & pa["pa_run_value"].notna()
            & ~pa["events"].isin(config.VALIDATION_DROP_EVENTS) & pa["batter"].isin(batters)]
    col = f"bw_{window}"
    pa = pa.merge(pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + [col]).rename(columns={col: "b_f"}), on=PA_KEY, how="left")
    assert pa["b_f"].notna().all()
    return pa


def compare(version: str) -> tuple[dict, pd.DataFrame]:
    inp = np.load(config.MDP_INPUTS_FILE[version])
    hitters = pd.read_parquet(config.MDP_HITTERS_FILE[version])
    pol_npz = np.load(config.version_file(config.POLICIES_NPZ, version))
    pol = pd.read_csv(config.version_file(config.POLICIES_CSV, version))
    assert list(pol_npz["batter"]) == list(hitters["batter"]) == list(pol["batter"])
    pa = real_pas(set(hitters["batter"]), config.belief_window(version))
    hidx = {b: i for i, b in enumerate(hitters["batter"])}
    i = pa["batter"].map(hidx).to_numpy()
    s = pd.Categorical(pa["base_out"], BASE_OUT_STATES).codes
    grid = inp["b_grid"]
    k = np.clip(np.rint((pa["b_f"].to_numpy() - grid[0]) / config.B_STEP).astype(int), 0, len(grid) - 1)
    f, a = (pa["alignment"] == "Strategic").to_numpy(int), pa["bunt_attempt"].to_numpy(int)
    R = inp["rewards"][i, s, k, f]
    pa = pa.assign(says=pol_npz["pi"][i, s, k, f].astype(int), did=a, edge=R[:, 1] - R[:, 0],
                   resid=pa["pa_run_value"].to_numpy() - R[np.arange(len(pa)), a])
    n = pa.groupby("batter").size()
    h = pol[["batter", "name", "speed", "xwoba", "actual_bunt_rate_2026", "cap_binding", "cap_mix_long_run_bunt_rate"]].copy()
    h["pas_2026"] = h["batter"].map(n).fillna(0).astype(int)
    h = h.rename(columns={"cap_mix_long_run_bunt_rate": "model_rate"})
    reg = h[h["pas_2026"] >= MIN_PAS]
    q = pd.cut(h["speed"], [-np.inf, *h["speed"].quantile([.25, .5, .75]), np.inf], labels=["slowest", "2nd", "3rd", "fastest"])
    says = pa["says"] == 1
    cell = {f"says_{'bunt' if o else 'swing'}_did_{'bunt' if d else 'swing'}": clustered_mean(g["resid"], g["batter"])
            for (o, d), g in pa.groupby(["says", "did"])}
    out = {"hitters": len(h), "cap_binding": int(h["cap_binding"].sum()),
           "model_rate_quantiles": h["model_rate"].quantile([.5, .9, .99, 1]).to_dict(),
           "regulars": {"hitters": len(reg), "mean_model_rate": float(reg["model_rate"].mean()),
                        "mean_real_rate": float(reg["actual_bunt_rate_2026"].mean()),
                        "spearman_model_vs_real": float(reg["model_rate"].corr(reg["actual_bunt_rate_2026"], method="spearman"))},
           "by_speed_quartile": h.groupby(q, observed=True).agg(hitters=("batter", "size"), mean_speed=("speed", "mean"), model=("model_rate", "mean"),
                                                                real=("actual_bunt_rate_2026", "mean")).reset_index().to_dict("records"),
           "share_real_pas_advised_bunt": float(says.mean()),
           "residual_actual_minus_model": cell,
           "residual_all_swings": clustered_mean(pa.loc[pa["did"] == 0, "resid"], pa.loc[pa["did"] == 0, "batter"]),
           "residual_all_bunts": clustered_mean(pa.loc[pa["did"] == 1, "resid"], pa.loc[pa["did"] == 1, "batter"]),
           "claimed_bunt_edge_where_advised": clustered_mean(pa.loc[says, "edge"], pa.loc[says, "batter"]),
           "claimed_bunt_edge_on_real_bunts": clustered_mean(pa.loc[a == 1, "edge"], pa.loc[a == 1, "batter"])}
    adv = pa[says]
    out["advised_by_state"] = adv.groupby("base_out").apply(
        lambda g: pd.Series({"pas": len(g), "edge": g["edge"].mean(), "swing_resid": g.loc[g["did"] == 0, "resid"].mean()})
    ).reset_index().sort_values("pas", ascending=False).head(8).to_dict("records")
    return out, h.assign(version=version)


def main(versions: list[str]) -> None:
    res, hs = {}, []
    for v in versions:
        res[v], h = compare(v)
        hs.append(h)
    h = pd.concat(hs, ignore_index=True)
    h.to_csv(config.PHASE3_RESULTS_DIR / "version_compare_hitters.csv", index=False)
    (config.PHASE3_RESULTS_DIR / "version_compare.json").write_text(json.dumps(jsonable(res), indent=1, default=str))
    pd.set_option("display.width", 220)
    for v, r in res.items():
        print(v, json.dumps(jsonable({k: x for k, x in r.items() if k not in ("by_speed_quartile", "advised_by_state")}), default=str))
        print(pd.DataFrame(r["by_speed_quartile"]).round(4).to_string(index=False))
        print(pd.DataFrame(r["advised_by_state"]).round(4).to_string(index=False))
    w = h.pivot(index=["batter", "name", "pas_2026", "actual_bunt_rate_2026"], columns="version", values="model_rate").reset_index()
    print(w[w["batter"].isin(NAMED) | w["name"].str.contains("Friedl|Heineman")].round(3).to_string(index=False))
    print(w[w["pas_2026"] >= MIN_PAS].sort_values(versions[-1], ascending=False).head(15).round(3).to_string(index=False))


if __name__ == "__main__":
    main([sys.argv[j + 1] for j, x in enumerate(sys.argv) if x == "--version"])
