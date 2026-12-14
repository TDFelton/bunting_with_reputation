"""Phase 3, 3a-3b (D191-D192): every MDP hitter's inputs and rewards.

--version validation (built now): each hitter's values ENTERING 2026, with the 2023-25 pieces (Test 3 zone mix,
Test 1 alignment piece, Phase 1 simulator). The final version (end-of-2026 values, 2023-2026 pieces) is built after the
A1 refit (D191).
Per hitter (records' has_mdp): his first 2026 regular-season PA with an as-of speed gives speed, xwOBA (as-of), the
beliefs b_s (rho_s) and b_f (rho_f) entering it, and his swing shifts (1.5c-3). Lineup slot = his most common 2026
slot; situations and hand mix from 2026 (D150, D192). Then (mdp module):
  zone[k, count, zone], pS[k, state] (P(Strategic) by next b_f and base-out), R[state, k, f, a] (runs per PA).
Writes data/derived/mdp_inputs_validation.npz, mdp_hitters_validation.parquet, results/phase3/mdp_inputs_validation.json.
Usage: python scripts/phase3_mdp_inputs.py [--quick N] [--resume]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config, hitter_context, mdp  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.opponent import load  # noqa: E402
from buntrl.pa_chain import SimModels  # noqa: E402
from buntrl.swing_away import thetas_2026  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402
from phase2_test1_data import rho_col  # noqa: E402
from phase2_test1_profile import add_extension_columns  # noqa: E402


def validation_hitters(rho_f: float, b0: float, version: str = "validation") -> pd.DataFrame:
    """version "window300" (D208): b_f entering the first 2026 PA = his bunt share over his last 300 PAs; b_s = b0."""
    rec = pd.read_csv(config.BATTER_RECORDS_FILE)
    rec = rec[rec["has_mdp"]]
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("season", "==", config.MDP_SEASON)],
                         columns=PA_KEY + ["group", "batter", "play_date", "game_order"])
    pa = pa[pa["group"] == "regular"]
    feats = pd.read_parquet(config.BATTER_FEATURES_FILE, filters=[("season", "==", config.MDP_SEASON)],
                            columns=PA_KEY + ["speed", "xwoba"])
    bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), [config.RHO_S] + ([] if version != "validation" else [rho_f]))
    if version != "validation":
        n = config.belief_window(version)
        win = pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + [f"bw_{n}"])
        bel = bel.drop(columns=rho_col(rho_f), errors="ignore")      # 1 / 200 is also on the exponential-belief grid (D257)
        bel = bel.merge(win.rename(columns={f"bw_{n}": rho_col(rho_f)}), on=PA_KEY, how="left")
    ids, th_s, th_r = thetas_2026(config.VALIDATION_SHIFT_TARGET)
    th = ids[PA_KEY + ["source"]].assign(theta_swing=list(th_s), theta_result=list(th_r))
    d = (pa.merge(feats, on=PA_KEY).merge(bel[PA_KEY + [rho_col(rho_f), rho_col(config.RHO_S)]], on=PA_KEY)
           .merge(th, on=PA_KEY))
    d = d[d["speed"].notna() & (d["source"] != "new_no_speed")]
    d = d.sort_values(["batter", "play_date", "game_order", "game_pk", "at_bat_number"])
    first = d.groupby("batter").head(1).set_index("batter")
    h = rec.set_index("batter").join(first, how="inner")
    out = pd.DataFrame({"batter": h.index, "name": h["name"].to_numpy(), "slot": h["most_common_lineup_slot"].to_numpy(int),
                        "speed": h["speed"].to_numpy(), "xwoba": h["xwoba"].to_numpy(), "b0": b0,
                        "b_s": h[rho_col(config.RHO_S)].to_numpy() if version == "validation" else b0,
                        "b_f_start": h[rho_col(rho_f)].to_numpy(),
                        "theta_swing": list(h["theta_swing"]), "theta_result": list(h["theta_result"]),
                        "shift_source": h["source"].to_numpy(), "bunt_attempt_rate_2026": h["bunt_attempt_rate_2026"].to_numpy(),
                        "pas_2026": h["pas_2026"].to_numpy()})
    return out.reset_index(drop=True), len(rec)


def mdp_rho_f(version: str) -> float:
    """The MDP's forget rate: Test 1's rho-hat_f (validation, D173) or 1 / window (window300, D207-D208)."""
    if version == "validation":
        return float(json.loads(config.TEST1_SELECT_JSON.read_text())["selection"]["chosen_rho_f"])
    return 1.0 / config.belief_window(version)


def main(quick: int | None, resume: bool, version: str = "validation") -> None:
    keep_awake()
    pieces = config.MDP_VERSION_PIECES[version]
    rho_f = mdp_rho_f(version)
    hb = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(hb.loc[hb["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    hitters, n_rec = validation_hitters(rho_f, b0, version)
    if pieces.get("bunt_skill"):   # D217: each hitter's bunt skill; mu for a hitter without 2023-25 attempts
        if pieces.get("skill_csv"):   # D221: every 2023-25 batter has a skill (prior mean for non-bunters)
            sk = pd.read_csv(getattr(config, pieces["skill_csv"])).set_index("batter")
            mu = float(json.loads(config.BUNT_SKILL_VOLUME_JSON.read_text())["mu0"])
            hitters["theta_fair"] = hitters["batter"].map(sk["skill"]).fillna(mu).to_numpy(float)
            sk = sk[sk["attempts"] > 0]["skill"]
        else:
            sk = pd.read_csv(config.BUNT_SKILL_CSV).set_index("batter")["skill"]
            mu = float(json.loads(config.BUNT_SKILL_JSON.read_text())["mu"])
            hitters["theta_fair"] = hitters["batter"].map(sk).fillna(mu).to_numpy(float)
        hitters["has_bunt_attempts"] = hitters["batter"].isin(sk.index)
    if pieces.get("safe_skill"):   # D240: his own safe record on bunts for a hit, 2023-25; 0 (the common level) without one
        ss = pd.read_csv(getattr(config, pieces.get("safe_skill_csv", "BUNT_SAFE_SKILL_CSV"))).set_index("batter")["theta_safe"]
        hitters["theta_safe"] = hitters["batter"].map(ss).fillna(0.0).to_numpy(float)
    if pieces.get("power_lineup"):   # D255: each hitter's barrel rate and the xwOBA of the 3 hitters behind him
        hitters = hitter_context.add_columns(hitters, hitter_context.load_pieces())
    if pieces.get("own_depth"):   # D253: where third basemen already play him; a hitter without 2023-25 PAs starts at his b_f, no difference
        own = pd.read_csv(config.DEPTH_OWN_CSV).set_index("batter")
        hitters["depth_s"] = hitters["batter"].map(own["depth_s"]).fillna(np.sqrt(hitters["b_f_start"])).to_numpy(float)
        hitters["depth_u"] = hitters["batter"].map(own["depth_u"]).fillna(0.0).to_numpy(float)
    if "--batters" in sys.argv:   # quick runs on chosen hitters (D221)
        ids = [int(x) for x in sys.argv[sys.argv.index("--batters") + 1].split(",")]
        hitters = hitters[hitters["batter"].isin(ids)].reset_index(drop=True)
    elif quick:
        hitters = hitters.head(quick)
    log(f"{len(hitters)} hitters (of {n_rec} with an MDP); rho_f = {rho_f}")
    sit, hands = mdp.slot_situations(config.MDP_SEASON)
    zone_file = getattr(config, pieces["zone"]) if pieces["zone"] else config.TEST3_MAIN_PKL
    align_file = getattr(config, pieces["alignment"]) if pieces["alignment"] else config.ALIGNMENT_MODEL_VALIDATION_FILE
    zm, draw = load(zone_file), load(align_file)
    sim = SimModels.load(zone_mix_file=zone_file, bunt_success=pieces["bunt_success"], bunt_speed=pieces.get("bunt_speed", False),
                         bunt_safe_pooled=pieces.get("bunt_safe_pooled", False), power_lineup=pieces.get("power_lineup", False))
    log(f"version {version}: zone {zone_file.name}, alignment {align_file.name}, bunt success {pieces['bunt_success']}")
    reuse_full_check = "--no-reuse" in sys.argv       # compute every reward even when reuse is configured (check)
    part = config.MDP_PARTIAL_DIR / version
    part.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    share = [int(x) for x in sys.argv[sys.argv.index("--part") + 1].split("/")] if "--part" in sys.argv else None
    for i, h in hitters.iterrows():
        f = part / f"{h['batter']}.npz"
        if (resume and f.exists()) or (share and i % share[1] != share[0]):
            continue
        t0 = time.perf_counter()
        hd = h.to_dict()
        hand = hands[hands["batter"] == h["batter"]]
        zone = mdp.zone_by_b_f(zm, hd, sit[hd["slot"]], hand, config.MDP_SEASON)
        ps = mdp.p_strategic_by_state(draw, hd, sit[hd["slot"]], hand, config.MDP_SEASON)
        reuse = config.MDP_PARTIAL_DIR / str(pieces.get("reuse_swing_from", "")) / f"{h['batter']}.npz"
        if pieces.get("reuse_swing_from") and reuse.exists() and not reuse_full_check:
            # D217: only the bunt pieces changed, so the swing-away rewards (same zone mix, swing and ball-in-play
            # pieces) are taken from the other version; the zone mix and P(Strategic) must match it exactly.
            old = np.load(reuse)
            assert np.array_equal(old["zone"], zone) and np.array_equal(old["p_strategic"], ps)
            r = mdp.rewards(sim.for_hitter(hd), hd, zone, actions=(1,))
            r[..., 0] = old["rewards"][..., 0]
        else:
            r = mdp.rewards(sim.for_hitter(hd), hd, zone)
        np.savez(f, zone=zone, p_strategic=ps, rewards=r)
        log(f"{i + 1}/{len(hitters)} {h['name'].encode('ascii', 'replace').decode()}: {time.perf_counter() - t0:.1f} s")
    if share:   # several --part i/n runs fill the folder; a last run with --resume alone gathers it
        return
    zone = np.stack([np.load(part / f"{b}.npz")["zone"] for b in hitters["batter"]])
    ps = np.stack([np.load(part / f"{b}.npz")["p_strategic"] for b in hitters["batter"]])
    rw = np.stack([np.load(part / f"{b}.npz")["rewards"] for b in hitters["batter"]])
    q = pd.read_csv(config.BASE_OUT_BY_SLOT_FILE).set_index("lineup_slot")
    tag = "_quick" if quick else ""
    np.savez(config.MDP_INPUTS_FILE[version].with_name(config.MDP_INPUTS_FILE[version].stem + tag + ".npz"),
             zone=zone, p_strategic=ps, rewards=rw, b_grid=mdp.b_grid(), q_slot=q.to_numpy(), slots=q.index.to_numpy())
    hitters.to_parquet(config.MDP_HITTERS_FILE[version].with_name(config.MDP_HITTERS_FILE[version].stem + tag + ".parquet"))
    bunt_minus_swing = rw[..., 1] - rw[..., 0]
    out = {"version": version, "pieces": pieces, "hitters": len(hitters), "hitters_with_mdp_records": n_rec, "rho_f": rho_f, "rho_s": config.RHO_S,
           "b0": b0, "seconds": time.perf_counter() - t_all, "shift_sources": hitters["shift_source"].value_counts().to_dict(),
           "reward_swing_mean": float(rw[..., 0].mean()), "reward_bunt_mean": float(rw[..., 1].mean()),
           "share_cells_bunt_better": float((bunt_minus_swing > 0).mean()),
           "p_strategic_range": [float(ps.min()), float(ps.max())],
           "heart_share_range_count00": [float(zone[:, :, 0, 0].min()), float(zone[:, :, 0, 0].max())],
           "b_s_quantiles": hitters["b_s"].quantile([0.1, 0.5, 0.9, 0.99]).to_dict(),
           "b_f_start_quantiles": hitters["b_f_start"].quantile([0.1, 0.5, 0.9, 0.99]).to_dict(),
           "theta_fair_quantiles": (hitters["theta_fair"].quantile([0.05, 0.5, 0.95]).to_dict() if "theta_fair" in hitters else None)}
    config.PHASE3_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.MDP_INPUTS_JSON[version]
    path.with_name(path.stem + tag + ".json").write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main(quick=int(sys.argv[sys.argv.index("--quick") + 1]) if "--quick" in sys.argv else None, resume="--resume" in sys.argv,
         version=sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else "validation")
