"""D261 (Thomas): each hitter's inputs through 2026, refreshed every 10 plate appearances, for the final 2026 test.

A hitter's 2026 regular-season PAs are numbered in order and cut into blocks of ROLLING_BLOCK_PAS. Every input is the value known before
the block's first PA and stays fixed inside the block:
  xwOBA          the as-of feature at that PA (games on earlier dates)
  swing shifts   posterior under the fixed 2023-25 prior, given his 2023-25 pitches and his 2026 pitches from earlier blocks. A hitter new
                 in 2026 has the similar-hitters prior mean at his speed and current xwOBA, then his own pitches
  bunt skills    theta_fair, and theta_safe for the own-record version: posterior under the fixed priors, with earlier 2026 bunts added
  barrel rate    shrunk as in D250, with earlier 2026 balls in play added
  b_f            his bunt share over the last 200 PAs, entering the block (the MDP's starting belief)
Sprint speed is fixed at its value entering 2026 (Thomas). Lineup behind him, lineup slot and the 2023-25 pieces are fixed as in D255.
Check: with no 2026 data (block 0) the inputs must equal the MDP's saved ones.
Writes data/derived/rolling_inputs_2026.parquet (one row per hitter and block), rolling_blocks_2026.parquet (PA -> block) and
results/phase3/rolling_inputs.json.
Usage: python scripts/phase3_rolling_inputs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_bunt_safe_skill as bss  # noqa: E402
import phase3_corner_depth as cd  # noqa: E402
from buntrl import config  # noqa: E402
from buntrl.batter_shifts import aghq, design, laplace, similar_prior_means  # noqa: E402
from buntrl.bunt_model import third_base_depth  # noqa: E402
from buntrl.bunts import bunt_class  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.pitch_models import COUNTS, N_CELLS, cell_index, swing_away_pitches  # noqa: E402
from phase1_batter_shifts import MODELS, batter_features, integration_method, jsonable, load, log, model_inputs  # noqa: E402
from phase3_bunt_skill import Skill, attempts  # noqa: E402
from phase3_power_test import contact  # noqa: E402

VERSION, OWN = "depth35_full_pl200", "depth35_skill_pl200"


def blocks(hit: pd.DataFrame) -> pd.DataFrame:
    """Every 2026 regular-season PA of the MDP hitters, with its number (0, 1, ...) and block."""
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("season", "==", config.MDP_SEASON), ("group", "==", "regular")],
                         columns=PA_KEY + ["batter", "play_date", "game_order"])
    pa = pa[pa["batter"].isin(hit["batter"])].sort_values(["batter", "play_date", "game_order", "at_bat_number"]).reset_index(drop=True)
    pa["n"] = pa.groupby("batter").cumcount()
    pa["block"] = pa["n"] // config.ROLLING_BLOCK_PAS
    x = pd.read_parquet(config.BATTER_FEATURES_FILE, filters=[("season", "==", config.MDP_SEASON)], columns=PA_KEY + ["xwoba"])
    b = pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + [f"bw_{config.belief_window(VERSION)}"])
    pa = pa.merge(x, on=PA_KEY, how="left", validate="1:1").merge(b.rename(columns={b.columns[-1]: "b_f"}), on=PA_KEY, how="left", validate="1:1")
    assert pa["xwoba"].notna().all() and pa["b_f"].notna().all()
    return pa


def earlier_counts(d: pd.DataFrame, pos: np.ndarray, rows: pd.DataFrame, shape: tuple, cols: tuple) -> np.ndarray:
    """(rows, *shape): for each hitter-block row, his 2026 counts from earlier blocks. d has row (index of its own hitter-block)."""
    c = np.zeros((len(rows), *shape))
    np.add.at(c, (pos, *cols), 1)
    out = np.cumsum(c, axis=0)
    first = rows["first_row"].to_numpy()                       # the row of the hitter's block 0 (rows are sorted by hitter, block)
    before = np.concatenate([np.zeros((1, *shape)), out])      # before[i] = sum of rows < i
    return before[np.arange(len(rows))] - before[first]


def normal_posterior(s: Skill, d: pd.DataFrame, rows: pd.DataFrame, hist: pd.DataFrame, mu: float, tau: float) -> np.ndarray:
    """Posterior mean of a bunt skill at each hitter-block: 2023-25 bunts (hist) plus earlier-block 2026 bunts (d, with its row)."""
    theta = mu + tau * s.x
    def ll(a):
        z = a["eta"].to_numpy()[:, None] + theta[None, :]
        y = a["fair"].to_numpy()[:, None]
        return y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z)
    h = pd.DataFrame(ll(hist)).groupby(hist["batter"].to_numpy()).sum().reindex(rows["batter"]).fillna(0.0).to_numpy()
    c = np.zeros((len(rows), len(theta)))
    np.add.at(c, d["row"].to_numpy(), ll(d))
    before = np.concatenate([np.zeros((1, len(theta))), np.cumsum(c, axis=0)])
    lp = h + before[np.arange(len(rows))] - before[rows["first_row"].to_numpy()] + s.lw[None, :]
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True)) @ theta


def swing_shifts(rows: pd.DataFrame, tag) -> dict:
    """The swing (4) and result (8) shifts at each hitter-block, in log-odds."""
    fits = json.loads(config.SHIFT_MODELS_FILE.read_text())
    est = pd.read_csv(config.SHIFT_MODELS_ESTIMATES_FILE)
    p = load(False)
    p["test"] = False
    feats, scale = batter_features(p)
    train_pitches = p.groupby("batter").size()
    q = tag(swing_away_pitches((config.MDP_SEASON,)))
    q["cell"] = cell_index(q["zone"], q["count"])
    z = np.stack([(rows[f] - scale["mean"][f]) / scale["sd"][f] for f in ("speed", "xwoba")], axis=1)
    out = {}
    for name, classes in MODELS.items():
        m, mf = model_inputs(name, p, feats, train_pitches), fits["models"][name]
        a = design(np.arange(N_CELLS) // len(COUNTS), len(config.ZONES), m.j)
        league, sim = mf["fits"]["league"], mf["fits"]["similar"]
        smu, scov = np.array(sim["mu"]), np.array(sim["cov"])
        solve = aghq if integration_method(a) == "aghq" else laplace
        own = rows["batter"].isin(m.tr_batters).to_numpy()
        stored = est[(est["model"] == name) & (est["target"] == "similar")].pivot(index="batter", columns="param", values="prior_mean")
        mean = np.zeros((len(rows), a.shape[2]))
        mean[own] = stored.loc[rows.loc[own, "batter"]].to_numpy()
        u, inv = np.unique(z[~own], axis=0, return_inverse=True)
        mean[~own] = similar_prior_means(u, m.f_tr, m.counts, m.eta, a, mf["k"], np.array(league["mu"]), np.array(league["cov"]),
                                         mu=smu, beta=sim["beta"])[inv]
        d = q if name == "swing" else q[q["action"] == "swing"]
        y = (d["action"] if name == "swing" else d["result"]).map({c: i for i, c in enumerate(classes)})
        assert y.notna().all()
        c = earlier_counts(d, d["row"].to_numpy(), rows, (N_CELLS, len(classes)), (d["cell"].to_numpy(), y.to_numpy(int)))
        tr = m.tr_pos.reindex(rows["batter"]).to_numpy()
        c[own] += m.counts[tr[own].astype(int)]
        post = np.concatenate([solve(c[i:i + 2000], m.eta, a, mean[i:i + 2000], scov)[1] for i in range(0, len(rows), 2000)])
        out[name] = post
        log(f"{name}: {len(rows):,} hitter-blocks, {len(d):,} pitches of 2026, {solve.__name__}")
    return out


def main() -> None:
    hit = pd.read_parquet(config.MDP_HITTERS_FILE[VERSION])
    own = pd.read_parquet(config.MDP_HITTERS_FILE[OWN])
    assert (hit["batter"] == own["batter"]).all()
    pa = blocks(hit)
    pa[PA_KEY + ["batter", "n", "block"]].to_parquet(config.ROLLING_BLOCKS_FILE, index=False)
    rows = pa[pa["n"] % config.ROLLING_BLOCK_PAS == 0][PA_KEY + ["batter", "block", "play_date", "xwoba", "b_f"]].reset_index(drop=True)
    rows["pas"] = pa.groupby(["batter", "block"], sort=True).size().to_numpy()
    rows["first_row"] = np.arange(len(rows)) - rows["block"].to_numpy()
    rows["speed"] = rows["batter"].map(hit.set_index("batter")["speed"])
    rid = pd.Series(np.arange(len(rows)), index=pd.MultiIndex.from_frame(rows[["batter", "block"]]))
    key = pa.set_index(PA_KEY)
    key["row"] = rid.reindex(pd.MultiIndex.from_frame(pa[["batter", "block"]])).to_numpy()

    def tag(d: pd.DataFrame) -> pd.DataFrame:
        """Only the MDP hitters' regular-season rows, each with its hitter-block row."""
        d = d.merge(key["row"].reset_index(), on=PA_KEY, how="inner")
        return d.reset_index(drop=True)

    for name, post in swing_shifts(rows, tag).items():
        rows[f"theta_{name}"] = list(post)

    s = Skill()
    js = json.loads(config.BUNT_SKILL_JSON.read_text())
    rows["theta_fair"] = normal_posterior(s, tag(attempts([config.MDP_SEASON])), rows, attempts(list(config.SIM_FIT_SEASONS)), js["mu"], js["tau"])

    # the own-record safe skill, as scripts/phase3_bunt_safe_skill.py with the 200-PA pieces
    adj = json.loads(config.BUNT_DEPTH35_SAFE_W200_JSON.read_text())["adjustment"]
    dep, base = adj["depth"], adj["level_by_situation"]["bunt_for_hit"]
    config.TEST1_RESPONSE_BELIEF_WINDOW = config.belief_window(OWN)          # cd.load_pas reads the window from config
    feats, _ = cd.load_pas()
    bt = pd.read_parquet(config.DERIVED_DIR / "bunt_table.parquet").dropna(subset=["speed", "alignment"])
    f = bt[(bt["situation"] == "bunt_for_hit") & (bt["bunt_class"] == "bunt_in_play")].drop(columns="xwoba").merge(feats[PA_KEY + ["xwoba", "b_f"]], on=PA_KEY)
    f["fair"] = (bunt_class(f["events"].to_numpy()) == "safe").astype(int)
    f["eta"] = (adj["strategic"] * (f["alignment"] == "Strategic") + adj["beta"] * (f["speed"] - adj["mean_speed"]) + dep["per_ft"]
                * np.array([third_base_depth(st, v, x, b, dep) for st, v, x, b in zip(f["base_out_start"], f["speed"], f["xwoba"], f["b_f"])]))
    tau = json.loads((config.W200_DIR / "bunt_safe_skill.json").read_text())["tau"]
    rows["theta_safe"] = normal_posterior(s, tag(f[f["season"] == config.MDP_SEASON].reset_index(drop=True)), rows,
                                          f[f["season"].isin(config.SIM_FIT_SEASONS)].reset_index(drop=True), base, tau) - base

    pri = json.loads((config.PHASE3_RESULTS_DIR / "power_lineup_fit.json").read_text())["barrel_prior"]
    old = contact(config.SIM_FIT_SEASONS).groupby("batter")[["tracked", "is_barrel"]].sum().reindex(rows["batter"]).fillna(0.0).to_numpy()
    new = tag(contact((config.MDP_SEASON,)))
    c = np.zeros((len(rows), 2))
    np.add.at(c, new["row"].to_numpy(), new[["tracked", "is_barrel"]].to_numpy(float))
    before = np.concatenate([np.zeros((1, 2)), np.cumsum(c, axis=0)])
    tot = old + before[np.arange(len(rows))] - before[rows["first_row"].to_numpy()]
    rows["barrel"] = (tot[:, 1] + pri["k"] * pri["mu"]) / (tot[:, 0] + pri["k"])

    # block 0 = the saved entering-2026 inputs. A hitter whose first PA with a speed came later can differ in xwOBA, shifts and b_f
    b0 = rows[rows["block"] == 0].set_index("batter").loc[hit["batter"]]
    same = np.abs(b0["xwoba"].to_numpy() - hit["xwoba"].to_numpy()) < 1e-9
    diff = {"hitters": len(hit), "same_xwoba": int(same.sum())}
    for c_ in ("theta_fair", "barrel"):
        diff[c_] = float(np.abs(b0[c_].to_numpy() - hit[c_].to_numpy()).max())
    diff["theta_safe"] = float(np.abs(b0["theta_safe"].to_numpy() - own["theta_safe"].to_numpy()).max())
    diff["b_f"] = float(np.abs(b0["b_f"].to_numpy() - hit["b_f_start"].to_numpy())[same].max())
    for c_ in ("theta_swing", "theta_result"):
        diff[c_] = float(np.abs(np.vstack(b0[c_]) - np.vstack(hit[c_]))[same].max())
    last = rows.groupby("batter").tail(1).set_index("batter").loc[hit["batter"]]
    move = {c_: {"median_abs": float(np.median(np.abs(last[c_].to_numpy() - b0[c_].to_numpy()))), "max_abs": float(np.abs(last[c_].to_numpy() - b0[c_].to_numpy()).max())}
            for c_ in ("xwoba", "theta_fair", "theta_safe", "barrel", "b_f")}
    rows.drop(columns="first_row").to_parquet(config.ROLLING_INPUTS_FILE, index=False)
    out = {"decision": "D261", "block_pas": config.ROLLING_BLOCK_PAS, "hitter_blocks": len(rows), "pas": len(pa), "block0_vs_saved_max_abs_difference": diff,
           "first_to_last_block_change": move}
    (config.PHASE3_RESULTS_DIR / "rolling_inputs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
