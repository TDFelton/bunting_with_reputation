"""Phase 8 (D268, item 5): every figure that could be relevant to the report, as static PNGs in results/final/ (Thomas picks).

Reads only files that other scripts wrote (results/phase3, phase4, phase7, phase8; data/derived MDP inputs). Writes results/final/fig_*.png and
results/final/figures.md, a list of the figures with what each shows and where its numbers come from. Phase 4 and 7 figures are copied in.
Usage: python scripts/phase8_figures.py
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import BASE_OUT_STATES  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, GRAY = "#257de0", "#e5732e", "#9c9c9c"         # full credit, own record, real
PCOLS = ["#f4f4f4", "#86b6ef", ORANGE, "#0d366b"]                     # policy map: neither, myopic only, optimal only, both
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#86b6ef", BLUE, "#0d366b"])
P3, P8, OUT = config.PHASE3_RESULTS_DIR, config.PHASE8_RESULTS_DIR, config.FINAL_RESULTS_DIR
FULL, OWN = "depth35_full_pl200_no3", "depth35_skill_pl200_no3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "legend.frameon": False})
LIST = []


def save(fig, name: str, what: str, source: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    LIST.append((name, what, source))


def title(fig, text: str) -> None:
    """D294: no figure titles (Thomas); the LaTeX caption (scripts/make_overleaf.py) carries what the title said. Kept as a record."""
    return None


def grid_y(a) -> None:
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)


def players() -> pd.DataFrame:
    return pd.read_csv(P8 / "player_table.csv", encoding="utf-8-sig")


def short(name: str) -> str:
    last, _, first = name.partition(", ")
    return f"{first[:1]}. {last}" if first else name


# --- the advice -------------------------------------------------------------------------------------------------------------
# D295: the final figures show only the final model (full credit); own record is dropped from every plot (Thomas: the paper does not
# use it). Loops over (axis, version) pairs are kept with one entry so the old two-version code stays readable.
def rates_vs_real() -> None:
    t = players()
    t = t[t["pas_2026"] >= config.BUNT_CAP_MIN_PAS]
    fig, a0 = plt.subplots(figsize=(6.5, 4.8))
    ax = [a0]
    for a, k, c, lab in ((ax[0], "full", BLUE, "Full credit"),):
        a.plot([0, .2], [0, .2], color=GRID, lw=1, zorder=0)
        a.scatter(t["real_rate_2026"] * 100, t[f"rate_{k}"] * 100, s=14, color=c, alpha=.6, edgecolor="white", linewidth=.4)
        lbl = t[t["named"] & ((t[f"rate_{k}"] > .1) | (t["real_rate_2026"] > .09))].sort_values(f"rate_{k}", ascending=False)
        placed = []                                                         # (x, y) of labels already drawn, in data units (%)
        for _, r in lbl.iterrows():
            x, y = r["real_rate_2026"] * 100, r[f"rate_{k}"] * 100
            ly = y
            while any(abs(ly - py) < .55 and abs(x - px) < 2.6 for px, py in placed):   # nudge down until clear of earlier labels
                ly -= .55
            placed.append((x, ly))
            a.annotate(short(r["name"]), (x, y), xytext=(x + .25, ly), fontsize=6.5, color=MUTED, va="center",
                       arrowprops=dict(arrowstyle="-", color=GRID, lw=.6) if abs(ly - y) > .3 else None)
        rho = t[f"rate_{k}"].corr(t["real_rate_2026"], method="spearman")
        a.text(.98, .5, f"Spearman rank correlation {rho:.2f}", transform=a.transAxes, ha="right", va="center", fontsize=8, color=MUTED)
        a.set_xlabel("Real 2026 bunt-attempt rate (%)")
        grid_y(a)
    ax[0].set_ylabel("Advised long-run bunt rate (%)")
    title(fig, f"Advised vs. real bunt rates, {len(t)} hitters with 200+ PAs in 2026 (grey line: equal)")
    save(fig, "fig_rates_vs_real", "Each regular's advised long-run bunt rate (entering 2026) against his real 2026 rate, both versions.",
         "results/phase8/player_table.csv")


def rates_by_speed() -> None:
    t = players()
    b = pd.cut(t["speed"], [0, 26, 27, 28, 29, 30, 40], labels=["<26", "26-27", "27-28", "28-29", "29-30", "30+"])
    g = t.groupby(b, observed=True).agg(n=("batter", "size"), full=("rate_full", "mean"), own=("rate_own", "mean"), real=("real_rate_2026", "mean"))
    fig, a = plt.subplots(figsize=(7.5, 4))
    x, w = np.arange(len(g)), .36
    for j, (c, col, lab) in enumerate((("full", BLUE, "Advised (model)"), ("real", GRAY, "Real 2026"))):
        a.bar(x + (j - .5) * w, g[c] * 100, w - .03, color=col, label=lab)
    a.set_xticks(x, [f"{i}\n({n} hitters)" for i, n in zip(g.index, g["n"])])
    a.set_xlabel("Sprint speed (ft/s)")
    a.set_ylabel("Mean bunt rate (%)")
    grid_y(a)
    a.legend(loc="upper left")
    title(fig, "Advised and real bunt rates by sprint speed, all 612 hitters")
    save(fig, "fig_rates_by_speed", "Mean advised rate (both versions) and real 2026 rate by sprint-speed band.", "results/phase8/player_table.csv")


def planning_value_hist() -> None:
    t = players()
    fig, a0 = plt.subplots(figsize=(6.5, 3.8))
    ax = [a0]
    for a, k, c, lab in ((ax[0], "full", BLUE, "Full credit"),):
        v = t[f"planning_value_{k}"]
        a.hist(v, bins=np.arange(0, max(3.8, v.max()) + .1, .1), color=c, edgecolor="white", linewidth=.5)
        a.axvline(v.median(), color=INK, lw=1, ls="--")
        a.annotate(f"median {v.median():.2f}", (v.median(), a.get_ylim()[1] * .9), xytext=(4, 0), textcoords="offset points", fontsize=8)
        a.set_xlabel("Planning value: optimal − myopic (runs per 600 PAs)")
        grid_y(a)
    ax[0].set_ylabel("Hitters")
    title(fig, "What planning for reputation is worth, 612 hitters")
    save(fig, "fig_planning_value_hist", "Distribution of the planning value (optimal minus myopic, both capped) across hitters, both versions.",
         "results/phase8/player_table.csv")


def h1_groups() -> None:
    h = json.loads((P8 / "h1.json").read_text())["all_612"]
    order = ["fast, low xwOBA", "fast, high xwOBA", "slow, low xwOBA", "slow, high xwOBA"]
    fig, a0 = plt.subplots(figsize=(6.5, 3.8))
    ax = [a0]
    for a, k, c, lab in ((ax[0], "full", BLUE, "Full credit"),):
        g = h[k]["groups"]
        a.bar(range(4), [g[o]["share_meaningful"] * 100 for o in order], color=c, width=.6)
        for i, o in enumerate(order):
            a.annotate(f"median {g[o]['median']:.2f}\n{g[o]['hitters']:.0f} hitters", (i, g[o]["share_meaningful"] * 100), ha="center",
                       xytext=(0, 3), textcoords="offset points", fontsize=7, color=MUTED)
        a.set_xticks(range(4), [o.replace(", ", "\n") for o in order])
        a.set_ylim(0, 100)
        grid_y(a)
    ax[0].set_ylabel(f"Hitters with planning value ≥ {config.PLANNING_MEANINGFUL} (%)")
    title(fig, "H1: is planning worth something only for fast, low-xwOBA hitters? (split at the medians)")
    save(fig, "fig_h1_groups", f"Share of hitters whose planning value is at least {config.PLANNING_MEANINGFUL} runs per 600 PAs, by speed and xwOBA half.",
         "results/phase8/h1.json")


def maps() -> None:
    m = pd.read_csv(P8 / "map.csv")
    for col, lab, unit, vmax in (("rate", "Advised long-run bunt rate", "%", None), ("planning_value", "Planning value", "runs per 600 PAs", None)):
        fig, a0 = plt.subplots(figsize=(6, 4), layout="constrained")
        ax = [a0]
        vals = m.loc[m["version"] == "full", col] * (100 if col == "rate" else 1)
        top = vmax or float(vals.max())
        for a, k, name in ((ax[0], "full", "Full credit"),):
            p = m[m["version"] == k].pivot(index="speed", columns="xwoba", values=col) * (100 if col == "rate" else 1)
            im = a.imshow(p.to_numpy(), origin="lower", cmap=SEQ, vmin=0, vmax=top, aspect="auto")
            for i in range(p.shape[0]):
                for j in range(p.shape[1]):
                    v = p.iloc[i, j]
                    a.text(j, i, f"{v:.1f}" if col == "rate" else f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                           color="white" if v > .55 * top else INK)
            a.set_xticks(range(p.shape[1]), [f"{x:.2f}" for x in p.columns])
            a.set_yticks(range(p.shape[0]), [f"{s:.0f}" for s in p.index])
            a.set_xlabel("xwOBA")
        ax[0].set_ylabel("Sprint speed (ft/s)")
        fig.colorbar(im, ax=ax, label=f"{lab} ({unit})")
        title(fig, f"{lab} for made-up hitters by speed and xwOBA (lineup slot {config.MAP_SLOT}, starting b_f = league rate)")
        save(fig, f"fig_map_{col}", f"{lab} on a speed x xwOBA grid of made-up hitters, both versions.", "results/phase8/map.csv")


def sensitivity() -> None:
    s = json.loads((P8 / "sensitivity.json").read_text())["by"]
    cuts = [0.0, *config.PHASE8_BUNT_CUTS]
    names = ["base"] + [f"cut_{c}" for c in config.PHASE8_BUNT_CUTS]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for k, c, lab in (("full", BLUE, "Full credit"),):
        for a, key, f in ((ax[0], "mean_rate", 100), (ax[1], "hitters_any_bunting", 1), (ax[2], "median_planning_value", 1)):
            a.plot(cuts, [s[f"{k}/{n}"][key] * f for n in names], marker="o", ms=5, color=c, lw=2, label=lab)
    for a, yl in zip(ax, ("Mean advised rate (%)", "Hitters advised to bunt at all", "Median planning value (runs / 600 PAs)")):
        a.set_xlabel("Runs taken off every bunt's value")
        a.set_ylabel(yl)
        a.set_ylim(bottom=0)
        grid_y(a)
    title(fig, "If bunts are worth less than estimated (hitters pick their spots, so real bunts may flatter the bunt)")
    save(fig, "fig_sensitivity_bunt_cut", "Mean advised rate, hitters advised to bunt, and median planning value as every bunt's value is cut by 0.01-0.035 runs.",
         "results/phase8/sensitivity.json")
    t = players()
    t = t[t["named"]].sort_values("rate_full")
    fig, a = plt.subplots(figsize=(7.5, 7.5))
    y = np.arange(len(t))
    cols = [("rate_full", "Approved model", BLUE)] + [(f"rate_full_cut_{c}", f"Bunts worth {c} less", sh) for c, sh in
                                                       zip(config.PHASE8_BUNT_CUTS, ("#5598e7", "#86b6ef", "#c2d9f6"))]
    for k, (col, lab, sh) in enumerate(cols):
        a.scatter(t[col] * 100, y, color=sh, s=26, label=lab, zorder=3 - k * .1, edgecolor=INK if k == 0 else "none", linewidth=.3)
    a.scatter(t[f"rate_full_gamma_{config.GAMMA_ROBUST}"] * 100, y, marker="|", color=INK, s=60, label=f"γ = {config.GAMMA_ROBUST}")
    a.set_yticks(y, t["name"].map(short))
    a.set_xlabel("Advised long-run bunt rate, full credit (%)")
    a.grid(axis="x", color=GRID, lw=.8)
    a.legend(loc="lower right", fontsize=7.5)
    title(fig, "The 30 hitters under each sensitivity check")
    save(fig, "fig_sensitivity_30_hitters", "Each of the 30 hitters' full-credit rate under the approved model, the three bunt cuts and gamma = 0.995.",
         "results/phase8/player_table.csv")


def gamma_check() -> None:
    s = json.loads((P8 / "sensitivity.json").read_text())["by"]
    g = f"gamma_{config.GAMMA_ROBUST}"
    rows = [(k, s[f"{k}/base"], s[f"{k}/{g}"]) for k in ("full", "own")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, key, f, yl in ((ax[0], "mean_rate", 100, "Mean advised rate (%)"), (ax[1], "cap_binding", 1, "Hitters held by the cap"),
                          (ax[2], "median_planning_value", 1, "Median planning value (runs / 600 PAs)")):
        for j, (k, b, x) in enumerate(rows):
            a.bar([j * 3, j * 3 + 1], [b[key] * f, x[key] * f], color=[BLUE if k == "full" else ORANGE, "#c2d9f6" if k == "full" else "#f6cdb2"])
        a.set_xticks([0, 1, 3, 4], ["full\nγ 0.999", "full\nγ 0.995", "own\nγ 0.999", "own\nγ 0.995"])
        a.set_ylabel(yl)
        grid_y(a)
    title(fig, "Discount factor: γ = 0.999 (approved) vs. 0.995 (a shorter horizon, about 200 PAs)")
    save(fig, "fig_sensitivity_gamma", "Mean advised rate, cap-bound hitters and median planning value at gamma 0.999 vs. 0.995.", "results/phase8/sensitivity.json")


# --- the 30 hitters and the rolling test ----------------------------------------------------------------------------------------
def thirty() -> None:
    h = pd.read_csv(P3 / "rolling_test_hitters.csv", encoding="utf-8-sig")
    h = h[h["named"]].sort_values("mean_full")
    fig, a0 = plt.subplots(figsize=(6.5, 7.5))
    ax = [a0, a0]                                                            # one panel; ax[1] is the same axis (legend)
    y = np.arange(len(h))
    for a, k, c, lab in ((ax[0], "full", BLUE, "Full credit"),):
        a.hlines(y, h[f"low_{k}"] * 100, h[f"high_{k}"] * 100, color=c, lw=4, alpha=.35, label="Range over 2026 (10-PA updates)")
        a.scatter(h[f"mean_{k}"] * 100, y, color=c, s=26, zorder=3, label="2026 average")
        a.scatter(h["real_2026"] * 100, y, marker="x", color=INK, s=22, zorder=4, label="Real 2026")
        a.set_xlabel("Bunt rate (%)")
        a.grid(axis="x", color=GRID, lw=.8)
    ax[0].set_yticks(y, h["name"].map(short))
    ax[1].legend(loc="lower right", fontsize=7.5)
    title(fig, "The 30 hitters: advised rate through 2026 (inputs updated every 10 PAs) and what they really did")
    save(fig, "fig_30_hitters", "Each of the 30 hitters' advised rate through 2026 (average and range, rolling test) beside his real 2026 rate.",
         "results/phase3/rolling_test_hitters.csv")


def rolling_gain() -> None:
    r = json.loads((P3 / "rolling_test.json").read_text())["full"]["gain_of_rolling_by_stage"]
    lab = {"from_pa_0": "PAs 1-100", "from_pa_100": "101-200", "from_pa_200": "201-300", "from_pa_300": "301+"}
    fig, a = plt.subplots(figsize=(6.5, 3.6))
    m = np.array([r[k]["mean"] for k in lab]) * 1e4
    e = np.array([r[k]["se"] for k in lab]) * 1e4 * 1.96
    a.bar(range(4), m, color=BLUE, width=.6)
    a.errorbar(range(4), m, yerr=e, fmt="none", ecolor=INK, capsize=4, lw=1)
    a.axhline(0, color=MUTED, lw=.8)
    a.set_xticks(range(4), [f"{v}\n({r[k]['batters']} hitters)" for k, v in lab.items()])
    a.set_xlabel("Hitter's PAs so far in 2026")
    a.set_ylabel("Drop in squared error per swing PA (× 10⁻⁴)")
    grid_y(a)
    title(fig, "Updating inputs every 10 PAs: how much better swing values get (95% intervals)")
    save(fig, "fig_rolling_gain", "Gain in squared error of swing-PA run values from updating inputs during 2026, by how far into his season the hitter is.",
         "results/phase3/rolling_test.json")


# --- opponents and the model's pieces ---------------------------------------------------------------------------------------
def opponents() -> None:
    def bin_label(s: str) -> str:                                           # "(0.005, 0.01]" -> "0.005-\n0.01"; the open top bin -> "> 0.1"
        lo, hi = s.strip("([])").split(", ")
        return f"> {float(lo):g}" if float(hi) >= 1 else f"{max(float(lo), 0):g}-\n{float(hi):g}"

    g = json.loads((P3 / f"validation_gate_{FULL}.json").read_text())["alignment_by_b_f_bin"]
    z = json.loads((config.W200_DIR / "test3_one_belief.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    a = ax[0]
    a.plot(range(len(g)), [x["actual"] * 100 for x in g], marker="o", color=GRAY, lw=2, label="Real 2026")
    a.plot(range(len(g)), [x["model"] * 100 for x in g], marker="o", color=BLUE, lw=2, label="Model")
    a.set_xticks(range(len(g)), [bin_label(x["b_f"]) for x in g], fontsize=7)
    a.set_xlabel("Opponent belief b_f (last-200-PA bunt share)")
    a.set_ylabel("Strategic alignment (% of PAs)")
    a.set_title("Defense: alignment")
    a.legend()
    grid_y(a)
    a = ax[1]
    bins = z["by_b_f_bin_2026"]
    a.plot(range(len(bins)), [x["actual"]["Heart"] * 100 for x in bins], marker="o", color=GRAY, lw=2, label="Real 2026")
    a.plot(range(len(bins)), [x["predicted"]["Heart"] * 100 for x in bins], marker="o", color=BLUE, lw=2, label="Model")
    a.set_xticks(range(len(bins)), [bin_label(x["bin"]) for x in bins], fontsize=7)
    a.set_xlabel("Opponent belief b_f")
    a.set_ylabel("Pitches in the heart of the zone (%)")
    a.set_title("Pitchers: heart-zone share, 2026 (held out)")
    grid_y(a)
    a = ax[2]                                     # D291: the same plot on the zone model's 2023-25 fit seasons (D288's numbers)
    rows = json.loads((config.RESULTS_DIR / "final" / "zone_calibration.json").read_text())["2023-2025 (fit seasons, 2026 definition)"]["by_bin"]
    a.plot(range(len(rows)), [x["real"] for x in rows], marker="o", color=GRAY, lw=2, label="Real 2023–25")
    a.plot(range(len(rows)), [x["model"] for x in rows], marker="o", color=BLUE, lw=2, label="Model")
    a.set_xticks(range(len(rows)), [bin_label(x["bin"]) for x in rows], fontsize=7)
    a.set_xlabel("Opponent belief b_f")
    a.set_ylabel("Pitches in the heart of the zone (%)")
    a.set_title("Pitchers: heart-zone share, 2023–25 (fit)")
    a.legend()
    grid_y(a)
    lo = min(ax[1].get_ylim()[0], ax[2].get_ylim()[0]); hi = max(ax[1].get_ylim()[1], ax[2].get_ylim()[1])
    ax[1].set_ylim(lo, hi); ax[2].set_ylim(lo, hi)            # one scale, so the 2026 gap shows against the fit seasons
    title(fig, "How opponents respond to a hitter's bunting reputation")
    save(fig, "fig_opponent_responses", "Model vs. real by belief bin: Strategic alignment (2026) and heart-zone pitch share in held-out 2026 and in the 2023-25 fit seasons.",
         "results/phase3/validation_gate_*.json, results/phase3/w200/test3_one_belief.json, results/final/zone_calibration.json")


def bunt_edge(names=("Raley, Luke", "Hamilton, David", "Turner, Trea")) -> None:
    inp = np.load(config.MDP_INPUTS_FILE[FULL])
    h = pd.read_parquet(config.MDP_HITTERS_FILE[FULL])
    g = inp["b_grid"]
    fig, ax = plt.subplots(1, len(names), figsize=(12, 3.6), sharey=True)
    for a, n in zip(ax, names):
        i = int(np.flatnonzero(h["name"] == n)[0])
        for st, c, lab in (("___ 0", BLUE, "Bases empty, 0 out"), ("1__ 0", ORANGE, "Runner on first, 0 out"), ("12_ 0", GRAY, "First and second, 0 out")):
            s = BASE_OUT_STATES.index(st)
            a.plot(g * 100, inp["rewards"][i, s, :, 0, 1] - inp["rewards"][i, s, :, 0, 0], color=c, lw=2, label=lab)
        a.axhline(0, color=MUTED, lw=.8)
        a.set_xlim(0, 30)
        a.set_title(short(n))
        a.set_xlabel("Opponent belief b_f (%)")
        grid_y(a)
    ax[0].set_ylabel("Bunt minus swing, this PA (runs)")
    ax[0].legend(fontsize=7.5)
    title(fig, "A bunt's immediate edge falls as the reputation grows (Normal alignment, full credit)")
    save(fig, "fig_bunt_edge_vs_belief", "Expected runs of a bunt minus a swing in three situations, as the opponent's belief rises, for three hitters.",
         "data/derived/mdp_inputs_depth35_full_pl200.npz")


def policy_map(name="Raley, Luke") -> None:
    pol = np.load(config.version_file(config.POLICIES_NPZ, FULL))
    h = pd.read_parquet(config.MDP_HITTERS_FILE[FULL])
    inp = np.load(config.MDP_INPUTS_FILE[FULL])
    i = int(np.flatnonzero(h["name"] == name)[0])
    g = inp["b_grid"]
    seen = set()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for a, f, lab in ((ax[0], 0, "Normal alignment"), (ax[1], 1, "Strategic alignment")):
        opt = pol["pi"][i][:, :, f]
        R = inp["rewards"][i][:, :, f]
        my = (R[..., 1] > R[..., 0] + config.DP_TIE_TOL).astype(float) * np.array([s not in config.no_bunt_states(FULL) for s in BASE_OUT_STATES])[:, None]
        code = (opt > 0).astype(int) * 2 + (my > 0).astype(int)              # 0 neither, 1 myopic only, 2 optimal only, 3 both
        seen |= set(np.unique(code[:, g <= .3]).tolist())
        a.imshow(code, aspect="auto", interpolation="nearest", cmap=matplotlib.colors.ListedColormap(PCOLS),
                 vmin=-.5, vmax=3.5, extent=(g[0] * 100 - .25, g[-1] * 100 + .25, len(BASE_OUT_STATES) - .5, -.5))
        a.set_xlim(0, 30)
        a.set_title(lab)
        a.set_xlabel("Opponent belief b_f (%)")
    ax[0].set_yticks(range(len(BASE_OUT_STATES)), BASE_OUT_STATES, fontsize=6.5)
    ax[0].set_ylabel("Runners (1st, 2nd, 3rd) and outs")
    from matplotlib.patches import Patch
    names = {3: "Both bunt", 2: "Only the optimal plan bunts", 1: "Only the myopic rule bunts", 0: "Neither"}
    ax[1].legend(handles=[Patch(color=PCOLS[c], label=names[c]) for c in (3, 2, 1, 0) if c in seen], loc="lower right", fontsize=7.5, frameon=True)
    bind = bool(pd.read_csv(config.version_file(config.POLICIES_CSV, FULL)).set_index("batter").loc[h["batter"][i], "cap_binding"])
    title(fig, f"{short(name)}: where the optimal plan and the myopic rule bunt (full credit; "
               + ("optimal plan at the cap's bunt price)" if bind else "the season cap does not bind for him)"))
    save(fig, f"fig_policy_{name.split(',')[0].lower()}", "One hitter's bunt decision by base-out state and belief: optimal plan vs. myopic rule.",
         f"data/derived/policies_{FULL}.npz, mdp_inputs")


def validation() -> None:
    h = pd.read_csv(P3 / f"validation_gate_hitters_{FULL}.csv")
    h = h[h["pas"] >= config.BUNT_CAP_MIN_PAS]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    a = ax[0]
    a.scatter(h["model"], h["actual"], s=12, color=BLUE, alpha=.6, edgecolor="white", linewidth=.3)
    lim = [min(h["model"].min(), h["actual"].min()), max(h["model"].max(), h["actual"].max())]
    a.plot(lim, lim, color=GRID, lw=1, zorder=0)
    a.set_xlabel("Model: mean swing value per PA (runs)")
    a.set_ylabel("Real 2026: mean run value of his swing PAs")
    a.set_title(f"Swing values by hitter ({len(h)} with 200+ swing PAs)")
    grid_y(a)
    a = ax[1]
    a.scatter(h["actual_mean"] * 100, h["sim_mean"] * 100, s=12, color=BLUE, alpha=.6, edgecolor="white", linewidth=.3)
    m = max(h["actual_mean"].max(), h["sim_mean"].max()) * 100
    a.plot([0, m], [0, m], color=GRID, lw=1, zorder=0)
    a.set_xlabel("Real 2026: his mean b_f (%)")
    a.set_ylabel("Model: mean b_f at his real bunt rate (%)")
    a.set_title("Belief paths")
    grid_y(a)
    title(fig, "Validation on real 2026 plate appearances (grey line: equal)")
    save(fig, "fig_validation", "Validation gate: model vs. real swing values per hitter, and simulated vs. real belief paths.",
         f"results/phase3/validation_gate_hitters_{FULL}.csv")


# --- playoffs ---------------------------------------------------------------------------------------------------------------
def series_summary() -> None:
    s = pd.read_csv(config.PHASE7_RESULTS_DIR / "series.csv", encoding="utf-8-sig")
    s = s[s["pieces"] == "blend"]
    g = s.groupby(["version", "memory"])[["bunts_optimal", "bunts_season_plan", "bunts_myopic"]].mean()
    fig, a0 = plt.subplots(figsize=(6.5, 3.8))
    ax = [a0]
    for a, k, c, lab in ((ax[0], "full", BLUE, "Full credit"),):
        x = g.loc[k]
        pos = np.arange(len(x))
        a.plot(pos, x["bunts_myopic"], marker="o", color=GRAY, lw=1.5, ls=":", label="Myopic (bunts whenever it pays now)")
        a.plot(pos, x["bunts_season_plan"], marker="o", color=MUTED, lw=1.5, ls="--", label="Season plan (as if it never ended)")
        a.plot(pos, x["bunts_optimal"], marker="o", color=c, lw=2, label="Optimal series plan")
        a.set_xticks(pos, [f"{m}" for m in x.index])
        a.set_xlabel("PAs the opponent remembers")
        a.set_ylim(bottom=0)
        grid_y(a)
    ax[0].set_ylabel("Expected bunts in a 28-PA series")
    ax[0].legend(fontsize=7.5)
    title(fig, "Playoff series: bunts per series by plan and opponent memory, mean of 30 hitters")
    save(fig, "fig_series_bunts", "Expected bunts in a 28-PA series under the optimal, season and myopic plans, by memory, both versions.",
         "results/phase7/series.csv")


def copies() -> None:
    for src in sorted(config.PHASE7_RESULTS_DIR.glob("fig_*.png")):
        shutil.copy2(src, OUT / src.name)
        LIST.append((src.stem, "Phase 7 figure (see reports/phase_7.md).", f"results/phase7/{src.name}"))
    for src in sorted((config.RESULTS_DIR / "phase4").glob(f"fig_*{FULL}.png")):
        shutil.copy2(src, OUT / src.name)
        LIST.append((src.stem, "Phase 4 figure, final model (see reports/phase_4.md).", f"results/phase4/{src.name}"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (rates_vs_real, rates_by_speed, planning_value_hist, h1_groups, maps, sensitivity, gamma_check, thirty, rolling_gain, opponents,
              bunt_edge, policy_map, validation, series_summary, copies):
        f()
        print("done", f.__name__, flush=True)
    lines = ["# Figures for the report", "", "Written by `scripts/phase8_figures.py`. Each PNG is static; numbers come from the file named.", "",
             "| Figure | What it shows | Numbers from |", "|---|---|---|"]
    lines += [f"| `{n}.png` | {w} | `{s}` |" for n, w, s in LIST]
    (OUT / "figures.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(LIST), "figures")


if __name__ == "__main__":
    main()
