"""Phase 7 figures (static PNGs), from results/phase7/series_by_pa.csv, series.csv and data/derived/series_policies.npz.

fig_bunts_by_pa.png      mean P(bunt) at each PA of the series, over the 30 hitters: the optimal plan (knows the series ends) and the season
                         plan (as if it never ended). One panel per opponent memory, full credit and own record
fig_plan_<name>.png      one hitter's optimal plan: share of his situations (base-out, alignment; weighted by how often they come up at that
                         belief) in which he bunts, by PAs remaining and the opponent's belief b_f
Usage: python scripts/phase7_figures.py --batter 664761
"""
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

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
D = config.PHASE7_RESULTS_DIR
MEMORIES = (*config.SERIES_MEMORIES, config.SERIES_MEMORY_REF)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def by_pa() -> None:
    b = pd.read_csv(D / "series_by_pa.csv").groupby(["version", "memory", "plan", "pa"])["p_bunt"].mean()
    # D295: full credit (the final model) only; own record dropped from the figure. ax stays 2-D so the indexing below is unchanged.
    fig, ax = plt.subplots(1, len(MEMORIES), figsize=(13, 2.9), sharex=True, sharey="row", squeeze=False)
    for r, (t, name) in enumerate((("full", "Full credit"),)):
        for c, n in enumerate(MEMORIES):
            a = ax[r, c]
            a.grid(axis="y", color=GRID, lw=0.8)
            a.plot(b[t, n, "season_plan"] * 100, color=MUTED, lw=1.5, ls="--", label="Season plan (as if it never ended)")
            a.plot(b[t, n, "optimal"] * 100, color=BLUE, lw=2, label="Optimal plan (knows the series ends)")
            a.set_xticks([1, 7, 14, 21, 28])
            a.set_ylim(0, 105 * b[t].max())
            if r == 0:
                a.set_title(f"Remembers {n} PAs" + (" (season)" if n == config.SERIES_MEMORY_REF else ""), fontsize=9, color=INK)
            a.set_xlabel("PA of the series")
        ax[r, 0].set_ylabel("P(bunt), %")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    # D294: no figure title; the caption carries it.
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(D / "fig_bunts_by_pa.png", dpi=200)
    plt.close(fig)


def plan(batter: int, version: str = "full") -> None:
    s = pd.read_csv(D / "series.csv", encoding="utf-8-sig")
    name = s.loc[s["batter"] == batter, "name"].iloc[0]
    z = np.load(config.DERIVED_DIR / "series_policies.npz")
    g, cm = z["b_grid"], LinearSegmentedColormap.from_list("b", ["#ffffff", "#86b6ef", BLUE, "#0d366b"])
    top = 0.5
    fig, ax = plt.subplots(1, len(MEMORIES), figsize=(13, 3.6), sharey=True, layout="constrained")
    for a, n in zip(ax, MEMORIES):
        share = z[f"share_{batter}_{n}_{version}"]                                # (PAs remaining, belief)
        im = a.imshow(share.T * 100, origin="lower", aspect="auto", cmap=cm, vmin=0, vmax=50, interpolation="nearest",
                      extent=(0.5, share.shape[0] + 0.5, (g[0] - 0.0025) * 100, (g[-1] + 0.0025) * 100))
        a.set_ylim(0, top * 100)
        a.set_xlim(share.shape[0] + 0.5, 0.5)
        a.set_xticks([28, 21, 14, 7, 1])
        a.set_title(f"Remembers {n} PAs", fontsize=9)
        a.set_xlabel("PAs remaining")
    ax[0].set_ylabel("Opponent's belief b_f (%)")
    fig.colorbar(im, ax=ax, label="Share of his situations where he bunts (%)", extend="max")
    # D294: no figure title; the caption names the hitter and version.
    fig.savefig(D / f"fig_plan_{name.split(',')[0].lower().replace(' ', '_')}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    by_pa()
    for j, x in enumerate(sys.argv):
        if x == "--batter":
            plan(int(sys.argv[j + 1]))
