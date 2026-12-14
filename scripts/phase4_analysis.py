"""Phase 4: tables and figures from the full Q-learning run (phase4_q_learning.py). No learning happens here.

All losses are runs per 600 PAs below the optimum of the same MDP: (1 - gamma) x 600 x (V* - V), from the hitter's
entering-2026 b_f, computed exactly. Plain runs use the uncapped optimum, priced runs the optimum of the MDP with the bunt
price (D273). Means and 95% intervals (t, over the seeds) are across independent runs of one hitter.
Learned (D3, D272): loss at most LEARNED_GAP at a checkpoint and at every later one. Given per run, and for the mean curve.
Beats a fixed policy: the mean loss is below that policy's at a checkpoint and at every later one. A policy that is itself
optimal can't be beaten. Ties within TIE runs do not count as beating.
Wrong-model planners (E1): phase4_choices.wrong_models, for every hitter; plain reward only.
Writes results/phase4/: q_baselines, q_summary, q_curve_means, q_crossovers (csv), q_analysis (json), and three figures (png).
Usage: python scripts/phase4_analysis.py [--version V] [--reuse-baselines]     (reuse: skip the slow exact scoring, read its csv)
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.dp import HitterMDP  # noqa: E402
from buntrl.env import HitterEnv, load_sim  # noqa: E402
from phase4_choices import SCALE, wrong_models  # noqa: E402

TIE = config.PHASE4_TIE
BLUE, ORANGE, THIRD, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#00a888", "#0b0b0b", "#52514e", "#e1e0d9"
MYOPIC, NEVER = "myopic (sees b_f, ignores the future)", "never bunt"
UNIT = ["batter", "name", "price"]
LOOK = {"blind": (ORANGE, "Q-learning, belief-blind"), "coarse": (THIRD, "Q-learning, sees ranges of b_f"),
        "full": (BLUE, "Q-learning, sees its exact b_f")}              # drawing order; a run without the coarse learner skips it


def stays(ok: np.ndarray) -> np.ndarray:
    """Along the last axis: index of the first checkpoint from which ok holds to the end (-1 if none)."""
    tail = np.flip(np.logical_and.accumulate(np.flip(ok, -1), -1), -1)
    return np.where(tail.any(-1), tail.argmax(-1), -1)


def baselines(version: str, units: pd.DataFrame) -> pd.DataFrame:
    """Exact loss and bunt rate of every fixed policy, per unit."""
    sim, inputs = load_sim(version), dict(np.load(config.MDP_INPUTS_FILE[version]))
    rows = []
    for u in units.itertuples():
        e = HitterEnv(version, u.batter, sim, inputs)
        m, d0 = e.mdp, e.mdp.start_distribution(e.hitter["b_f_start"])
        if u.price:
            p = HitterMDP(m.R - np.array([0.0, u.price]), m.q, m.ps, m.grid, m.rho, m.gamma, m.allowed)
        else:
            p = m
        v = lambda pi: float(d0 @ p.evaluate(pi)["W"]) * SCALE
        opt = p.policy_iteration()["pi"]
        if u.price:
            new = [{"planner": n, "loss_per_600": v(opt) - v(pi), "discounted_bunt_rate": m.discounted_bunt_rate(pi, d0)}
                   for n, pi in ((MYOPIC, p.myopic()), (NEVER, p.never()))]
        else:
            new = wrong_models(e, d0, v(opt))
        new.append({"planner": "optimal", "loss_per_600": 0.0, "discounted_bunt_rate": m.discounted_bunt_rate(opt, d0)})
        rows += [{**r, "batter": u.batter, "name": u.name, "price": u.price, "value_optimal": v(opt)} for r in new]
    return pd.DataFrame(rows)


def mean_ci(x: np.ndarray) -> tuple:
    n = x.shape[0]
    return x.mean(0), student.ppf(0.975, n - 1) * x.std(0, ddof=1) / np.sqrt(n)


def analyze(t: pd.DataFrame, base: pd.DataFrame) -> tuple:
    pas = np.sort(t.pas.unique())
    at = lambda i: float(pas[i]) if i >= 0 else np.nan
    summary, curves, cross = [], [], []
    for key, u in t.groupby(UNIT):
        b = base[(base.batter == key[0]) & (base.price == key[2])].set_index("planner")
        loss = {n: g.pivot(index="seed", columns="pas", values="gap")[pas].to_numpy() for n, g in u.groupby("learner")}
        row = dict(zip(UNIT, key), optimal_rate=b.discounted_bunt_rate["optimal"], myopic_loss=b.loss_per_600[MYOPIC],
                   never_loss=b.loss_per_600[NEVER])
        for n, g in loss.items():
            last = u[(u.learner == n) & (u.pas == pas[-1])]
            m, h = mean_ci(g)
            first = stays(g <= config.LEARNED_GAP)
            row |= {f"{n}_loss": m[-1], f"{n}_loss_ci": h[-1], f"{n}_rate": last.bunt_rate.mean(), f"{n}_agreement": last.agreement.mean(),
                    f"{n}_runs_learned": int((first >= 0).sum()), f"{n}_mean_learned_at": at(stays(m <= config.LEARNED_GAP)),
                    f"{n}_best_checkpoint_loss": m.min()}
            if key[2]:
                row[f"{n}_below_capped_optimum"] = last.gap_capped.mean()
            curves += [dict(zip(UNIT, key), learner=n, pas=p, loss=x, ci=c) for p, x, c in zip(pas, m, h)]
            for pl in b.index.drop("optimal"):
                cross.append(dict(zip(UNIT, key), learner=n, planner=pl, planner_loss=b.loss_per_600[pl],
                                  beaten_from_pas=at(stays(m < b.loss_per_600[pl] - TIE)),
                                  clearly_better_at_end=bool(m[-1] + h[-1] < b.loss_per_600[pl] - TIE),
                                  clearly_worse_at_end=bool(m[-1] - h[-1] > b.loss_per_600[pl] + TIE)))
        for x, y in combinations([n for n in LOOK if n in loss], 2):           # independent runs, so the paired SE is fair
            d, h = mean_ci(loss[x][:, -1:] - loss[y][:, -1:])
            row |= {f"{x}_minus_{y}": d[0], f"{x}_minus_{y}_ci": h[0]}
        summary.append(row)
    return pd.DataFrame(summary), pd.DataFrame(curves), pd.DataFrame(cross), pas


def shown(d) -> list:
    return [(n, v) for n, v in LOOK.items() if (d.learner == n).any()]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=2)


def fig_curves(s, c, version, priced, path):
    s = s[(s.price > 0) == priced].sort_values("myopic_loss", ascending=False)
    cols = 4 if priced else 6
    rows = int(np.ceil(len(s) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.45 * cols, 1.95 * rows + 1.1), sharex=True, sharey=True, squeeze=False)
    for ax, u in zip(axes.flat, s.itertuples()):
        style(ax)
        for n, (col, lab) in shown(c):
            g = c[(c.batter == u.batter) & (c.price == u.price) & (c.learner == n)]
            ax.fill_between(g.pas / 1e6, g.loss - g.ci, g.loss + g.ci, color=col, alpha=0.2, lw=0)
            ax.plot(g.pas / 1e6, g.loss, color=col, lw=2, label=lab)
        ax.axhline(u.never_loss, color=MUTED, lw=1.2, ls=(0, (1, 1.5)), label="Never bunt (starting point)")
        ax.axhline(u.myopic_loss, color=INK, lw=1.2, ls=(0, (5, 2)), label="Short-sighted policy")
        ax.set(xscale="log", ylim=(0, 4))
        ax.set_title(f"{u.name.split(',')[0]} (optimal {u.optimal_rate:.0%})", fontsize=9, color=INK, loc="left")
    for ax in axes.flat[len(s):]:
        ax.set_visible(False)
    axes[0, 0].set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    fig.supxlabel("Plate appearances practiced, millions (log scale)", fontsize=10, color=INK)
    fig.supylabel("Runs per 600 PAs below the optimum", fontsize=10, color=INK)
    hd, lb = axes[0, 0].get_legend_handles_labels()
    # D294: no figure title; the caption says "mean of 20 runs, 95% bands, y-axis cut at 4".
    fig.legend(hd[::-1], lb[::-1], loc="upper center", ncol=5 if not priced else 3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0.012, 0, 1, 0.985 if not priced else 0.955))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_final(s, version, path):
    s = s[s.price == 0].sort_values("myopic_loss").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 10))
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    y = np.arange(len(s))
    ax.axvspan(0, config.LEARNED_GAP, color=GRID, alpha=0.6, lw=0, label=f"“Learned” (within {config.LEARNED_GAP})")
    ax.plot(s.never_loss, y, "|", color=MUTED, ms=11, mew=1.6, label="Never bunt")
    ax.plot(s.myopic_loss, y, "D", mfc="white", mec=INK, ms=6, label="Short-sighted policy")
    look = [(n, v) for n, v in LOOK.items() if f"{n}_loss" in s]
    for (n, (col, lab)), dy in zip(look, np.linspace(-0.13, 0.13, len(look)) * (len(look) - 1)):
        ax.errorbar(s[f"{n}_loss"], y + dy, xerr=s[f"{n}_loss_ci"], fmt="o", color=col, ms=6, lw=1.5, label=lab)
    ax.set_yticks(y, [f"{n}  ({r:.0%})" for n, r in zip(s.name, s.optimal_rate)], color=INK)
    ax.set_ylim(-0.7, len(s) - 0.3)
    ax.set_xlabel("Runs per 600 PAs below the optimum after 100 million PAs (20 runs, 95% CI)", color=INK)
    # D294: no figure title; the caption carries it.
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_planners(x, pas, names, version, path):
    """Share of hitters for whom the full learner's mean loss is, and stays, below each planner's."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, (pl, lab) in zip(axes.flat, names.items()):
        style(ax)
        for n, (col, curve) in shown(x):
            g = x[(x.price == 0) & (x.learner == n) & (x.planner == pl)]
            ax.step(pas / 1e6, [(g.beaten_from_pas <= p).sum() for p in pas], where="post", color=col, lw=2,
                    label=curve)
        ax.set_title(f"{lab}\n(median loss {g.planner_loss.median():.2f})", fontsize=9, color=INK, loc="left")
        ax.set(xscale="log", ylim=(0, len(g)))
    axes[0, 0].set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    fig.supxlabel("Plate appearances practiced, millions (log scale)", fontsize=10, color=INK)
    fig.supylabel(f"Hitters (of {len(g)}) where learning is ahead for good", fontsize=10, color=INK)
    hd, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(hd[::-1], lb[::-1], loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))   # D294: no title
    fig.tight_layout(rect=(0.012, 0, 1, 0.965))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(version: str) -> None:
    f = lambda stem, ext: config.PHASE4_RESULTS_DIR / f"{stem}_{version}.{ext}"
    t = pd.read_csv(config.version_file(config.Q_CURVES_CSV, version))
    assert not t.duplicated(["batter", "price", "learner", "seed", "pas"]).any()
    assert (t.groupby(["batter", "price", "learner"]).size() == len(config.SEEDS) * t.pas.nunique()).all() and t.gap.min() > -1e-6
    base = pd.read_csv(f("q_baselines", "csv")) if "--reuse-baselines" in sys.argv else baselines(version, t[UNIT].drop_duplicates())
    s, c, x, pas = analyze(t, base)
    for d, stem in ((base, "q_baselines"), (s, "q_summary"), (c, "q_curve_means"), (x, "q_crossovers")):
        d.to_csv(f(stem, "csv"), index=False)
    fig_curves(s, c, version, False, f("fig_learning_curves", "png"))
    if (s.price > 0).any():
        fig_curves(s, c, version, True, f("fig_learning_curves_priced", "png"))
    fig_final(s, version, f("fig_final_losses", "png"))
    slow = f"memory: rho x {1 / 3:.2f}"
    fig_planners(x, pas, {"response x 0": "Assumes no response", "response x 0.5": "Assumes half the response",
                          "response x 2": "Assumes double the response", slow: "Assumes memory 3x longer",
                          MYOPIC: "Short-sighted, right model", NEVER: "Never bunt"}, version, f("fig_wrong_models", "png"))
    out = {"version": version, "runs": int(t.groupby(["batter", "price", "learner", "seed"]).ngroups)}
    for tag, g in (("plain", s[s.price == 0]), ("priced", s[s.price > 0])):
        o = {"hitters": len(g), "median_loss_never": g.never_loss.median(), "median_loss_myopic": g.myopic_loss.median()}
        kinds = [n for n in LOOK if f"{n}_loss" in g]
        for n in kinds:
            o[n] = {"mean_loss": g[f"{n}_loss"].mean(), "median_loss": g[f"{n}_loss"].median(), "min_loss": g[f"{n}_loss"].min(),
                    "max_loss": g[f"{n}_loss"].max(), "hitters_mean_curve_learned": int(g[f"{n}_mean_learned_at"].notna().sum()),
                    "runs_learned": int(g[f"{n}_runs_learned"].sum()), "mean_agreement": g[f"{n}_agreement"].mean()}
        for a, b in combinations(kinds, 2):
            d, h = g[f"{a}_minus_{b}"], g[f"{a}_minus_{b}_ci"]
            o[f"{b}_clearly_better_than_{a}"], o[f"{a}_clearly_better_than_{b}"] = int((d > h).sum()), int((-d > h).sum())
        q = x[(x.price > 0) == (tag == "priced")]
        o["vs_fixed_policies"] = {f"{n} vs {p}": {"ahead_for_good": int(z.beaten_from_pas.notna().sum()), "clearly_better": int(z.clearly_better_at_end.sum()),
                                                  "clearly_worse": int(z.clearly_worse_at_end.sum()), "median_planner_loss": z.planner_loss.median(),
                                                  "median_pas_when_ahead": z.beaten_from_pas.median()}
                                  for (n, p), z in q.groupby(["learner", "planner"])}
        out[tag] = o
    f("q_analysis", "json").write_text(json.dumps(out, indent=1))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(json.dumps({k: {a: b for a, b in v.items() if a != "vs_fixed_policies"} if isinstance(v, dict) else v for k, v in out.items()}, indent=1))
    for tag in ("plain", "priced"):
        print(tag, pd.DataFrame(out[tag]["vs_fixed_policies"]).T.round(3).to_string(), sep="\n")
    print(s[["name", "price", "optimal_rate", "never_loss", "myopic_loss",
             *[f"{n}_{x}" for x in ("loss", "loss_ci", "runs_learned", "rate") for n in kinds]]].sort_values(["price", "myopic_loss"]).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else config.PHASE4_VERSION)
