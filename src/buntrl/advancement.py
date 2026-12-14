"""Runner advancement on swing-away balls in play (PLAN 1.6c; docs/doc.md D120-D121).

For each row (start state = base-out state at the ball in play, class), the probability of each outcome
(end state, runs scored on the play), with "inning over" (bip.INNING_OVER) as an end state. Rows are shrunk by
empirical Bayes toward a parent with the same class and runners, outs pooled (D120 Q8):
  - a play that didn't end its inning is moved to each out count o by its outs added, end runners and runs; if
    o + outs added >= 3 it becomes inning over, with 0 runs for an out or double play (the third out is the batter
    or a force, so runs don't count) and its runs kept otherwise (D121)
  - a play that ended its inning counts only at its own out count (its end runners aren't recorded)
Posterior rates (n + k m) / (N + k), one strength k for all rows by maximum marginal likelihood
(pitch_models.dirichlet_strength). Units: probabilities; runs in runs.
"""
import numpy as np
import pandas as pd

from buntrl.bip import INNING_OVER, outs
from buntrl.data import BASE_OUT_STATES
from buntrl.pitch_models import dirichlet_strength

END_STATES = list(BASE_OUT_STATES) + [INNING_OVER]
NO_RUNS_WHEN_ENDING = ("out", "double_play")   # D121


def moved_outcome(end_runners: str, outs_added: int, runs: int, bip_class: str, target_outs: int,
                  no_runs_when_ending=NO_RUNS_WHEN_ENDING) -> tuple[str, int]:
    """Where a non-ending play lands when it starts at target_outs instead (D121; bunt classes D130)."""
    if target_outs + outs_added >= 3:
        return INNING_OVER, 0 if bip_class in no_runs_when_ending else runs
    return f"{end_runners} {target_outs + outs_added}", runs


def advancement_table(plays: pd.DataFrame, no_runs_when_ending=NO_RUNS_WHEN_ENDING, extra_rows=()) -> tuple[pd.DataFrame, dict]:
    """plays: one row per ball in play with base_out_bip, bip_class, end_base_out, runs_on_bip (walk-offs removed).

    no_runs_when_ending: the classes whose runs don't count when a pooled play ends the inning (D121, D130).
    extra_rows: (start state, class) rows to build even if no play occurred there; such a row takes its parent's
    rates, and is left out if its parent has no plays either (bunts, D130 Q16).
    Returns a long table (start_state, bip_class, end_state, runs, plays, raw, parent, prob) over every outcome the
    row or its parent allows (raw is NaN in a row with no plays), and the fit record (k, whether it hit a search
    bound, rows, outcome columns, extra rows built and dropped)."""
    p = plays[["base_out_bip", "bip_class", "end_base_out", "runs_on_bip"]].copy()
    p["runners"], p["o"] = p["base_out_bip"].str[:3], outs(p["base_out_bip"])
    ended = (p["end_base_out"] == INNING_OVER).to_numpy()
    p["added"] = np.where(ended, -1, outs(p["end_base_out"]) - p["o"])
    if (p.loc[~ended, "added"] < 0).any():
        raise ValueError("a play lost outs")

    # Own outcomes, and every play moved to each out count for the parents.
    own = p.groupby(["base_out_bip", "bip_class", "end_base_out", "runs_on_bip"]).size()
    moved = []
    for o in range(3):
        q = p[~ended].copy()
        out = [moved_outcome(r, a, n, c, o, no_runs_when_ending) for r, a, n, c in
               zip(q["end_base_out"].str[:3], q["added"], q["runs_on_bip"], q["bip_class"])]
        q["end_base_out"], q["runs_on_bip"] = [e for e, _ in out], [n for _, n in out]
        q["base_out_bip"] = q["runners"] + f" {o}"
        moved.append(q)
    moved.append(p[ended])                                  # ended plays: their own out count only
    parent = pd.concat(moved).groupby(["base_out_bip", "bip_class", "end_base_out", "runs_on_bip"]).size()

    observed = list(own.index.droplevel([2, 3]).unique())    # the (start, class) rows that occur
    has_parent = set(parent.index.droplevel([2, 3]).unique())
    extra = [r for r in dict.fromkeys(map(tuple, extra_rows)) if r not in set(observed)]
    rows = observed + [r for r in extra if r in has_parent]
    outcomes = sorted({(e, int(r)) for e, r in zip(parent.index.get_level_values(2), parent.index.get_level_values(3))},
                      key=lambda er: (END_STATES.index(er[0]), er[1]))
    col = {er: j for j, er in enumerate(outcomes)}
    row = {sc: i for i, sc in enumerate(rows)}

    def matrix(s: pd.Series) -> np.ndarray:
        m = np.zeros((len(rows), len(outcomes)))
        for (st, c, e, r), n in s.items():
            if (st, c) in row:
                m[row[(st, c)], col[(e, int(r))]] += n
        return m

    counts, pcounts = matrix(own), matrix(parent)
    parent_rates = pcounts / pcounts.sum(axis=1, keepdims=True)
    k, at_bound = dirichlet_strength(counts, parent_rates)
    prob = (counts + k * parent_rates) / (counts.sum(axis=1, keepdims=True) + k)
    raw = np.divide(counts, counts.sum(axis=1, keepdims=True), out=np.full_like(counts, np.nan),
                    where=counts.sum(axis=1, keepdims=True) > 0)

    i, j = np.nonzero((counts > 0) | (parent_rates > 0))
    table = pd.DataFrame({"start_state": [rows[a][0] for a in i], "bip_class": [rows[a][1] for a in i],
                          "end_state": [outcomes[b][0] for b in j], "runs": [outcomes[b][1] for b in j],
                          "plays": counts[i, j].astype(int), "raw": raw[i, j], "parent": parent_rates[i, j],
                          "prob": prob[i, j]})
    return table, {"k": k, "k_at_search_bound": at_bound, "rows": len(rows), "outcome_columns": len(outcomes),
                   "extra_rows_built": [r for r in extra if r in has_parent],
                   "extra_rows_without_parent": [r for r in extra if r not in has_parent]}
