"""Run-expectancy tables and PA run values (PLAN 1.1b; ASK A8).

Run expectancy (RE) is the average number of runs a team scores from a given situation to the end
of the half-inning. RE24's situations are the 24 base-out states; RE288 adds the count (24 x 12).
A PA's RE24 run value is what the PA changed:

    RE(state at the next PA) - RE(state at this PA) + runs scored in the PA

with RE = 0 when the half-inning has ended. The tables are built from the 2023-2025 regular seasons,
innings 1-8 (walk-offs cut later half-innings short), and value every 2023-2026 PA and pitch.
All values are in runs.
"""
import numpy as np
import pandas as pd

from buntrl import config
from buntrl.data import BASE_OUT_STATES, HALF_INNING, PA_KEY, base_out_state

END_OF_HALF = len(BASE_OUT_STATES)   # index of the "half-inning is over" state in transitions
N_RE288_CELLS = len(BASE_OUT_STATES) * (config.MAX_BALLS + 1) * (config.MAX_STRIKES + 1)


def re24_table(pa: pd.DataFrame, seasons=config.RE_BUILD_SEASONS) -> pd.DataFrame:
    """RE24 from the PA table: one row per base-out state with n (PAs), re24 and se (runs).

    se is the plain standard error of the mean. It runs a little small, because PAs in the same
    half-inning share the same future runs.
    """
    b = pa[pa["season"].isin(seasons) & (pa["group"] == "regular") & (pa["inning"] <= config.RE_TABLE_MAX_INNING)]
    g = b["runs_to_end_of_half"].astype(float).groupby(b["base_out"])
    out = pd.DataFrame({"n": g.size(), "re24": g.mean(), "se": g.std() / np.sqrt(g.size())})
    return out.reindex(BASE_OUT_STATES)


def pa_run_values(pa: pd.DataFrame, re24: pd.Series) -> pd.DataFrame:
    """re_start, re_next and pa_run_value (runs) for each PA, given RE24 by base-out state."""
    unknown = (set(pa["base_out"]) | set(pa["next_base_out"].dropna())) - set(re24.dropna().index)
    if unknown:
        raise ValueError(f"base-out states with no RE24 value: {sorted(unknown)}")
    start = pa["base_out"].map(re24).astype(float)
    # A missing next state means the half-inning ended, and nothing more can score: RE = 0.
    nxt = pa["next_base_out"].map(re24).astype(float).fillna(0.0)
    return pd.DataFrame({"re_start": start, "re_next": nxt, "pa_run_value": nxt - start + pa["runs_in_pa"].astype(float)},
                        index=pa.index)


def pitch_states(pitches: pd.DataFrame) -> pd.DataFrame:
    """Add each pitch's base-out state before the pitch, and the runs from it to the half's end.

    `pitches` must hold every pitch of each half-inning, so a run scored in a key that isn't a PA
    still counts toward the runs that follow. bat_score is the score before the pitch.
    """
    half_end = pitches.groupby(HALF_INNING)["post_bat_score"].transform("max")
    return pitches.assign(base_out=base_out_state(pitches), runs_to_end_of_half=half_end - pitches["bat_score"])


def re288_table(p: pd.DataFrame) -> pd.DataFrame:
    """RE288: one row per (base_out, balls, strikes) with n (pitches), re288 and se (runs).

    `p` comes from pitch_states, with an is_pa flag, already limited to the build seasons' regular
    season. Only pitches of real PAs in innings 1-8 with a legal count are used, so RE288's 0-0 row
    averages over the same PAs as RE24. Cells with no pitches stay in the table with n = 0.
    """
    legal = p["balls"].between(0, config.MAX_BALLS) & p["strikes"].between(0, config.MAX_STRIKES)
    b = p[p["is_pa"] & (p["inning"] <= config.RE_TABLE_MAX_INNING) & legal]
    g = b["runs_to_end_of_half"].astype(float).groupby([b["base_out"], b["balls"], b["strikes"]])
    out = pd.DataFrame({"n": g.size(), "re288": g.mean(), "se": g.std() / np.sqrt(g.size())})
    full = pd.MultiIndex.from_product([BASE_OUT_STATES, range(config.MAX_BALLS + 1), range(config.MAX_STRIKES + 1)],
                                      names=["base_out", "balls", "strikes"])
    out = out.reindex(full)
    out["n"] = out["n"].fillna(0).astype(int)
    return out


def half_inning_transitions(p: pd.DataFrame) -> pd.DataFrame:
    """One row per PA key, real PA or not: its state, the next key's state, and the runs in between.

    `p` comes from pitch_states and must be sorted by key and pitch number. Indices follow
    BASE_OUT_STATES, and to_state = END_OF_HALF when the half-inning ended. A half-inning's runs
    add up to the runs it actually scored, including any scored between keys.
    """
    k = p.groupby(PA_KEY, sort=False).head(1).reset_index(drop=True)
    index = {s: i for i, s in enumerate(BASE_OUT_STATES)}
    same = (k[HALF_INNING].shift(-1) == k[HALF_INNING]).all(axis=1)
    to_end = k["runs_to_end_of_half"].astype(float)
    return pd.DataFrame({
        "half": k.groupby(HALF_INNING, sort=False).ngroup().to_numpy(),
        "from_state": k["base_out"].map(index).to_numpy(),
        "to_state": k["base_out"].map(index).shift(-1).where(same, END_OF_HALF).astype(int).to_numpy(),
        "runs": (to_end - to_end.shift(-1).where(same, 0.0)).to_numpy(),
        "inning": k["inning"].astype(int).to_numpy()})


def pitch_cell(p: pd.DataFrame) -> np.ndarray:
    """Index of each pitch's RE288 cell: base-out state x count, in BASE_OUT_STATES then count order."""
    index = {s: i for i, s in enumerate(BASE_OUT_STATES)}
    n_counts = (config.MAX_BALLS + 1) * (config.MAX_STRIKES + 1)
    return (p["base_out"].map(index).to_numpy() * n_counts
            + p["balls"].astype(int).to_numpy() * (config.MAX_STRIKES + 1) + p["strikes"].astype(int).to_numpy())


def pitch_transitions(p: pd.DataFrame) -> pd.DataFrame:
    """One row per pitch: its RE288 cell, the next pitch's cell, and the runs in between.

    `p` comes from pitch_states, sorted by key and pitch number, holding every pitch of each
    half-inning, real PA or not. to_cell = N_RE288_CELLS when the half-inning ended. Pitches with
    an impossible count are left out, and the chain steps over them.
    """
    legal = p["balls"].between(0, config.MAX_BALLS) & p["strikes"].between(0, config.MAX_STRIKES)
    q = p[legal].reset_index(drop=True)
    same = (q[HALF_INNING].shift(-1) == q[HALF_INNING]).all(axis=1)
    cell = pd.Series(pitch_cell(q))
    to_end = q["runs_to_end_of_half"].astype(float)
    return pd.DataFrame({
        "half": q.groupby(HALF_INNING, sort=False).ngroup().to_numpy(),
        "from_cell": cell.to_numpy(),
        "to_cell": cell.shift(-1).where(same, N_RE288_CELLS).astype(int).to_numpy(),
        "runs": (to_end - to_end.shift(-1).where(same, 0.0)).to_numpy(),
        "is_pa": q["is_pa"].to_numpy()})


def markov_re(from_state: np.ndarray, to_state: np.ndarray, runs: np.ndarray, weights: np.ndarray | None = None,
              n_states: int = END_OF_HALF) -> np.ndarray:
    """RE solved from observed transitions instead of averaged from whole half-innings (runs).

    Treat the state as a Markov chain: RE = r + P RE, with r the mean runs on leaving a state and P
    the observed next-state shares. to_state = n_states means the half-inning ended. re24_table
    averages what followed each visit, which is every-visit Monte Carlo evaluation; this is the
    certainty-equivalence (batch TD(0)) estimate of the same value function (Sutton & Barto, 2018,
    Section 6.3). It lets rare states borrow from common ones, at the price of assuming only the
    current state matters for what comes next. Works for RE24 and, with n_states = N_RE288_CELLS, RE288.
    """
    n = n_states
    w = np.ones(len(from_state)) if weights is None else weights
    counts = np.bincount(from_state * (n + 1) + to_state, weights=w, minlength=n * (n + 1)).reshape(n, n + 1)
    visits = counts.sum(axis=1)
    r = np.bincount(from_state, weights=w * runs, minlength=n) / visits
    return np.linalg.solve(np.eye(n) - counts[:, :n] / visits[:, None], r)
