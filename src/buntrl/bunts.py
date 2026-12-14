"""Bunt PAs (PLAN 1.7; docs/doc.md D125-): situation groups and speed groups shared by every bunt piece.

Situation groups (D125 Q10), the parent level between a base-out state and the league:
  squeeze         a runner on third and fewer than 2 outs
  sacrifice       a runner on first and/or second, none on third, fewer than 2 outs
  bunt_for_hit    bases empty, or 2 outs
Speed groups (D125 Q11): terciles of 2023-2025 bunt-attempt PAs' as-of speed (cut points from the data, in ft/s).
"""
import numpy as np
import pandas as pd

from buntrl import config
from buntrl.data import BASE_OUT_STATES
from buntrl.pitch_models import COUNTS, N_CELLS, cell_index, chain_rates, nested_rates

SITUATIONS = ("sacrifice", "squeeze", "bunt_for_hit")
SPEED_GROUPS = ("slow", "mid", "fast")


def situation(base_out) -> np.ndarray:
    """Situation group of each base-out label like '1_3 1'."""
    s = pd.Series(base_out).astype(str)
    bases, outs = s.str[:3], s.str[-1].astype(int)
    on3, on12 = bases.str[2] == "3", (bases.str[0] == "1") | (bases.str[1] == "2")
    return np.select([(outs < 2) & on3, (outs < 2) & on12], ["squeeze", "sacrifice"], "bunt_for_hit")


def speed_cuts(speed) -> list[float]:
    """The tercile cut points of the given speeds (ft/s), missing values ignored."""
    return [float(v) for v in pd.Series(speed).dropna().quantile([1 / 3, 2 / 3])]


def speed_group(speed, cuts) -> pd.Categorical:
    """slow / mid / fast by the cut points; a missing speed stays missing. A speed equal to a cut goes below it."""
    return pd.cut(pd.Series(speed, dtype=float), [-np.inf, *cuts, np.inf], labels=list(SPEED_GROUPS))


ATTEMPT_RESULTS = ("fair_bunt", "foul_bunt", "missed_bunt")
AFTER_ATTEMPT_ACTIONS = ("bunt", "take", "swing")


def zone_count_rates(zones, counts, labels, classes) -> tuple[np.ndarray, dict]:
    """P(class | zone, count) on the 48 zone x count cells (pitch_models.cell_index order), each cell shrunk toward
    its zone's rates and each zone toward the league (1.7c: attempt results and the action after a failed attempt,
    D128). A cell with no pitches gets its zone's rates."""
    y = pd.Categorical(labels, categories=list(classes)).codes
    if (y < 0).any():
        raise ValueError("a label outside the classes")
    n = np.zeros((N_CELLS, len(classes)))
    np.add.at(n, (cell_index(zones, counts), y), 1)
    fit = nested_rates(n, np.arange(N_CELLS) // len(COUNTS))
    return fit.pop("rates"), {**fit, "counts": n}


def situation_zone_count_rates(situations, zones, counts, labels, classes, by_strikes: bool = False) -> tuple[np.ndarray, dict]:
    """P(class | situation, zone, count) on 3 x 48 cells (situation slowest, then pitch_models.cell_index order),
    each cell shrunk toward its situation x zone rates, those toward the zone's, and the zones toward the league
    (pitch_models.chain_rates; Thomas's option A, D143-D144). With by_strikes, a level situation x zone x strikes
    sits between the cell and situation x zone (Thomas's S1, D146-D147), so a two-strike cell borrows first from its
    situation's two-strike pitches in that zone. A cell with no pitches gets its parent's rates. fit["levels"] is
    top first: zone, situation x zone, [situation x zone x strikes,] cell."""
    y = pd.Categorical(labels, categories=list(classes)).codes
    s = pd.Categorical(situations, categories=SITUATIONS).codes.astype(np.int64)
    if (y < 0).any() or (s < 0).any():
        raise ValueError("a label outside the classes, or an unknown situation")
    n = np.zeros((len(SITUATIONS) * N_CELLS, len(classes)))
    np.add.at(n, (s * N_CELLS + cell_index(zones, counts), y), 1)
    cell = np.arange(len(n))
    sit_zone = (cell // N_CELLS) * len(config.ZONES) + (cell % N_CELLS) // len(COUNTS)
    to_zone = np.arange(len(SITUATIONS) * len(config.ZONES)) % len(config.ZONES)            # situation x zone -> zone
    if not by_strikes:
        fit = chain_rates(n, [sit_zone, to_zone])
    else:
        n_k = config.MAX_STRIKES + 1
        strikes = np.array([int(c[-1]) for c in COUNTS])[(cell % N_CELLS) % len(COUNTS)]
        to_szk = sit_zone * n_k + strikes                                                   # cell -> situation x zone x strikes
        to_sit_zone = np.arange(len(SITUATIONS) * len(config.ZONES) * n_k) // n_k           # -> situation x zone
        fit = chain_rates(n, [to_szk, to_sit_zone, to_zone])
    return fit.pop("rates"), {**fit, "counts": n}


def situation_cells(situations, zones, counts) -> np.ndarray:
    """Row of each pitch in situation_zone_count_rates' output."""
    s = pd.Categorical(situations, categories=SITUATIONS).codes.astype(np.int64)
    if (s < 0).any():
        raise ValueError("unknown situation")
    return s * N_CELLS + cell_index(zones, counts)


BUNT_CLASSES = tuple(config.BUNT_CLASS_EVENTS)
_EVENT_TO_BUNT_CLASS = {e: c for c, evs in config.BUNT_CLASS_EVENTS.items() for e in evs}
ALIGNMENTS = ("Normal", "Strategic")


def bunt_class(events) -> np.ndarray:
    """Each fair bunt's class (D130 Q15); an event outside config.BUNT_CLASS_EVENTS raises an error."""
    s = pd.Series(events)
    unknown = sorted(set(s.dropna()) - set(_EVENT_TO_BUNT_CLASS)) + (["<missing>"] if s.isna().any() else [])
    if unknown:
        raise ValueError(f"events with no fair-bunt class: {unknown}")
    return s.map(_EVENT_TO_BUNT_CLASS).to_numpy()


def allowed_by_rule(states=BASE_OUT_STATES) -> np.ndarray:
    """(states, BUNT_CLASSES): sac and double play need a runner on and fewer than 2 outs; lead runner out needs a
    runner on; safe and out are always possible (D130 Q16)."""
    s = pd.Series(states).astype(str)
    runner, under2 = (s.str[:3] != "___").to_numpy(), (s.str[-1].astype(int) < 2).to_numpy()
    need = {"sac": runner & under2, "safe": np.ones(len(s), bool), "out": np.ones(len(s), bool),
            "lead_runner_out": runner, "double_play": runner & under2}
    return np.column_stack([need[c] for c in BUNT_CLASSES])


def fair_bunt_cells(states, speed_groups, alignments) -> np.ndarray:
    """Cell index of each fair bunt: (state x speed group x alignment), state slowest, alignment fastest (D130 Q17)."""
    st = pd.Categorical(states, categories=BASE_OUT_STATES).codes.astype(np.int64)
    sp = pd.Categorical(speed_groups, categories=SPEED_GROUPS).codes.astype(np.int64)
    al = pd.Categorical(alignments, categories=ALIGNMENTS).codes.astype(np.int64)
    if min(st.min(), sp.min(), al.min()) < 0:
        raise ValueError("unknown state, speed group or alignment")
    return (st * len(SPEED_GROUPS) + sp) * len(ALIGNMENTS) + al


def fair_bunt_rates(states, speed_groups, alignments, classes, allowed: np.ndarray) -> tuple[np.ndarray, dict]:
    """P(class | state, speed group, alignment) on the 144 cells, shrunk toward situation x speed x alignment, then
    situation, then the league (pitch_models.chain_rates, D130 Q17). allowed: (24 states, classes); impossible
    classes get exactly 0."""
    n_sa = len(SPEED_GROUPS) * len(ALIGNMENTS)
    cells = fair_bunt_cells(states, speed_groups, alignments)
    y = pd.Categorical(classes, categories=list(BUNT_CLASSES)).codes
    counts = np.zeros((len(BASE_OUT_STATES) * n_sa, len(BUNT_CLASSES)))
    np.add.at(counts, (cells, y), 1)
    cell_state, cell_sa = np.arange(len(counts)) // n_sa, np.arange(len(counts)) % n_sa
    sit = pd.Categorical(situation(BASE_OUT_STATES), categories=SITUATIONS).codes.astype(np.int64)
    to_sit_sa = sit[cell_state] * n_sa + cell_sa                       # level 1: situation x speed x alignment
    to_sit = np.arange(len(SITUATIONS) * n_sa) // n_sa                  # level 2: situation
    fit = chain_rates(counts, [to_sit_sa, to_sit], allowed=allowed[cell_state])
    return fit.pop("rates"), {**fit, "counts": counts}


def first_attempt_counts(start_states, counts) -> tuple[np.ndarray, dict]:
    """P(count at the first bunt attempt | the PA's start state) (PLAN 1.7 step 1; 1.7b): rates for each of the 24
    states (BASE_OUT_STATES order) over COUNTS, each state shrunk toward its situation group and each group toward
    the league (pitch_models.nested_rates, D125 Q10). A count never seen league-wide gets exactly 0."""
    state = pd.Categorical(start_states, categories=BASE_OUT_STATES).codes
    count = pd.Categorical(counts, categories=COUNTS).codes
    if (state < 0).any() or (count < 0).any():
        raise ValueError("unknown base-out state or count")
    n = np.zeros((len(BASE_OUT_STATES), len(COUNTS)))
    np.add.at(n, (state, count), 1)
    group = pd.Categorical(situation(BASE_OUT_STATES), categories=SITUATIONS).codes
    fit = nested_rates(n, group)
    return fit.pop("rates"), {**fit, "counts": n}
