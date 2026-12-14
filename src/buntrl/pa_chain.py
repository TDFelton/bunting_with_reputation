"""The exact expected RE24 of a PA, from the count as an absorbing Markov chain (PLAN 1.8; docs/doc.md D139).

Swing-away PA, from 0-0. Each pitch at count c:
  zone z ~ zone[c]; take or swing by swing[cell]; a take is a ball, called strike or hit-by-pitch (take[cell]);
  a swing is a whiff, foul or ball in play (result[cell]); a ball in play's class comes from bip[z].
Bunt PA (PLAN 1.7): the first attempt comes at a count drawn from first_count; an attempt is a fair, foul or missed
bunt (attempt[cell]); a fair bunt's class comes from fair_class; after a failed attempt each pitch is a bunt, take
or swing (after[cell]), with takes and swings resolved as in a swing-away PA. A foul or missed bunt with two strikes
is a strikeout.
Count rules: a ball with three balls is a walk; a strike with two strikes is a strikeout; a swinging foul with two
strikes leaves the count unchanged. The state and b don't change during the PA (mid-PA baserunning is left out).

Solving: transient states (count, phase) with transition matrix Q to themselves and R to the endings;
N = (I - Q)^-1 gives expected visits, start N R the ending probabilities. Exact up to floating point.
Ending values (runs): RE24(end) + runs - RE24(start); a walk or hit-by-pitch forces runners up one base; a strikeout
adds an out with runners holding; a ball in play or fair bunt takes its advancement row's expected RE24 + runs.
cell = zone x 12 + count (pitch_models.cell_index); counts in pitch_models.COUNTS order.
"""
from dataclasses import dataclass

import json

import numpy as np
import pandas as pd

from buntrl import config
from buntrl.bip import BIP_CLASSES, INNING_OVER
from buntrl.bunts import ATTEMPT_RESULTS, BUNT_CLASSES
from buntrl.pitch_models import COUNTS

N_COUNTS, N_ZONES = len(COUNTS), len(config.ZONES)
BASIC_ENDINGS = ("strikeout", "walk", "hit_by_pitch", "bunt_strikeout")   # bunt_strikeout: a two-strike foul or missed bunt
ENDINGS = BASIC_ENDINGS + tuple(f"bip:{c}" for c in BIP_CLASSES) + tuple(f"bunt:{c}" for c in BUNT_CLASSES)
K, BB, HBP, KB = 0, 1, 2, 3
BIP0, BUNT0 = len(BASIC_ENDINGS), len(BASIC_ENDINGS) + len(BIP_CLASSES)


def count_index(balls: int, strikes: int) -> int:
    return COUNTS.index(f"{balls}-{strikes}")


@dataclass
class PitchProbs:
    """Swing-away pieces for one hitter in one situation."""
    zone: np.ndarray     # (12 counts, 4 zones)
    swing: np.ndarray    # (48 cells,) P(swing)
    take: np.ndarray     # (48, 3) ball, called strike, hit-by-pitch
    result: np.ndarray   # (48, 3) whiff, foul, in play
    bip: np.ndarray      # (4 zones, 8 classes) class of a ball in play by its zone


@dataclass
class BuntProbs:
    """Bunt pieces for one hitter in one situation."""
    first_count: np.ndarray   # (12,)
    attempt: np.ndarray       # (48, 3) fair, foul, missed
    after: np.ndarray         # (48, 3) bunt, take, swing
    fair_class: np.ndarray    # (5,)


def _next(c: int, ball: bool) -> int | None:
    """Count index after a ball (ball=True) or a strike; None when it ends the PA."""
    b, s = divmod(c, config.MAX_STRIKES + 1)
    if ball:
        return None if b == config.MAX_BALLS else count_index(b + 1, s)
    return None if s == config.MAX_STRIKES else count_index(b, s + 1)


class _Chain:
    def __init__(self, n_transient: int):
        self.Q = np.zeros((n_transient, n_transient))
        self.R = np.zeros((n_transient, len(ENDINGS)))

    def go(self, i: int, j, ending: int, p: float) -> None:
        """Move probability p from transient state i to transient j, or to the ending if j is None."""
        if j is None:
            self.R[i, ending] += p
        else:
            self.Q[i, j] += p

    def swing_away_pitch(self, i: int, c: int, pp: PitchProbs, w_take: np.ndarray, w_swing: np.ndarray, to) -> None:
        """A pitch at count c that is a take with weight w_take[z] and a swing with w_swing[z] (zone weights
        already include P(zone)). to(count) maps a count to its transient state."""
        for z in range(N_ZONES):
            cell = z * N_COUNTS + c
            ball, called, hbp = pp.take[cell] * w_take[z]
            whiff, foul, in_play = pp.result[cell] * w_swing[z]
            nb, ns = _next(c, True), _next(c, False)
            self.go(i, None if nb is None else to(nb), BB, ball)
            self.go(i, None if ns is None else to(ns), K, called + whiff)
            self.R[i, HBP] += hbp
            self.go(i, to(c) if ns is None else to(ns), K, foul)       # two-strike foul: same count
            self.R[i, BIP0:BUNT0] += in_play * pp.bip[z]

    def bunt_attempt(self, i: int, c: int, bp: BuntProbs, w: np.ndarray, to) -> None:
        """An attempt at count c with zone weights w[z]; a failed attempt moves to the 'after' phase."""
        for z in range(N_ZONES):
            fair, foul, missed = bp.attempt[z * N_COUNTS + c] * w[z]
            self.R[i, BUNT0:] += fair * bp.fair_class
            ns = _next(c, False)
            self.go(i, None if ns is None else to(ns), KB, foul + missed)

    def solve(self, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = np.linalg.solve((np.eye(len(self.Q)) - self.Q).T, start)    # expected visits to each transient state
        return n @ self.R, n


def swing_away(pp: PitchProbs, start_count: int = None) -> dict:
    """Ending probabilities (ENDINGS order), expected visits per count, and expected pitches of a swing-away PA,
    from 0-0 or from start_count (a COUNTS index; 1.8d-2 compares the values from every count with RE288)."""
    ch = _Chain(N_COUNTS)
    for c in range(N_COUNTS):
        w_swing = pp.zone[c] * pp.swing[np.arange(N_ZONES) * N_COUNTS + c]
        ch.swing_away_pitch(c, c, pp, pp.zone[c] - w_swing, w_swing, lambda k: k)
    start = np.zeros(N_COUNTS)
    start[count_index(0, 0) if start_count is None else start_count] = 1.0
    endings, visits = ch.solve(start)
    return _summary(endings, visits, ch.Q, visits)


def bunt(pp: PitchProbs, bp: BuntProbs) -> dict:
    """The same for a bunt PA. Transient states: 0-11 the first attempt at each count, 12-23 'after' at each count."""
    ch = _Chain(2 * N_COUNTS)
    after = lambda k: N_COUNTS + k
    for c in range(N_COUNTS):
        ch.bunt_attempt(c, c, bp, pp.zone[c], after)
        i, cells = after(c), np.arange(N_ZONES) * N_COUNTS + c
        w_bunt, w_take, w_swing = (pp.zone[c] * bp.after[cells, j] for j in range(3))
        ch.bunt_attempt(i, c, bp, w_bunt, after)
        ch.swing_away_pitch(i, c, pp, w_take, w_swing, after)
    endings, visits = ch.solve(np.r_[bp.first_count, np.zeros(N_COUNTS)])
    return _summary(endings, visits, ch.Q, visits[:N_COUNTS] + visits[N_COUNTS:])


def _summary(endings, visits, Q, count_visits) -> dict:
    # A count is reached at most once except by two-strike fouls, which return to it; P(reach) = visits x (1 - stay).
    stay = np.diag(Q)
    reach = visits * (1 - stay)
    n = len(count_visits)
    count_reach = reach[:n] + (reach[n:] if len(reach) > n else 0)
    return {"endings": endings, "count_visits": count_visits, "count_reach": count_reach, "pitches": float(visits.sum())}


# --- Pitch-by-pitch simulation (what the learners sample, 1.8c) -------------------------------------------------------

def _draw(rng, p) -> int:
    return int(rng.choice(len(p), p=p / p.sum()))


def _swing_away_step(rng, c: int, z: int, pp: PitchProbs, swing: bool):
    """One take or swing at count c in zone z: (next count or None, ending or None)."""
    cell = z * N_COUNTS + c
    if not swing:
        k = _draw(rng, pp.take[cell])                       # ball, called strike, hit-by-pitch
        if k == 2:
            return None, HBP
        nxt = _next(c, ball=(k == 0))
        return (nxt, None) if nxt is not None else (None, BB if k == 0 else K)
    k = _draw(rng, pp.result[cell])                         # whiff, foul, in play
    if k == 2:
        return None, BIP0 + _draw(rng, pp.bip[z])
    nxt = _next(c, ball=False)
    if nxt is None:
        return (c, None) if k == 1 else (None, K)           # a two-strike foul keeps the count
    return nxt, None


def simulate(rng, pp: PitchProbs, bp: BuntProbs = None, action: str = "swing") -> dict:
    """One PA drawn pitch by pitch from the same pieces the exact chain uses: its ending index (ENDINGS) and
    pitch count. action 'bunt' needs bp."""
    pitches, phase = 0, "swing"
    if action == "bunt":
        c, phase = _draw(rng, bp.first_count), "attempt"
    else:
        c = count_index(0, 0)
    while True:
        pitches += 1
        z = _draw(rng, pp.zone[c])
        cell = z * N_COUNTS + c
        if phase == "after":
            act = _draw(rng, bp.after[cell])                 # bunt, take, swing
            if act == 0:
                phase = "attempt"
            else:
                c, end = _swing_away_step(rng, c, z, pp, swing=(act == 2))
                if end is not None:
                    return {"ending": end, "pitches": pitches}
                continue
        if phase == "attempt":
            k = _draw(rng, bp.attempt[cell])                 # fair, foul, missed
            if k == 0:
                return {"ending": BUNT0 + _draw(rng, bp.fair_class), "pitches": pitches}
            nxt = _next(c, ball=False)
            if nxt is None:
                return {"ending": KB, "pitches": pitches}
            c, phase = nxt, "after"
            continue
        c, end = _swing_away_step(rng, c, z, pp, swing=rng.random() < pp.swing[cell])
        if end is not None:
            return {"ending": end, "pitches": pitches}


# --- Ending values -------------------------------------------------------------------------------------------------

def _parse(state: str) -> tuple[list, int]:
    return [ch != "_" for ch in state[:3]], int(state[-1])


def _label(bases: list, outs: int) -> str:
    return INNING_OVER if outs >= 3 else "".join(s if on else "_" for s, on in zip("123", bases)) + f" {outs}"


def walk(state: str) -> tuple[str, int]:
    """End state and runs after a walk or hit-by-pitch: the batter takes first and forced runners move up."""
    (r1, r2, r3), outs = _parse(state)
    runs = int(r1 and r2 and r3)
    return _label([True, r1 or r2, r3 or (r1 and r2)], outs), runs


def strikeout(state: str) -> tuple[str, int]:
    """End state after a strikeout: one more out, runners hold."""
    bases, outs = _parse(state)
    return _label(bases, outs + 1), 0


def advancement_values(table: pd.DataFrame, re24: pd.Series, class_col: str) -> dict:
    """(state, class) -> expected RE24(end) + runs over an advancement table's row (1.6c / 1.7d tables)."""
    re = re24.copy()
    re[INNING_OVER] = 0.0
    v = table["prob"] * (table["end_state"].map(re) + table["runs"])
    return v.groupby([table["start_state"], table[class_col]]).sum().to_dict()


def advancement_rows(table: pd.DataFrame, re24: pd.Series) -> dict:
    """(state, class) -> (RE24(end) + runs of each outcome, its probability): an advancement row to sample from."""
    re = re24.copy()
    re[INNING_OVER] = 0.0
    v = (table["end_state"].map(re) + table["runs"]).to_numpy()
    return {k: (v[idx], table["prob"].to_numpy()[idx]) for k, idx in table.groupby(["start_state", "bip_class"]).indices.items()}


def ending_values(state: str, re24: pd.Series, bip_values: dict, bunt_values: dict) -> np.ndarray:
    """Run value (runs) of each ending from this start state; NaN for a class with no advancement row there."""
    re = re24.copy()
    re[INNING_OVER] = 0.0
    start = re[state]
    v = np.full(len(ENDINGS), np.nan)
    for i, (end, runs) in ((K, strikeout(state)), (KB, strikeout(state)), (BB, walk(state)), (HBP, walk(state))):
        v[i] = re[end] + runs - start
    for j, c in enumerate(BIP_CLASSES):
        v[BIP0 + j] = bip_values.get((state, c), np.nan) - start
    for j, c in enumerate(BUNT_CLASSES):
        v[BUNT0 + j] = bunt_values.get((state, c), np.nan) - start
    return v


# --- Inputs from the fitted Phase 1 models -------------------------------------------------------------------------

@dataclass
class SimModels:
    """The fitted pieces: zone mix (opponent.ZoneMix), swing-away pitches (swing_away.SwingAwayModel), the
    ball-in-play logit (bip_models.BipLogit), the bunt pieces (bunt_model.BuntModel), RE24 and advancement values."""
    zone_mix: object
    swing_away: object
    bip: object
    bunts: object
    re24: pd.Series
    bip_values: dict
    bunt_values: dict
    bip_rows: dict = None     # (state, class) -> (RE24(end) + runs per outcome, probabilities), for sampling
    bunt_rows: dict = None
    bunt_adjust: dict = None  # D212: bunt-success slopes by situation group (None: the cells as fitted)
    bunt_speed: dict = None   # D223: bunt-for-a-hit P(safe) rising with speed (level, beta, mean_speed)
    bunt_pooled: dict = None  # D223: speed-pooled fair-bunt classes per (state, alignment)
    bunt_safe_pooled: dict = None   # D224: one P(safe) for all non-squeeze fair bunts (level, strategic, beta, mean)
    context: dict = None      # D255: power and lineup pieces (hitter_context.load_pieces); None = the same models for every hitter

    @classmethod
    def load(cls, zone_mix_file=None, bunt_success: bool = False, bunt_speed: bool = False, bunt_safe_pooled: bool = False,
             power_lineup: bool = False):
        """bunt_success: also load D212's bunt-success adjustments (P(fair) by b_f and speed, P(safe) by b_f)."""
        from buntrl import bip_models, bunt_model, hitter_context, opponent, swing_away   # local: heavy, and only here
        re24 = pd.read_csv(config.RE24_TABLE_FILE).set_index("base_out")["re24"]
        bip_t, bunt_t = pd.read_csv(config.RUNNER_ADVANCEMENT_FILE), pd.read_csv(config.BUNT_ADVANCEMENT_FILE)
        adj = bunt_model.load_success_adjustment() if bunt_success else None
        if bunt_success and not adj:
            raise FileNotFoundError("bunt-success adjustments not fitted (scripts/phase3_bunt_success_fit.py)")
        return cls(zone_mix=opponent.load(zone_mix_file or config.ZONE_MIX_VALIDATION_FILE), swing_away=swing_away.load(),
                   bip=bip_models.load_model(), bunts=bunt_model.load(), re24=re24,
                   bip_values=advancement_values(bip_t, re24, "bip_class"),
                   bunt_values=advancement_values(bunt_t, re24, "bip_class"),
                   bip_rows=advancement_rows(bip_t, re24), bunt_rows=advancement_rows(bunt_t, re24), bunt_adjust=adj,
                   bunt_speed=json.loads(config.BUNT_SPEED_SAFE_JSON.read_text())["adjustment"] if bunt_speed else None,
                   bunt_pooled=bunt_model.pooled_outcomes() if (bunt_speed or bunt_safe_pooled) else None,
                   # D225: bunt_safe_pooled may name another fit's config path (situation levels)
                   bunt_safe_pooled=json.loads((getattr(config, bunt_safe_pooled) if isinstance(bunt_safe_pooled, str)
                                                else config.BUNT_POOLED_SAFE_JSON).read_text())["adjustment"]
                   if bunt_safe_pooled else None,
                   context=hitter_context.load_pieces() if power_lineup else None)      # D255: then call for_hitter

    def for_hitter(self, hitter) -> "SimModels":
        """The models for one hitter: his barrel rate in the ball-in-play model and run values for the hitters behind him (D255;
        needs 'barrel' and 'lineup_xwoba'), and his own third-base starting depth when the bunt safe model has one (D253; needs
        'depth_s' and 'depth_u'). With neither this returns self, so callers can always use it."""
        from dataclasses import replace
        if "own_sqrt_b_f" in ((self.bunt_safe_pooled or {}).get("depth") or {}):
            dep = dict(self.bunt_safe_pooled["depth"], s=float(hitter["depth_s"]), u=float(hitter["depth_u"]))
            self = replace(self, bunt_safe_pooled=dict(self.bunt_safe_pooled, depth=dep))
        if self.context is None:
            return self
        from buntrl.hitter_context import HitterBip, lineup_re24
        re24 = lineup_re24(self.re24, self.context, float(hitter["lineup_xwoba"]))
        bip_t, bunt_t = pd.read_csv(config.RUNNER_ADVANCEMENT_FILE), pd.read_csv(config.BUNT_ADVANCEMENT_FILE)
        return replace(self, bip=HitterBip(self.context["bip"], hitter["barrel"]), re24=re24, context=None,
                       bip_values=advancement_values(bip_t, re24, "bip_class"), bunt_values=advancement_values(bunt_t, re24, "bip_class"),
                       bip_rows=advancement_rows(bip_t, re24), bunt_rows=advancement_rows(bunt_t, re24))

    def solve_many(self, d: pd.DataFrame, zone: np.ndarray = None, log=None) -> dict:
        """Exact chains for many PAs at once (1.8d). d needs: state, f, b, speed, xwoba, theta_swing (list of 4),
        theta_result (list of 8), action ('swing' or 'bunt'), and the zone mix's controls (p_throws, stand,
        lineup_slot, inning, score_diff; base_out is taken from state). zone, optional: (N, 12, 4) zone probabilities
        to use instead of the PA's own controls (the lineup-slot-averaged version, D137).
        Returns endings (N, ENDINGS), pitches (N,), count_reach (N, 12), count_visits (N, 12), expected_re24 (N,)."""
        n = len(d)
        if zone is None:
            rows = d.loc[d.index.repeat(N_COUNTS), ["b", "speed", "xwoba", "p_throws", "stand", "lineup_slot", "inning",
                                                    "score_diff", "state"]].rename(columns={"state": "base_out"})
            rows["count"] = COUNTS * n
            zone = self.zone_mix.predict_proba(rows.reset_index(drop=True)).reshape(n, N_COUNTS, N_ZONES)
        sa = self.swing_away.probs(np.vstack(d["theta_swing"]), np.vstack(d["theta_result"]))
        bip_rows = pd.DataFrame({"base_out_bip": np.repeat(d["state"].to_numpy(), N_ZONES),
                                 "zone": list(config.ZONES) * n, "alignment": np.repeat(d["f"].to_numpy(), N_ZONES),
                                 "speed": np.repeat(d["speed"].to_numpy(), N_ZONES),
                                 "xwoba": np.repeat(d["xwoba"].to_numpy(), N_ZONES)})
        bip = self.bip.predict_proba(bip_rows).reshape(n, N_ZONES, -1)
        values = {s: ending_values(s, self.re24, self.bip_values, self.bunt_values) for s in set(d["state"])}
        out = {"endings": np.zeros((n, len(ENDINGS))), "pitches": np.zeros(n), "count_reach": np.zeros((n, N_COUNTS)),
               "count_visits": np.zeros((n, N_COUNTS)), "expected_re24": np.zeros(n)}
        b_f = d["b_f"].to_numpy(float) if "b_f" in d.columns else np.full(n, np.nan)   # D212, optional
        xw = d["xwoba"].to_numpy(float)
        ts = d["theta_safe"].to_numpy(float) if "theta_safe" in d.columns else np.full(n, np.nan)   # D240, optional
        th = d["theta_fair"].to_numpy(float) if "theta_fair" in d.columns else np.full(n, np.nan)   # D217, optional
        for i, (state, f, speed, action) in enumerate(zip(d["state"], d["f"], d["speed"], d["action"])):
            pp = PitchProbs(zone=zone[i], swing=sa["swing"][i], take=sa["take"], result=sa["result"][i], bip=bip[i])
            r = swing_away(pp) if action == "swing" else bunt(pp, self.bunt_probs(state, f, speed, b_f[i], th[i], xw[i], ts[i]))
            for k in ("endings", "count_reach", "count_visits"):
                out[k][i] = r[k]
            out["pitches"][i] = r["pitches"]
            out["expected_re24"][i] = expected_re24(r["endings"], values[state])
            if log is not None and (i + 1) % config.PA_CHAIN_LOG_EVERY == 0:
                log(f"  solved {i + 1:,} of {n:,}")
        return out

    def sample_run_value(self, rng, state: str, ending: int) -> float:
        """One draw of an ending's RE24 run value (runs): fixed for strikeouts, walks and HBPs, drawn from the
        advancement row for a ball in play or fair bunt. Its mean is ending_values(...)[ending]."""
        re = self.re24.copy()
        re[INNING_OVER] = 0.0
        if ending < BIP0:
            end, runs = strikeout(state) if ending in (K, KB) else walk(state)
            return float(re[end] + runs - re[state])
        rows, cls = (self.bip_rows, BIP_CLASSES[ending - BIP0]) if ending < BUNT0 else (self.bunt_rows, BUNT_CLASSES[ending - BUNT0])
        vals, p = rows[(state, cls)]
        return float(vals[_draw(rng, p)] - re[state])

    def zone_probs(self, b: float, speed: float, xwoba: float, controls: pd.DataFrame) -> np.ndarray:
        """(12 counts, 4 zones): the zone mix averaged over control rows (columns p_throws, stand, lineup_slot,
        base_out, inning, score_diff and weight); one row with weight 1 is a single situation (D137)."""
        rows = controls.loc[controls.index.repeat(N_COUNTS)].reset_index(drop=True)
        rows["count"] = COUNTS * len(controls)
        rows = rows.assign(b=b, speed=speed, xwoba=xwoba)
        p = self.zone_mix.predict_proba(rows).reshape(len(controls), N_COUNTS, N_ZONES)
        w = controls["weight"].to_numpy(float)
        return np.tensordot(w / w.sum(), p, axes=1)

    def pitch_probs(self, state: str, f: str, b: float, speed: float, xwoba: float, theta_swing, theta_result,
                    controls: pd.DataFrame) -> PitchProbs:
        sa = self.swing_away.probs(np.asarray(theta_swing, float), np.asarray(theta_result, float))
        rows = pd.DataFrame({"base_out_bip": state, "zone": list(config.ZONES), "alignment": f, "speed": speed,
                             "xwoba": xwoba})
        return PitchProbs(zone=self.zone_probs(b, speed, xwoba, controls), swing=sa["swing"], take=sa["take"],
                          result=sa["result"], bip=self.bip.predict_proba(rows))

    def bunt_probs(self, state: str, f: str, speed: float, b_f: float = float("nan"),
                   theta_fair: float = float("nan"), xwoba: float = float("nan"),
                   theta_safe: float = float("nan")) -> BuntProbs:
        """b_f: the hitter's recent bunt share; with bunt_adjust loaded and b_f given, D212's adjustments apply.
        theta_fair: the batter's bunt skill (D217), added to the log-odds of a fair attempt in every cell."""
        from buntrl.bunt_model import _shift, adjust_for_success, pooled_safe, speed_safe
        from buntrl.bunts import situation
        m = self.bunts
        attempt, fair = m.attempt_cells(state), m.outcome_probs(state, speed, f).to_numpy()
        if self.bunt_adjust and not np.isnan(b_f):
            attempt, fair = adjust_for_success(attempt, fair, state, b_f, speed, self.bunt_adjust)
        if not np.isnan(theta_fair):
            attempt = _shift(attempt, ATTEMPT_RESULTS.index("fair_bunt"), theta_fair)
        if self.bunt_speed and str(situation([state])[0]) == "bunt_for_hit":   # D223
            fair = speed_safe(state, f, speed, self.bunt_pooled, self.bunt_speed)
        if self.bunt_safe_pooled and str(situation([state])[0]) != "squeeze":   # D224
            fair = pooled_safe(state, f, speed, self.bunt_pooled, self.bunt_safe_pooled, b_f, xwoba, theta_safe)
        return BuntProbs(first_count=m.first_count_probs(state).to_numpy(), attempt=attempt,
                         after=m.after_cells(state), fair_class=fair)

    def pa_probs(self, state: str, f: str, zone: np.ndarray, speed: float, xwoba: float, theta_swing, theta_result,
                 b_f: float = float("nan"), theta_fair: float = float("nan"),
                 theta_safe: float = float("nan")) -> tuple[PitchProbs, BuntProbs]:
        """One MDP PA's pieces, built exactly as solve_many builds them: zone (12 counts, 4 zones) as given (the
        MDP's slot-averaged mix at this b_f, mdp.zone_by_b_f), the hitter's swing-away probabilities, the ball-in-play
        logit at (state, f, speed, xwOBA) and the bunt pieces at b_f (D212). The learners' environment uses this, so
        it samples the same MDP the DP rewards come from (tests/test_pa_chain.py checks both)."""
        sa = self.swing_away.probs(np.asarray(theta_swing, float)[None, :], np.asarray(theta_result, float)[None, :])
        rows = pd.DataFrame({"base_out_bip": state, "zone": list(config.ZONES), "alignment": f, "speed": speed,
                             "xwoba": xwoba})
        pp = PitchProbs(zone=np.asarray(zone, float), swing=sa["swing"][0], take=sa["take"], result=sa["result"][0],
                        bip=self.bip.predict_proba(rows))
        return pp, self.bunt_probs(state, f, speed, b_f, theta_fair, xwoba, theta_safe)

    def sample_pa(self, rng, action: str, state: str, f: str, zone: np.ndarray, speed: float, xwoba: float,
                  theta_swing, theta_result, b_f: float = float("nan"), theta_fair: float = float("nan"),
                  theta_safe: float = float("nan")) -> dict:
        """One PA simulated pitch by pitch (the learners' reward, PLAN): its ending, pitch count and RE24 run value
        (runs), drawn from pa_probs' pieces; the mean over many draws is solve_many's expected_re24."""
        pp, bp = self.pa_probs(state, f, zone, speed, xwoba, theta_swing, theta_result, b_f, theta_fair, theta_safe)
        r = simulate(rng, pp, bp, action)
        r["re24"] = self.sample_run_value(rng, state, r["ending"])
        return r

    def reward(self, action: str, state: str, f: str, b: float, speed: float, xwoba: float, theta_swing,
               theta_result, controls: pd.DataFrame, b_f: float = float("nan")) -> dict:
        """The exact chain for one PA (action 'swing' or 'bunt') and its expected RE24 (runs). b_f: the hitter's
        recent bunt share, used by the bunt pieces when bunt_adjust is loaded (D212)."""
        pp = self.pitch_probs(state, f, b, speed, xwoba, theta_swing, theta_result, controls)
        out = swing_away(pp) if action == "swing" else bunt(pp, self.bunt_probs(state, f, speed, b_f, xwoba=xwoba))
        out["expected_re24"] = expected_re24(out["endings"], ending_values(state, self.re24, self.bip_values,
                                                                           self.bunt_values))
        return out


def expected_re24(endings: np.ndarray, values: np.ndarray) -> float:
    """Expected RE24 of the PA. An ending with positive probability must have a value."""
    used = endings > 0
    if np.isnan(values[used]).any():
        raise ValueError("an ending the chain can reach has no value")
    return float(endings[used] @ values[used])
