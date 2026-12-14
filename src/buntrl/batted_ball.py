"""Batted-ball geometry for Test 2 (PLAN Phase 2; B3 decided in D156-D158).

Spray angle from Statcast's hit coordinates, home plate at (SPRAY_HOME_X, SPRAY_HOME_Y) in the hc_x / hc_y frame:
phi = atan((hc_x - X0) / (Y0 - hc_y)) in degrees, without Petti's 0.75 factor (Albert et al., Analyzing Baseball Data
with R 3e, Appendix C); only this version puts "down the line" balls near +-45 degrees (D156). Field-fixed: negative
= the third-base (left-field) side. hc_x / hc_y mark where a fielder picked the ball up, not its path (D156-D158).
"""
import numpy as np

from buntrl import config

LANES = ("3b", "middle", "1b")


def spray_angle(hc_x, hc_y) -> np.ndarray:
    """Spray angle in degrees; 0 = straight away center, + = right field (first-base side)."""
    return np.degrees(np.arctan2(np.asarray(hc_x, float) - config.SPRAY_HOME_X,
                                 config.SPRAY_HOME_Y - np.asarray(hc_y, float)))


def clipped_angle(hc_x, hc_y) -> np.ndarray:
    """Spray angle clipped to +-FOUL_LINE_DEG: every grounder in play is fair, so beyond-line points are noise (B3)."""
    return np.clip(spray_angle(hc_x, hc_y), -config.FOUL_LINE_DEG, config.FOUL_LINE_DEG)


def lane(angle) -> np.ndarray:
    """B3's field-fixed lanes: '3b' below -TEST2_LANE_DEG, '1b' above +TEST2_LANE_DEG, else 'middle'."""
    a = np.asarray(angle, float)
    return np.where(a < -config.TEST2_LANE_DEG, "3b", np.where(a > config.TEST2_LANE_DEG, "1b", "middle"))


def earlier_counts(batter, codes, n_codes: int) -> np.ndarray:
    """Counts of each code over the same batter's EARLIER rows (rows grouped by batter, in play order). codes < 0 mark
    rows that add nothing (for example a ball with no xBA). Returns (rows, n_codes); the row's own code is excluded."""
    batter, codes = np.asarray(batter), np.asarray(codes, int)
    onehot = np.zeros((len(codes), n_codes))
    ok = codes >= 0
    onehot[np.flatnonzero(ok), codes[ok]] = 1.0
    cum = np.cumsum(onehot, axis=0)
    start = np.r_[True, batter[1:] != batter[:-1]]
    # Subtract the running total at the start of each batter's block, then the row itself.
    block_start = np.maximum.accumulate(np.where(start, np.arange(len(codes)), 0))
    base = np.where(block_start[:, None] > 0, cum[block_start - 1], 0.0)
    return cum - base - onehot


def blended_percentiles(counts, prior_shares, k: float, edges, quantiles) -> np.ndarray:
    """Percentiles of each row's distribution blended with the league's (D180).

    counts: (rows, bins) earlier counts; prior_shares: the league's share in each bin; k: prior strength (balls' worth
    of league). Blended shares = (counts + k prior) / (n + k), the Dirichlet posterior mean. The CDF is linear within a
    bin (edges has bins + 1 values); returns (rows, len(quantiles)) in xBA units.
    """
    counts, prior, edges = np.asarray(counts, float), np.asarray(prior_shares, float), np.asarray(edges, float)
    shares = (counts + k * prior) / (counts.sum(axis=1, keepdims=True) + k)
    cdf = np.hstack([np.zeros((len(shares), 1)), np.cumsum(shares, axis=1)])
    out = np.empty((len(shares), len(quantiles)))
    for i, q in enumerate(quantiles):
        j = np.argmax(cdf >= q - 1e-12, axis=1)            # first edge where the CDF reaches q
        j = np.clip(j, 1, len(edges) - 1)
        lo, hi = cdf[np.arange(len(cdf)), j - 1], cdf[np.arange(len(cdf)), j]
        frac = np.where(hi > lo, (q - lo) / np.where(hi > lo, hi - lo, 1.0), 0.0)
        out[:, i] = edges[j - 1] + frac * (edges[j] - edges[j - 1])
    return out


def pickup_radius(hc_x, hc_y) -> np.ndarray:
    """Distance of the pickup point from home plate, in hc units (unscaled; about 2.5 ft per unit, inferred, D156)."""
    return np.hypot(np.asarray(hc_x, float) - config.SPRAY_HOME_X, config.SPRAY_HOME_Y - np.asarray(hc_y, float))
