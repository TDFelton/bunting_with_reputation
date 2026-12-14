"""Per-batter shifts to the swing-away cell rates (PLAN 1.5, substep 1.5b; D082 part 2; docs/doc.md D091-).

The swing-away models chosen in 1.5a (D090) are zone x count cell rates with no batter features, so every batter
gets the league's rates. 1.5b measures whether a batter-specific shift, estimated from his own pitches and shrunk
for small samples, predicts a new season better.

Classes are ordered with the reference class LAST, and it is never shifted:
  swing model:   (swing, take)            one shifted class: the log-odds of swinging against taking
  result model:  (whiff, foul, in_play)   two: the log-odds of a whiff, and of a foul, against a ball in play
A shift adds to a cell's log-odds, log(p_class / p_reference). With J = K - 1 shifted classes, a batter has D shift
parameters theta, and a design array A (cells x J x D) says which one moves each cell and class. Parameter
d = g * J + j moves class j in every cell of group g:
  overall:    one group (every cell), D = J
  by zone:    four groups (the cell's zone), D = 4 J
  by season:  one group per season (the stability check), D = 2 J

Prior (empirical Bayes, the idea of A1b): theta_b ~ Normal(m_b, Sigma).
  league target:           m_b = mu
  similar-hitters target:  m_b = mu + beta (nbr_b - mu), A1b's rule. nbr_b is the shift of the pooled pitches of
                           the k hitters most similar to b in (speed, xwOBA), never b himself, itself shrunk toward
                           the league prior; beta in [0, 1] is how far that average is trusted over mu.
mu, Sigma and beta are fitted by maximum marginal likelihood across batters, and k by comparing that likelihood
over a grid. Marginal likelihoods and posterior means come from adaptive Gauss-Hermite quadrature (exact up to
quadrature error) when D <= AGHQ_MAX_DIM, or from the Laplace approximation otherwise.

Log-likelihoods leave out the multinomial coefficients, which don't depend on any setting. Units: log-odds
(shifts), nats (log-likelihoods).
"""
import numpy as np
import scipy.sparse as sp
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import norm

from buntrl import config

# Slack for "this step lowered the log posterior": a few units in the last place, so rounding near the mode
# doesn't count as a worse step.
_ROUNDING_SLACK = 64 * np.finfo(float).eps


def base_logits(rates: np.ndarray) -> np.ndarray:
    """Cell rates (cells x K, all > 0, reference class last) -> each class's log-odds against the reference."""
    lr = np.log(np.asarray(rates, float))
    return lr - lr[:, -1:]


def design(groups, n_groups: int, n_shifted: int) -> np.ndarray:
    """A[c, j, d] = 1 when shift parameter d moves class j in cell c; d = (cell c's group) x n_shifted + j."""
    groups = np.asarray(groups, int)
    if groups.min() < 0 or groups.max() >= n_groups:
        raise ValueError("a cell's group is outside 0 .. n_groups - 1")
    a = np.zeros((len(groups), n_shifted, n_groups * n_shifted))
    for j in range(n_shifted):
        a[np.arange(len(groups)), j, groups * n_shifted + j] = 1.0
    return a


def shifts(a: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Shift parameters theta (..., D) -> each cell's and class's log-odds shift (..., C, J) under the design a."""
    c, j, d = a.shape
    return (theta @ a.reshape(c * j, d).T).reshape(theta.shape[:-1] + (c, j))


def log_probs(eta: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Log class probabilities when the cells' log-odds eta (cells x K) move by shift (..., cells, K - 1)."""
    j = shift.shape[-1]
    ref = np.broadcast_to(eta[:, j:], shift.shape[:-1] + (1,))
    logits = np.concatenate([eta[:, :j] + shift, ref], axis=-1)
    top = logits.max(axis=-1, keepdims=True)
    return logits - (top + np.log(np.exp(logits - top).sum(axis=-1, keepdims=True)))


class FullCov:
    """Any covariance: Sigma = L L' with L lower triangular; its diagonal is stored as logs so it stays positive."""

    def __init__(self, dim: int):
        self.dim = dim
        self.rows, self.cols = np.tril_indices(dim)
        self.on_diag = self.rows == self.cols
        self.n_params = len(self.rows)

    def matrix(self, q) -> np.ndarray:
        """The covariance Sigma (dim, dim) from the parameter vector q (L's entries, diagonal as logs)."""
        q = np.asarray(q, float)
        lower = np.zeros((self.dim, self.dim))
        lower[self.rows, self.cols] = np.where(self.on_diag, np.exp(q), q)
        return lower @ lower.T

    def start(self, sd: float) -> np.ndarray:
        """Starting q: independent shifts, each with SD sd (log-odds)."""
        return np.where(self.on_diag, np.log(sd), 0.0)

    def params(self, cov) -> np.ndarray:
        """The q whose matrix() is cov (its Cholesky factor), with L's diagonal raised to the floor if below it."""
        v = np.linalg.cholesky(np.asarray(cov, float))[self.rows, self.cols]
        return np.where(self.on_diag, np.log(np.maximum(v, config.SHIFT_MIN_SD)), v)

    def lower_bounds(self) -> np.ndarray:
        """L's diagonal is at least SHIFT_MIN_SD, so Sigma can't become singular; off-diagonals are free."""
        return np.where(self.on_diag, np.log(config.SHIFT_MIN_SD), -np.inf)


class SharedPlusGroupCov:
    """By-group shifts: a batter's shift for class j in group g = his overall shift for class j (shared by every
    group; any J x J covariance) + a group deviation (independent; its own variance for each group and class).
    So an aggressive hitter's zones inform each other, and each zone can still differ."""

    def __init__(self, n_groups: int, n_shifted: int):
        self.n_groups, self.n_shifted = n_groups, n_shifted
        self.overall = FullCov(n_shifted)
        self.dim = n_groups * n_shifted
        self.n_params = self.overall.n_params + self.dim

    def matrix(self, q) -> np.ndarray:
        """The full covariance (groups x classes, same), ordered group-major: the overall part repeated in every
        group block, plus the deviation variances on the diagonal."""
        q = np.asarray(q, float)
        k = self.overall.n_params
        shared = np.kron(np.ones((self.n_groups, self.n_groups)), self.overall.matrix(q[:k]))
        return shared + np.diag(np.exp(2 * q[k:]))

    def overall_part(self, q) -> np.ndarray:
        """Covariance of the overall (shared) shifts alone, (classes, classes)."""
        return self.overall.matrix(np.asarray(q, float)[: self.overall.n_params])

    def start(self, sd: float) -> np.ndarray:
        """Starting q: overall shifts and every deviation with SD sd (log-odds)."""
        return np.concatenate([self.overall.start(sd), np.full(self.dim, np.log(sd))])

    def params(self, cov) -> np.ndarray:
        """The q whose matrix() is cov. The overall part is an off-diagonal block (groups 0 and 1 share only it); each
        deviation variance is the diagonal minus it, raised to the floor if rounding put it below. Needs >= 2 groups."""
        cov, j = np.asarray(cov, float), self.n_shifted
        overall = cov[:j, j:2 * j]
        overall = (overall + overall.T) / 2
        dev_var = np.diag(cov) - np.tile(np.diag(overall), self.n_groups)
        return np.concatenate([self.overall.params(overall),
                               0.5 * np.log(np.maximum(dev_var, config.SHIFT_MIN_SD ** 2))])

    def lower_bounds(self) -> np.ndarray:
        """Every SD, overall and deviation, is at least SHIFT_MIN_SD (D094)."""
        return np.concatenate([self.overall.lower_bounds(), np.full(self.dim, np.log(config.SHIFT_MIN_SD))])


def _grad_hess(counts, totals, lp, a, theta, mean, prec):
    """Gradient and Hessian of each batter's log posterior (log-likelihood + normal log prior) in theta."""
    n_b, (c, j, d) = len(theta), a.shape
    a2 = a.reshape(c * j, d)
    pi = np.exp(lp[..., :j])                                              # (B, C, J)
    resid = counts[..., :j] - totals[..., None] * pi
    grad = resid.reshape(n_b, c * j) @ a2 - (theta - mean) @ prec
    # Each cell's information matrix for its J shifted classes, then summed into the D parameters:
    # hess_b = -sum_c a_c' W_bc a_c - prec.
    w = totals[..., None, None] * (pi[..., :, None] * np.eye(j) - pi[..., :, None] * pi[..., None, :])
    hess = -(a2.T @ (w @ a).reshape(n_b, c * j, d)) - prec
    return grad, hess


def posterior_modes(counts, eta, a, mean, prec, theta0=None):
    """Each batter's posterior mode of theta under the prior Normal(mean_b, prec^-1), by Newton's method.

    counts: (B, C, K), reference class last. mean: (B, D). The log posterior is a multinomial-logit log-likelihood
    plus a normal log prior, so it is strictly concave and the mode is unique; a step that would lower it is halved.
    Returns theta (B, D), the log posterior at theta without the prior's normalizing constant (B,), and its
    Hessian (B, D, D).
    """
    counts = np.asarray(counts, float)
    totals = counts.sum(axis=2)

    def value(th):
        lp = log_probs(eta, shifts(a, th))
        dev = th - mean
        return (counts * lp).sum(axis=(1, 2)) - 0.5 * ((dev @ prec) * dev).sum(axis=1), lp

    theta = np.array(mean if theta0 is None else theta0, float)
    f, lp = value(theta)
    for _ in range(config.NEWTON_MAX_ITER):
        grad, hess = _grad_hess(counts, totals, lp, a, theta, mean, prec)
        step = np.linalg.solve(-hess, grad[..., None])[..., 0]
        if np.abs(step).max() < config.NEWTON_TOL:
            break
        t = np.ones(len(theta))
        for _ in range(config.NEWTON_MAX_HALVINGS):
            f_new, lp_new = value(theta + t[:, None] * step)
            worse = f_new < f - _ROUNDING_SLACK * (1 + np.abs(f))
            if not worse.any():
                break
            t[worse] /= 2
        else:
            raise RuntimeError("Newton step halving failed: the log posterior should be concave")
        theta, f, lp = theta + t[:, None] * step, f_new, lp_new
    else:
        raise RuntimeError(f"Newton did not converge in {config.NEWTON_MAX_ITER} steps")
    _, hess = _grad_hess(counts, totals, lp, a, theta, mean, prec)
    return theta, f, hess


def laplace(counts, eta, a, mean, cov, theta0=None):
    """Laplace approximation. Returns each batter's log marginal likelihood, his posterior mean (approximated by the
    mode) and the mode."""
    theta, f, hess = posterior_modes(counts, eta, a, mean, np.linalg.inv(cov), theta0)
    logml = f - 0.5 * np.linalg.slogdet(cov)[1] - 0.5 * np.linalg.slogdet(-hess)[1]
    return logml, theta, theta


def aghq(counts, eta, a, mean, cov, theta0=None):
    """Adaptive Gauss-Hermite quadrature: AGHQ_NODES per dimension, centred on each batter's posterior mode and
    scaled by its curvature. Exact up to quadrature error. Returns each batter's log marginal likelihood, posterior
    mean and posterior mode."""
    counts = np.asarray(counts, float)
    d = a.shape[2]
    prec = np.linalg.inv(cov)
    theta, _, hess = posterior_modes(counts, eta, a, mean, prec, theta0)
    x1, w1 = hermgauss(config.AGHQ_NODES)
    x = np.stack(np.meshgrid(*[x1] * d, indexing="ij"), -1).reshape(-1, d)
    logw = np.log(np.stack(np.meshgrid(*[w1] * d, indexing="ij"), -1).reshape(-1, d)).sum(axis=1) + (x ** 2).sum(axis=1)
    chol = np.linalg.cholesky(np.linalg.inv(-hess))
    const = -0.5 * np.linalg.slogdet(cov)[1] - 0.5 * d * np.log(2 * np.pi)
    logml, post = np.empty(len(theta)), np.empty_like(theta)
    c, k = counts.shape[1:]
    for s in range(0, len(theta), config.SHIFT_CHUNK):
        sl = slice(s, s + config.SHIFT_CHUNK)
        nb = len(theta[sl])
        nodes = theta[sl, None, :] + np.sqrt(2) * (x @ chol[sl].transpose(0, 2, 1))      # (b, Q, D)
        lp = log_probs(eta, shifts(a, nodes)).reshape(nb, len(x), c * k)
        ll = (lp @ counts[sl].reshape(nb, c * k, 1))[..., 0]
        dev = nodes - mean[sl, None, :]
        terms = logw + ll - 0.5 * ((dev @ prec) * dev).sum(axis=2) + const
        log_jac = 0.5 * d * np.log(2) + np.log(np.diagonal(chol[sl], axis1=1, axis2=2)).sum(axis=1)
        total = logsumexp(terms, axis=1)
        logml[sl] = total + log_jac
        post[sl] = (np.exp(terms - total[:, None])[:, None, :] @ nodes)[:, 0, :]
    return logml, post, theta


def fit_prior(counts, eta, a, cov_model, method: str, nbr=None, p0=None, max_iter: int = config.SHIFT_FIT_MAX_ITER) -> dict:
    """The prior's settings by maximum marginal likelihood over the batters in counts (B, C, K).

    nbr (B, D): each batter's similar-hitters shift for A1b's target; None for the league target. method is
    "aghq" or "laplace". Returns the settings, each batter's posterior mean and mode, the total log marginal
    likelihood, the optimizer's record, and the objective (negative log marginal likelihood of the parameter
    vector) for the CIs.
    """
    integrate = {"aghq": aghq, "laplace": laplace}[method]
    n_b, d = counts.shape[0], a.shape[2]
    nc = cov_model.n_params

    def unpack(p):
        mu, cov = p[:d], cov_model.matrix(p[d:d + nc])
        beta = float(expit(p[d + nc])) if nbr is not None else 0.0
        mean = np.tile(mu, (n_b, 1)) if nbr is None else mu + beta * (nbr - mu)
        return mu, cov, beta, mean

    memo = {}

    def objective(p):
        mu, cov, beta, mean = unpack(np.asarray(p, float))
        logml, _, mode = integrate(counts, eta, a, mean, cov, memo.get("mode"))
        memo["mode"] = mode
        return -float(logml.sum())

    if p0 is None:
        p0 = np.concatenate([np.zeros(d), cov_model.start(config.SHIFT_INIT_SD)] + ([np.zeros(1)] if nbr is not None else []))
    # Central-difference gradients, and a stop on the gradient rather than on SciPy's relative-reduction rule, which
    # with |f| near 7e5 nats stops on any step gaining under ~0.002 nats and left flat settings near their start.
    # Every SD in the prior has a floor (SHIFT_MIN_SD) so the covariance stays invertible; mu and beta are free.
    lower = np.concatenate([np.full(d, -np.inf), cov_model.lower_bounds()] + ([np.full(1, -np.inf)] if nbr is not None else []))
    res = minimize(objective, p0, method="L-BFGS-B", jac="3-point", bounds=[(lo, None) for lo in lower],
                   options={"maxiter": max_iter, "maxfun": config.SHIFT_FIT_MAX_FUN,
                            "gtol": config.SHIFT_FIT_GTOL, "ftol": config.SHIFT_FIT_FTOL})
    mu, cov, beta, mean = unpack(res.x)
    logml, post, mode = integrate(counts, eta, a, mean, cov)
    # L-BFGS-B holds an active bound exactly. There the slope may point past the floor; the projected gradient
    # (what the stopping rule uses) counts only slopes that could still improve the fit.
    on_floor = np.isfinite(lower) & np.isclose(res.x, lower)
    projected = np.where(on_floor & (res.jac > 0), 0.0, res.jac)
    return {"method": method, "mu": mu, "cov": cov, "beta": beta, "prior_mean": mean, "post": post, "mode": mode,
            "logml": float(logml.sum()), "x": res.x, "success": bool(res.success), "n_iter": int(res.nit),
            "message": str(res.message), "max_abs_gradient": float(np.abs(projected).max()),
            "params_on_sd_floor": np.flatnonzero(on_floor).tolist(), "objective": objective, "unpack": unpack}


def fit_to_convergence(counts, eta, a, cov_model, method: str, nbr=None, p0=None,
                       max_iter: int = config.SHIFT_REFIT_MAX_ITER, max_rounds: int = config.SHIFT_REFIT_MAX_ROUNDS,
                       log=None) -> dict:
    """fit_prior, restarted from its own answer until the projected gradient is at most SHIFT_FIT_GTOL.

    L-BFGS-B can stop on its iteration cap, or on its relative-reduction rule even with ftol = 1e-15 (the objective is
    near 7e5 nats), with a slope still above the target (D096). A restart from the last x clears its curvature memory.
    SciPy's success flag is not trusted: only the gradient decides. Returns the last fit plus 'rounds' (each round's
    iterations, stop message, largest slope and log marginal likelihood) and 'converged'.
    """
    rounds = []
    for _ in range(max_rounds):
        fit = fit_prior(counts, eta, a, cov_model, method, nbr=nbr, p0=p0, max_iter=max_iter)
        rounds.append({k: fit[k] for k in ("n_iter", "message", "max_abs_gradient", "logml")})
        if log is not None:
            log(f"  round {len(rounds)}: {fit['n_iter']} iterations, slope {fit['max_abs_gradient']:.1e}, "
                f"logml {fit['logml']:.4f}, {fit['message'][:40]}")
        converged = fit["max_abs_gradient"] <= config.SHIFT_FIT_GTOL
        if converged:
            break
        p0 = fit["x"]
    fit.update(rounds=rounds, converged=converged)
    return fit


def similar_hitters(features, self_pos, train_features, k: int) -> np.ndarray:
    """For each batter (rows of features, already standardized), the positions of the k nearest training batters
    by Euclidean distance. self_pos[i] is row i's own position among the training batters, or -1 if he isn't one;
    a batter is never his own neighbor."""
    if k >= len(train_features):
        raise ValueError(f"k = {k} needs more than {len(train_features)} training batters")
    dist = ((features[:, None, :] - train_features[None, :, :]) ** 2).sum(axis=2)
    own = np.asarray(self_pos) >= 0
    dist[np.flatnonzero(own), np.asarray(self_pos)[own]] = np.inf
    return np.argsort(dist, axis=1, kind="stable")[:, :k]


def neighbor_shifts(train_counts, neighbors, eta, a, mu, cov) -> np.ndarray:
    """Each batter's similar-hitters shift: the posterior mode of the k neighbors' pooled pitches under the league
    prior Normal(mu, cov), so a thin neighborhood is itself pulled toward the league (A1b)."""
    n, k = neighbors.shape
    pick = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), neighbors.ravel())), shape=(n, len(train_counts)))
    pooled = (pick @ train_counts.reshape(len(train_counts), -1)).reshape((n,) + train_counts.shape[1:])
    theta, _, _ = posterior_modes(pooled, eta, a, np.tile(mu, (n, 1)), np.linalg.inv(cov))
    return theta


def similar_prior_means(features, train_features, train_counts, eta, a, k: int, league_mu, league_cov, mu, beta,
                        self_pos=None) -> np.ndarray:
    """A1b's prior mean mu + beta (nbr - mu) for each row of features (standardized speed and xwOBA), with nbr the
    shift of its k nearest training batters' pooled pitches under the league prior (league_mu, league_cov), as in
    the fit. For a hitter with no training pitches this is his whole shift (D105). self_pos as in similar_hitters;
    None means no row is a training batter. Units: log-odds, (rows, D)."""
    features = np.atleast_2d(np.asarray(features, float))
    if self_pos is None:
        self_pos = np.full(len(features), -1)
    nbr = neighbor_shifts(train_counts, similar_hitters(features, self_pos, train_features, k), eta, a,
                          league_mu, league_cov)
    return mu + beta * (nbr - mu)


def numerical_hessian(fun, x, h: float = config.HESSIAN_STEP) -> np.ndarray:
    """Central-difference Hessian of a scalar function."""
    x = np.asarray(x, float)
    n = len(x)
    out = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
            out[i, j] = out[j, i] = (fun(x + ei + ej) - fun(x + ei - ej) - fun(x - ei + ej) + fun(x - ei - ej)) / (4 * h * h)
    return out


def wald_interval(g, x, hessian, h: float = config.HESSIAN_STEP, level: float = config.CI_LEVEL) -> tuple:
    """Interval for g(x) by the delta method, from the Hessian of the negative log marginal likelihood at its
    minimum x. Returns (estimate, lower, upper, standard error), all on g's scale."""
    x = np.asarray(x, float)
    grad = np.array([(g(x + e) - g(x - e)) / (2 * h) for e in np.eye(len(x)) * h])
    se = float(np.sqrt(grad @ np.linalg.inv(hessian) @ grad))
    z = norm.ppf(0.5 + level / 2)
    est = float(g(x))
    return est, est - z * se, est + z * se, se
