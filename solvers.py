"""Two local solvers for fitting an unknown point to measured distances."""
from dataclasses import dataclass
import numpy as np
from numpy.linalg import norm, lstsq


def ranges(x, anchors):
    """Return the Euclidean distances from x to all anchors."""
    return norm(x - anchors, axis=1)


def jacobian(x, anchors):
    """Each row points from an anchor toward x. The derivative needs nonzero range."""
    d = ranges(x, anchors)
    if d.min() < 1.e-14:
        raise ValueError("At an anchor the distance derivative is undefined.")
    return (x - anchors) / d[:, None]


@dataclass
class Result:
    """Final state and histories indexed by trial number, starting at zero."""

    x: np.ndarray
    residual: float
    gradient: float
    trials: int
    rejected: int
    status: str
    history: list
    positions: list
    decisions: list


def solve(anchors, d, start, method, tol=1.e-10, limit=100, initial=0.01):
    """Run full-step GN or adaptive LM. Rejected proposals count toward limit.

    Positions and residuals are indexed by trial, with the initial point at 0.
    A rejected trial repeats the retained point. Copy x because GN updates in place.
    For LM, solve the augmented system directly and update damping according
    to the ratio of actual reduction to predicted (unpenalized) reduction.
    """
    if method not in ('GN', 'LM'):
        raise ValueError(method)
    x = np.array(start, dtype=float)
    mu = initial
    history, positions, decisions = [], [], ["initial"]
    rejected = 0
    for k in range(limit + 1):
        current = ranges(x, anchors)
        r = current - d
        history.append(norm(r))
        positions.append(x.copy())
        try:
            J = jacobian(x, anchors)
        except ValueError:
            g, status = np.inf, 'anchor'
            break
        g = norm(J.T @ r, np.inf)
        if g <= tol:
            status = 'stationary'
            break
        if k == limit:
            status = 'budget'
            break
        if method == 'GN':
            decisions.append("accepted")
            x += lstsq(J, -r, rcond=None)[0]
            continue
        # Identity damping via an augmented least-squares system.
        A = np.vstack((J, np.sqrt(mu) * np.eye(2)))
        p = lstsq(A, np.r_[-r, 0., 0.], rcond=None)[0]
        # Difference of squares avoids subtracting nearly equal squared norms.
        step = J @ p
        pred = -step @ (r + 0.5 * step)
        candidate = ranges(x + p, anchors)
        trial = candidate - d
        change = (2 * (x - anchors) + p) @ p / (candidate + current)
        actual = -0.5 * (change @ (r + trial))
        rho = actual / pred if pred > 0 else -np.inf
        decisions.append("accepted" if rho > 0 else "rejected")
        if rho > 0:
            x += p
        else:
            rejected += 1
        if rho < 0.25:
            mu = min(4 * mu, 1.e16)
        elif rho > 0.75:
            mu = max(mu / 3, 1.e-16)
    return Result(x, norm(r), g, k, rejected, status, history, positions, decisions)
