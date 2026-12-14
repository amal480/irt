"""V2 live student ratings: Bayesian Elo (mean and variance) with an offset for repeated questions.

Everything here is on the **logit scale**: logit = (rating - R0) ln 10 / S, so 0 is the average and one logit is
S / ln 10 (about 174) rating points. The chance of a correct answer is

    p = 1 / (1 + exp(-(m - b + off)))

with ``m`` the student's mean, ``b`` the question's calibrated rating in logits (0 for a question not seen in
calibration) and ``off`` the repeat offset (0 for a first attempt).

**Student update** (one answer, y = 1 right, 0 wrong; a kept skip is 0)::

    v = v + tau^2                 the student may have changed since the last answer
    p = as above                  the prediction, made before the answer is used
    v = 1 / (1 / v + p (1 - p))   the answer adds information
    m = m + v (y - p)             move by (step size v) x (surprise y - p)

A new student starts at the mean and variance of all students' ratings in the latest calibration.

**Repeat offset.** On a question the student answered before, with their last answer to it right (R) or wrong (W)
and ``short`` = that answer was less than ``repeat_short_days`` ago::

    off = bR [R] + bW [W] + gR [R and short] + gW [W and short]

**Fitted at each calibration** on the calibration answers only (``fit_live``):

1. tau: the value on the grid 0, 0.01, ..., 0.60 whose replay of the calibration answers, each predicted before it
   is used, has the highest log-likelihood (ties: the smaller tau);
2. the offsets (bR, bW, gR, gW): logistic regression on the repeat answers of a replay without offsets, the replay's
   m - b as a fixed offset, ridge ``offset_ridge`` (Newton's method);
3. tau again with the offsets, then the offsets again with that tau;
4. a final replay gives every student's (m, v) and last answer per question.

This is the Laplace (Kalman-filter) form of Elo, the same family as Glicko (Glickman 1999).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from .config import Config
from .records import Response

StudentKey = tuple[str, str]           # (student_id, topic_id)
LastAnswer = tuple[bool, datetime]      # (was it right, when)
Offsets = tuple[float, float, float, float]
NO_OFFSETS: Offsets = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class LiveParams:
    """What the live update needs besides the question ratings; fitted at each calibration."""

    tau: float
    offsets: Offsets = NO_OFFSETS
    start_mean: float = 0.0             # a new student's m (logits)
    start_var: float = 1.0              # a new student's v


def to_logit(rating: float, cfg: Config) -> float:
    return (rating - cfg.initial_rating) * math.log(10.0) / cfg.scale


def to_rating(logit: float, cfg: Config) -> float:
    return cfg.initial_rating + logit * cfg.scale / math.log(10.0)


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 50.0), -50.0)))


def repeat_features(prev: LastAnswer | None, at: datetime, cfg: Config) -> tuple[float, float, float, float] | None:
    """(R, W, R and short, W and short) for a repeat; None for a first attempt."""
    if prev is None:
        return None
    right = 1.0 if prev[0] else 0.0
    short = 1.0 if (at - prev[1]).total_seconds() < cfg.repeat_short_days * 86400.0 else 0.0
    return right, 1.0 - right, right * short, (1.0 - right) * short


def repeat_offset(prev: LastAnswer | None, at: datetime, offsets: Offsets, cfg: Config) -> float:
    f = repeat_features(prev, at, cfg)
    return 0.0 if f is None else sum(a * x for a, x in zip(offsets, f, strict=True))


def step(m: float, v: float, b: float, off: float, y: float, tau: float) -> tuple[float, float, float]:
    """One answer: returns (prediction made before the answer, new m, new v)."""
    v += tau * tau
    p = sigmoid(m - b + off)
    v = 1.0 / (1.0 / v + p * (1.0 - p))
    return p, m + v * (y - p), v


def start_values(student_ratings: Mapping[StudentKey, float], cfg: Config) -> tuple[float, float]:
    """(mean, variance) of the calibration's student ratings in logits (population variance); (0, 1) with fewer than
    two students."""
    th = [to_logit(x, cfg) for x in student_ratings.values()]
    if len(th) < 2:
        return 0.0, 1.0
    mean = sum(th) / len(th)
    return mean, sum((x - mean) ** 2 for x in th) / len(th)


@dataclass
class ReplayResult:
    loglik: float
    states: dict[StudentKey, tuple[float, float]]
    last_answers: dict[tuple[str, str], LastAnswer]


def replay(ordered: Sequence[Response], question_logits: Mapping[str, float], params: LiveParams, cfg: Config,
           use_offsets: bool = True, design: list | None = None) -> ReplayResult:
    """Replay answers in the given (time) order from fresh students. ``design``, if a list, receives
    (m - b, R, W, R short, W short, y) for every repeat answer (used to fit the offsets)."""
    states: dict[StudentKey, tuple[float, float]] = {}
    last: dict[tuple[str, str], LastAnswer] = {}
    ll = 0.0
    for r in ordered:
        key = (r.student_id, r.topic_id)
        m, v = states.get(key, (params.start_mean, params.start_var))
        b = question_logits.get(r.question_id, 0.0)
        prev = last.get((r.student_id, r.question_id))
        f = repeat_features(prev, r.answered_at, cfg)
        off = 0.0
        if f is not None and use_offsets:
            off = sum(a * x for a, x in zip(params.offsets, f, strict=True))
        y = 1.0 if r.is_correct else 0.0
        if design is not None and f is not None:
            design.append((m - b, *f, y))
        p, m, v = step(m, v, b, off, y, params.tau)
        ll += math.log(max(p if y else 1.0 - p, 1e-12))
        states[key] = (m, v)
        last[(r.student_id, r.question_id)] = (bool(r.is_correct), r.answered_at)
    return ReplayResult(ll, states, last)


def fit_tau(ordered: Sequence[Response], question_logits: Mapping[str, float], params: LiveParams, cfg: Config,
            use_offsets: bool) -> float:
    """The grid tau with the highest replay log-likelihood (ties: the smaller tau)."""
    best, best_ll = 0.0, -math.inf
    for tau in cfg.tau_grid():
        ll = replay(ordered, question_logits, _with(params, tau=tau), cfg, use_offsets).loglik
        if ll > best_ll:
            best, best_ll = tau, ll
    return best


def fit_offsets(design: Sequence[tuple[float, ...]], ridge: float) -> Offsets:
    """Maximum penalised likelihood of y ~ Bernoulli(sigmoid(z + x . w)), penalty ridge |w|^2 / 2, by Newton's method
    (the problem is convex). All zeros without repeat answers."""
    if not design:
        return NO_OFFSETS
    w = [0.0, 0.0, 0.0, 0.0]
    for _ in range(100):
        grad = [ridge * wi for wi in w]
        hess = [[ridge if i == j else 0.0 for j in range(4)] for i in range(4)]
        for z, *x, y in design:
            q = sigmoid(z + sum(wi * xi for wi, xi in zip(w, x, strict=True)))
            g, h = q - y, q * (1.0 - q)
            for i in range(4):
                if x[i]:
                    grad[i] += g * x[i]
                    for j in range(4):
                        if x[j]:
                            hess[i][j] += h * x[i] * x[j]
        delta = _solve(hess, grad)
        w = [wi - di for wi, di in zip(w, delta, strict=True)]
        if max(abs(d) for d in delta) < 1e-12:
            break
    return tuple(w)  # type: ignore[return-value]


def fit_live(ordered: Sequence[Response], question_ratings: Mapping[str, float],
             student_ratings: Mapping[StudentKey, float], cfg: Config) -> tuple[LiveParams, ReplayResult]:
    """The live part of a calibration run (steps 1-4 of the module docstring) on the calibration answers in time
    order. Returns the fitted parameters and the final replay (each student's (m, v) and last answers)."""
    logits = {q: to_logit(x, cfg) for q, x in question_ratings.items()}
    mean, var = start_values(student_ratings, cfg)
    params = LiveParams(tau=0.0, start_mean=mean, start_var=var)
    params = _with(params, tau=fit_tau(ordered, logits, params, cfg, use_offsets=False))
    if cfg.repeat_offset:
        for _ in range(2):
            design: list = []
            replay(ordered, logits, params, cfg, use_offsets=False, design=design)
            params = _with(params, offsets=fit_offsets(design, cfg.offset_ridge))
            if _ == 0:
                params = _with(params, tau=fit_tau(ordered, logits, params, cfg, use_offsets=True))
    final = replay(ordered, logits, params, cfg, use_offsets=cfg.repeat_offset)
    return params, final


# --------------------------------------------------------------------------- helpers


def _with(params: LiveParams, **changes) -> LiveParams:
    return LiveParams(**{**params.__dict__, **changes})


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a x = b (small, symmetric positive definite) by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x
