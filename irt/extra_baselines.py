"""The stronger baselines V2 was compared with, beyond the paper's (`irt.baselines`): Elo with an uncertainty-based K,
TrueSkill Through Time, Rasch with abilities updated after every answer, Rasch with a practice term, and Best-LR.

Every function takes the calibration responses and the held-out responses and returns, for every held-out response,
the predicted chance of a correct answer made before that answer (predict, then update). Both lists are put in time
order first. None uses the method's adjustments (fatigue, guessing, repeats, hints, discrimination). Scale: logits.

Settings are chosen by the tuning rule used for the reported results (`tune`): fit on the calibration rows before a
validation slice, predict the slice forwards, keep the setting with the lowest log-loss (ties: the first in grid
order), with the grid-edge rule (a choice on an edge of its grid adds one step beyond that edge, once). Then refit on
all calibration rows with that setting. `V3_SETTINGS` holds the settings chosen on the 17 Sep - 11 Nov 2026 data; the
fresh-month results used them unchanged.

Needs numpy (all), scipy (TrueSkill Through Time, Best-LR), scikit-learn (Best-LR) and trueskillthroughtime 1.1.0
(TrueSkill Through Time). They are imported only when the method that needs them is called.

  elo_uncertainty   Elo with Pelanek's uncertainty function K(n) = a / (1 + b n) for students and questions (one (a, b)
                    for both; n = that student's or question's earlier answers). Pelanek (2016), Computers & Education.
                    P = sigmoid(theta - d); ratings start at 0; students and questions both keep updating.
  rasch_online      Rasch (1PL) by marginal maximum likelihood (difficulty prior N(0, 2^2), abilities N(0, sigma^2),
                    41-node quadrature). Held-out period: questions fixed; each student's ability posterior updated
                    after every answer from all their answers so far; prediction = posterior predictive. Untuned.
  rasch_practice    Explanatory Rasch with a practice term (Abbakumov et al. 2019; related: AFM, Cen et al. 2006):
                    P = sigmoid(theta_s + delta x - b_q), x = the student's earlier answers in the subject / 100. One
                    practice effect for everyone. Marginal ML as above; held-out period as above. Untuned.
  trueskill_through_time
                    TrueSkill Through Time (Dangauthier et al. 2007; library trueskillthroughtime 1.1.0): an answer is a
                    game student vs question; time in whole minutes from the first calibration answer; questions do not
                    drift; student drift gamma and the prior SD tuned; beta 1; smoothing over the calibration answers
                    only (at most 10 passes, step < 0.005). Held-out period forwards only: the student's variance grows
                    by gamma^2 per minute elapsed, predict, then a TrueSkill update of the student (question fixed).
  best_lr           Best-LR without the student term (Gervet et al. 2020): question and skill indicators, log(1 + count)
                    of the student's earlier right and wrong answers overall and per skill (skill = the topic column,
                    which is the subject). L2 strength C tuned over its published grid. Counts keep updating.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence

from .preprocessing import chronological
from .records import Response

METHODS = ("Elo (uncertainty K)", "TrueSkill Through Time", "Rasch (online ability)", "Rasch + practice",
           "Best-LR (no student term)")

# Tuning grids, one list per dimension, and the one-step extension beyond each edge (None = natural bound, not extended).
AXES = {
    "Elo (uncertainty K)": [[0.2, 0.4, 0.8, 1.2, 1.6], [0.01, 0.05, 0.2]],          # a (logits), b
    "TrueSkill Through Time": [[0.0, 0.001, 0.003, 0.01, 0.03], [1.0, 1.5, 2.5]],   # gamma per sqrt(minute), prior SD
    "Best-LR (no student term)": [[0.1, 1.0, 10.0]],                                # C, Gervet et al.'s grid
}
EXTEND = {
    "Elo (uncertainty K)": [(0.1, 2.0), (0.002, 0.8)],
    "TrueSkill Through Time": [(None, 0.1), (0.5, 4.0)],
    "Best-LR (no student term)": [(0.01, 100.0)],
}
TUNED = tuple(AXES)

# Settings chosen on the 17 Sep - 11 Nov 2026 data by the tuning rule (Elo: (a, b); TTT: (gamma, prior SD); Best-LR: C).
V3_SETTINGS = {
    "english": {"Elo (uncertainty K)": (0.4, 0.01), "TrueSkill Through Time": (0.01, 1.0),
                "Best-LR (no student term)": 1.0},
    "general_awareness": {"Elo (uncertainty K)": (0.4, 0.002), "TrueSkill Through Time": (0.03, 1.0),
                          "Best-LR (no student term)": 0.1},
    "general_intelligence_reasoning": {"Elo (uncertainty K)": (0.8, 0.05), "TrueSkill Through Time": (0.01, 1.0),
                                       "Best-LR (no student term)": 100.0},
    "quantitative_aptitude": {"Elo (uncertainty K)": (1.2, 0.05), "TrueSkill Through Time": (0.03, 1.5),
                              "Best-LR (no student term)": 100.0},
}

PRIOR_VAR = 4.0          # difficulty prior variance (logits^2) of both Rasch models


# --------------------------------------------------------------------------- Elo, uncertainty-based K
def elo_uncertainty(train: Sequence[Response], test: Sequence[Response], a: float, b: float) -> dict[str, float]:
    th: dict[str, float] = {}
    d: dict[str, float] = {}
    ns: dict[str, int] = defaultdict(int)
    nq: dict[str, int] = defaultdict(int)
    out: dict[str, float] = {}
    for rows, scored in ((chronological(train), False), (chronological(test), True)):
        for r in rows:
            s, q = th.get(r.student_id, 0.0), d.get(r.question_id, 0.0)
            p = 1.0 / (1.0 + math.exp(-max(min(s - q, 50.0), -50.0)))
            if scored:
                out[r.response_id] = p
            e = (1.0 if r.is_correct else 0.0) - p
            th[r.student_id] = s + a / (1.0 + b * ns[r.student_id]) * e
            d[r.question_id] = q - a / (1.0 + b * nq[r.question_id]) * e
            ns[r.student_id] += 1
            nq[r.question_id] += 1
    return out


# --------------------------------------------------------------------------- Rasch, online ability
def _rasch_mml(train, x=None, n_nodes=41, iters=300, tol=1e-4):
    """Marginal ML fit of Rasch, or of Rasch + practice when x (practice covariate per row) is given.
    Returns ({question: b}, sigma, delta, converged)."""
    import numpy as np

    qs = sorted({r.question_id for r in train})
    ss = sorted({r.student_id for r in train})
    qi = {q: i for i, q in enumerate(qs)}
    si = {s: i for i, s in enumerate(ss)}
    q = np.array([qi[r.question_id] for r in train])
    s = np.array([si[r.student_id] for r in train])
    y = np.array([float(r.is_correct) for r in train])
    practice = x is not None
    xv = np.array([x[r.response_id] for r in train]) if practice else np.zeros(len(train))
    nodes, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    logw = np.log(w / w.sum())
    right = np.bincount(q, y, len(qs))
    tot = np.bincount(q, minlength=len(qs)).astype(float)
    p0 = (right + 0.5) / (tot + 1.0)
    b = np.log((1 - p0) / p0)
    sigma, delta, conv = 1.0, 0.0, False
    for _ in range(iters):
        th = sigma * nodes
        z = th[None, :] + delta * xv[:, None] - b[q][:, None] if practice else th[None, :] - b[q][:, None]
        ll = np.where(y[:, None] == 1, -np.logaddexp(0, -z), -np.logaddexp(0, z))
        L = np.stack([np.bincount(s, ll[:, k], len(ss)) for k in range(n_nodes)], 1) + logw
        L -= L.max(1, keepdims=True)
        post = np.exp(L)
        post /= post.sum(1, keepdims=True)
        W = post[s]
        b_old, d_old = b.copy(), delta
        for _ in range(3):
            zz = th[None, :] + delta * xv[:, None] - b[q][:, None] if practice else th[None, :] - b[q][:, None]
            pk = 1 / (1 + np.exp(-zz))
            f = np.bincount(q, (W * (y[:, None] - pk)).sum(1), len(qs))
            fp = np.bincount(q, (W * pk * (1 - pk)).sum(1), len(qs))
            b = np.clip(b - (f + b / PRIOR_VAR) / (fp + 1.0 / PRIOR_VAR), -8, 8)
            if practice:
                pk = 1 / (1 + np.exp(-(th[None, :] + delta * xv[:, None] - b[q][:, None])))
                g = float((W * (y[:, None] - pk) * xv[:, None]).sum())
                h = float((W * pk * (1 - pk) * (xv ** 2)[:, None]).sum())
                if h > 0:
                    delta += g / h
        sig_new = float(np.sqrt((post * th[None, :] ** 2).sum(1).mean()))
        done = np.max(np.abs(b - b_old)) < tol and abs(sig_new - sigma) < tol
        if practice:
            done = done and abs(delta - d_old) < tol
        sigma = sig_new
        if done:
            conv = True
            break
    return dict(zip(qs, b)), sigma, delta, conv


def _posterior_predictive(train, test, b, sigma, delta=0.0, x=None, n_nodes=41):
    import numpy as np

    bmean = float(np.mean(list(b.values())))
    nodes, wts = np.polynomial.hermite_e.hermegauss(n_nodes)
    th = sigma * nodes
    logw = np.log(wts / wts.sum())
    lp: dict = {}
    out: dict[str, float] = {}
    for rows, scored in ((train, False), (test, True)):
        for r in rows:
            cur = lp.get(r.student_id, logw)
            shift = delta * x[r.response_id] if x is not None else 0.0
            if x is not None:
                pn = 1.0 / (1.0 + np.exp(-(th + shift - b.get(r.question_id, bmean))))
            else:
                pn = 1.0 / (1.0 + np.exp(-(th - b.get(r.question_id, bmean))))
            if scored:
                post = np.exp(cur - cur.max())
                out[r.response_id] = float((post * pn).sum() / post.sum())
            lp[r.student_id] = cur + (np.log(pn) if r.is_correct else np.log(1.0 - pn))
    return out


def rasch_online(train: Sequence[Response], test: Sequence[Response]) -> dict[str, float]:
    train, test = chronological(train), chronological(test)
    b, sigma, _, _ = _rasch_mml(train)
    return _posterior_predictive(train, test, b, sigma)


def rasch_practice(train: Sequence[Response], test: Sequence[Response]) -> dict[str, float]:
    train, test = chronological(train), chronological(test)
    counts: dict[str, int] = defaultdict(int)
    x: dict[str, float] = {}
    for r in train + test:
        x[r.response_id] = counts[r.student_id] / 100.0
        counts[r.student_id] += 1
    b, sigma, delta, _ = _rasch_mml(train, x)
    return _posterior_predictive(train, test, b, sigma, delta, x)


# --------------------------------------------------------------------------- TrueSkill Through Time
def _minute(r: Response, t0) -> int:
    return int((r.answered_at - t0).total_seconds() // 60)


def trueskill_through_time(train: Sequence[Response], test: Sequence[Response], gamma: float,
                           prior_sd: float) -> dict[str, float]:
    import trueskillthroughtime as ttt
    from scipy import stats

    train, test = chronological(train), chronological(test)
    t0 = min(r.answered_at for r in train)
    comp, res, times = [], [], []
    for r in train:
        comp.append([["s" + r.student_id], ["q" + r.question_id]])
        res.append([1, 0] if r.is_correct else [0, 1])
        times.append(_minute(r, t0))
    priors = {"q" + q: ttt.Player(ttt.Gaussian(0.0, prior_sd), beta=1.0, gamma=0.0)
              for q in {r.question_id for r in train}}
    h = ttt.History(comp, res, times, priors=priors, mu=0.0, sigma=prior_sd, beta=1.0, gamma=gamma)
    h.convergence(epsilon=0.005, iterations=10, verbose=False)
    curves = h.learning_curves()
    stud = {k[1:]: [cv[-1][1].mu, cv[-1][1].sigma ** 2, cv[-1][0]] for k, cv in curves.items() if k.startswith("s")}
    qv = {k[1:]: (cv[-1][1].mu, cv[-1][1].sigma ** 2) for k, cv in curves.items() if k.startswith("q")}
    out: dict[str, float] = {}
    for r in test:
        t = _minute(r, t0)
        m, v, last = stud.get(r.student_id, [0.0, prior_sd ** 2, t])
        v += gamma ** 2 * max(t - last, 0)
        mq, vq = qv.get(r.question_id, (0.0, prior_sd ** 2))
        c = math.sqrt(2.0 + v + vq)
        z = (m - mq) / c
        out[r.response_id] = float(stats.norm.cdf(z))
        sgn = 1.0 if r.is_correct else -1.0
        xx = sgn * z
        lam = float(math.exp(stats.norm.logpdf(xx) - stats.norm.logcdf(xx)))
        m += sgn * v / c * lam
        v *= max(1.0 - v / c ** 2 * lam * (lam + xx), 1e-6)
        stud[r.student_id] = [m, v, t]
    return out


# --------------------------------------------------------------------------- Best-LR
def best_lr(train: Sequence[Response], test: Sequence[Response], C: float) -> dict[str, float]:
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression

    train, test = chronological(train), chronological(test)
    rows = [(r, True) for r in train] + [(r, False) for r in test]
    c_s, f_s, c_k, f_k = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    feats = []
    for r, _ in rows:
        s, k = r.student_id, r.topic_id
        feats.append([("q:" + r.question_id, 1.0), ("sk:" + k, 1.0), ("c", math.log1p(c_s[s])),
                      ("f", math.log1p(f_s[s])), ("skc:" + k, math.log1p(c_k[(s, k)])),
                      ("skf:" + k, math.log1p(f_k[(s, k)]))])
        if r.is_correct:
            c_s[s] += 1
            c_k[(s, k)] += 1
        else:
            f_s[s] += 1
            f_k[(s, k)] += 1
    index: dict[str, int] = {}
    for (r, in_train), f in zip(rows, feats):
        if in_train:
            for name, _ in f:
                index.setdefault(name, len(index))

    def matrix(fs):
        ri, ci, dv = [], [], []
        for n, f in enumerate(fs):
            for name, val in f:
                j = index.get(name)
                if j is not None and val != 0:
                    ri.append(n)
                    ci.append(j)
                    dv.append(val)
        return sparse.csr_matrix((dv, (ri, ci)), shape=(len(fs), len(index)))

    ntr = len(train)
    clf = LogisticRegression(C=C, max_iter=3000).fit(matrix(feats[:ntr]), [int(r.is_correct) for r in train])
    p = clf.predict_proba(matrix(feats[ntr:]))[:, 1]
    return {r.response_id: float(v) for r, v in zip(test, p)}


# --------------------------------------------------------------------------- running and tuning
def predict(method: str, train: Sequence[Response], test: Sequence[Response], setting=None) -> dict[str, float]:
    """Held-out predictions of one baseline; ``setting`` is required for the tuned methods (see V3_SETTINGS)."""
    if method == "Elo (uncertainty K)":
        return elo_uncertainty(train, test, *setting)
    if method == "TrueSkill Through Time":
        return trueskill_through_time(train, test, *setting)
    if method == "Best-LR (no student term)":
        return best_lr(train, test, setting)
    if method == "Rasch (online ability)":
        return rasch_online(train, test)
    if method == "Rasch + practice":
        return rasch_practice(train, test)
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


def log_loss(pred: dict[str, float], rows: Sequence[Response]) -> float:
    total = 0.0
    for r in rows:
        p = min(max(pred[r.response_id], 1e-9), 1 - 1e-9)
        total += -math.log(p) if r.is_correct else -math.log(1.0 - p)
    return total / len(rows)


def _grid(axes):
    if len(axes) == 1:
        return list(axes[0])
    return [(x, y) for x in axes[0] for y in axes[1]]


def choose(method: str, score: Callable) -> tuple[object, dict, list]:
    """The grid setting with the lowest score (ties: first in grid order), then the grid-edge rule.
    Returns (best, {setting: score}, [(dimension, added value), ...])."""
    axes = [list(a) for a in AXES[method]]
    grid = _grid(axes)
    scores = {g: score(g) for g in grid}
    best = min(grid, key=lambda g: (scores[g], grid.index(g)))
    coords = (best,) if len(axes) == 1 else best
    added = []
    for d, (lo, hi) in enumerate(EXTEND[method]):
        if coords[d] == axes[d][0] and lo is not None:
            added.append((d, lo))
        elif coords[d] == axes[d][-1] and hi is not None:
            added.append((d, hi))
    if not added:
        return best, scores, []
    for d, v in added:
        axes[d] = [v] + axes[d] if v < axes[d][0] else axes[d] + [v]
    grid = _grid(axes)
    for g in grid:
        if g not in scores:
            scores[g] = score(g)
    best = min(grid, key=lambda g: (scores[g], grid.index(g)))
    return best, scores, added


def tune(method: str, fit_rows: Sequence[Response], val_rows: Sequence[Response]) -> tuple[object, dict, list]:
    """Choose a tuned method's setting by validation log-loss (fit on fit_rows, predict val_rows forwards)."""
    val_sorted = chronological(val_rows)
    return choose(method, lambda g: log_loss(predict(method, fit_rows, val_sorted, g), val_sorted))
