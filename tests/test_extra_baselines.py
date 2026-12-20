import math
from dataclasses import replace

import pytest

from irt import time_split
from irt import extra_baselines as X
from irt.preprocessing import chronological

from .conftest import make_responses

FAST = ("Elo (uncertainty K)", "Rasch (online ability)", "Rasch + practice", "Best-LR (no student term)")
SETTING = {"Elo (uncertainty K)": (0.4, 0.05), "TrueSkill Through Time": (0.01, 1.0), "Best-LR (no student term)": 1.0}


def _needs(method):
    if method == "TrueSkill Through Time":
        pytest.importorskip("trueskillthroughtime")
    if method == "Best-LR (no student term)":
        pytest.importorskip("sklearn")
    pytest.importorskip("numpy")


@pytest.mark.parametrize("method", X.METHODS)
def test_every_held_out_row_gets_a_probability(method):
    _needs(method)
    rows = make_responses(n_students=40, n_questions=15, per_student=12, seed=3)
    train, test = time_split(rows)
    preds = X.predict(method, train, test, SETTING.get(method))
    assert set(preds) == {r.response_id for r in test}
    assert all(0.0 < p < 1.0 and not math.isnan(p) for p in preds.values())


@pytest.mark.parametrize("method", X.METHODS)
def test_no_prediction_sees_its_own_answer_or_later_ones(method):
    """Flipping the outcome of one held-out answer changes no prediction up to and including that answer."""
    _needs(method)
    rows = make_responses(n_students=40, n_questions=15, per_student=12, seed=5)
    train, test = time_split(rows)
    ordered = chronological(test)
    k = len(ordered) // 2
    flipped = [replace(r, is_correct=not r.is_correct) if i == k else r for i, r in enumerate(ordered)]
    a = X.predict(method, train, ordered, SETTING.get(method))
    b = X.predict(method, train, flipped, SETTING.get(method))
    for r in ordered[:k + 1]:
        assert a[r.response_id] == pytest.approx(b[r.response_id], abs=1e-12)


def test_elo_uncertainty_starts_at_one_half_and_follows_its_k():
    rows = chronological(make_responses(n_students=5, n_questions=5, per_student=3, seed=1))
    out = X.elo_uncertainty([], rows[:2], a=0.8, b=0.1)
    assert out[rows[0].response_id] == pytest.approx(0.5)
    r0, r1 = rows[0], rows[1]
    if r1.student_id == r0.student_id and r1.question_id != r0.question_id:
        step = 0.8 * ((1.0 if r0.is_correct else 0.0) - 0.5)
        assert out[r1.response_id] == pytest.approx(1 / (1 + math.exp(-step)))


def test_rasch_practice_learns_a_positive_practice_effect():
    pytest.importorskip("numpy")
    import random
    from datetime import datetime, timedelta

    from irt import Response
    rng = random.Random(0)
    rows, k = [], 0
    for s in range(150):
        theta = rng.gauss(0, 1)
        for n in range(60):
            q = f"q{rng.randrange(30)}"
            z = theta + 1.5 * n / 100.0 - (int(q[1:]) - 15) / 10
            rows.append(Response(response_id=f"r{k}", student_id=f"s{s}", question_id=q, topic_id="t",
                                 answered_at=datetime(2026, 1, 1) + timedelta(minutes=k), is_correct=rng.random() < 1 / (1 + math.exp(-z))))
            k += 1
    counts, x = {}, {}
    for r in rows:
        x[r.response_id] = counts.get(r.student_id, 0) / 100.0
        counts[r.student_id] = counts.get(r.student_id, 0) + 1
    _, _, delta, converged = X._rasch_mml(rows, x)
    assert converged and delta > 0.5


def test_choose_picks_the_lowest_score_and_extends_an_edge_once():
    best, scores, added = X.choose("Best-LR (no student term)", lambda c: abs(math.log10(c) - 0.4))
    assert best == 1.0 and added == []
    best, scores, added = X.choose("Best-LR (no student term)", lambda c: -c)         # always prefers larger C
    assert added == [(0, 100.0)] and best == 100.0 and set(scores) == {0.1, 1.0, 10.0, 100.0}
    best, _, added = X.choose("TrueSkill Through Time", lambda g: g[0] + abs(g[1] - 1.5))   # gamma 0: natural bound
    assert best == (0.0, 1.5) and added == []


def test_tune_returns_a_grid_setting():
    rows = make_responses(n_students=40, n_questions=15, per_student=12, seed=7)
    train, _ = time_split(rows)
    fit, val = time_split(train)
    best, scores, _ = X.tune("Elo (uncertainty K)", fit, val)
    assert best in scores and scores[best] == min(scores.values())


def test_v3_settings_cover_every_subject_and_tuned_method():
    assert set(X.V3_SETTINGS) == {"english", "general_awareness", "general_intelligence_reasoning",
                                  "quantitative_aptitude"}
    for settings in X.V3_SETTINGS.values():
        assert set(settings) == set(X.TUNED)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        X.predict("PFA", [], [])
