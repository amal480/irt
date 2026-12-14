"""V2: presets, the centred M-step, the Bayesian Elo live update, the repeat offset and the saved model format."""

import copy
import json
import math
from datetime import datetime, timedelta

import pytest

from irt import Config, LiveParams, Model, QuestionState, Response, calibrate, evaluate, time_split
from irt.belo import fit_offsets, fit_tau, repeat_offset, replay, sigmoid, start_values, step, to_logit, to_rating
from irt.equations import surprise_weight
from irt.evaluation import brier, log_loss
from irt.mstep import centred_difficulty, rating_cap

from .conftest import make_responses


def resp(**kw) -> Response:
    base = dict(response_id="r", student_id="s", question_id="q", topic_id="t", answered_at=datetime(2026, 1, 1),
                is_correct=True)
    base.update(kw)
    return Response(**base)


# --------------------------------------------------------------------------- presets


def test_presets():
    assert Config() == Config.v2() and Config().version == "v2"
    p = Config.paper()
    assert p.version == "paper" and not p.centred_mstep and p.live_update == "elo" and not p.repeat_offset
    assert Config.v2(repeat_offset=False).version == "custom"
    assert Config.paper(k_student_new=40).k_student_new == 40
    with pytest.raises(ValueError):
        Config.paper(repeat_offset=True)            # the offset needs the Bayesian Elo update
    with pytest.raises(ValueError):
        Config(live_update="glicko")


def test_tau_grid():
    grid = Config().tau_grid()
    assert grid[0] == 0.0 and grid[-1] == pytest.approx(0.60) and len(grid) == 61


def test_scale_conversion():
    cfg = Config()
    assert to_logit(1500, cfg) == 0.0
    assert to_rating(1.0, cfg) == pytest.approx(1500 + 400 / math.log(10))      # about 1673.7
    # Eq. 1 (base 10, scale 400) and the logistic on logits give the same chance
    assert sigmoid(to_logit(1900, cfg) - to_logit(1500, cfg)) == pytest.approx(10 / 11)


# --------------------------------------------------------------------------- centred M-step (fix b)


def test_surprise_weight_centred_on_question():
    q = QuestionState("q", "t", 1700, rc=1700)
    r = resp(is_correct=True, snapshot=1700)
    assert surprise_weight(r, q, Config()) == pytest.approx(0.5)                # equal to the question: 50/50
    assert surprise_weight(r, q, Config.paper()) == pytest.approx(1 - 1 / (1 + 10 ** (-200 / 400)))   # vs R0


def test_centred_difficulty_moves_rc_from_where_it_is():
    cfg = Config().with_components(time_signal=False)
    q = QuestionState("q", "t", 1600, rc=1600)
    d = centred_difficulty(q, 0.5, None, cfg)                   # as hard as Rc says: no move
    assert q.rc == pytest.approx(1600) and d == pytest.approx(1 / (1 + 10 ** (-100 / 400)))
    centred_difficulty(q, 0.76, None, cfg)                      # harder than Rc: up by 400 log10(0.76 / 0.24)
    assert q.rc == pytest.approx(1600 + 400 * math.log10(0.76 / 0.24))
    q2 = QuestionState("q", "t", 2300, rc=2300)
    centred_difficulty(q2, 0.99, None, cfg)
    assert q2.rc == pytest.approx(rating_cap(1e9, cfg))         # capped to Eq. 8's range


def test_centred_time_signal_added_once():
    cfg = Config()
    q = QuestionState("q", "t", 1500, rc=1500)
    d = centred_difficulty(q, 0.5, 2 / 3, cfg)                  # wrong answers take twice as long
    assert q.rc == pytest.approx(1500)                          # Rc holds right/wrong only
    assert d == pytest.approx(1 / (1 + 10 ** (-0.2 * 400 * math.log10(2) / 400)))


# --------------------------------------------------------------------------- Bayesian Elo


def test_belo_step_worked_example():
    # docs: new student m = 0, v = 1, tau = 0.16, average question, answered right
    p, m, v = step(0.0, 1.0, 0.0, 0.0, 1.0, 0.16)
    assert p == pytest.approx(0.5)
    assert v == pytest.approx(1 / (1 / 1.0256 + 0.25))
    assert m == pytest.approx(v * 0.5)
    assert m == pytest.approx(0.408, abs=1e-3)
    p2, m2, v2 = step(m, v, 0.5, 0.0, 0.0, 0.16)               # harder question, wrong
    assert m2 < m and v2 < v + 0.16 ** 2


def test_variance_shrinks_but_tau_keeps_it_above_zero():
    m, v = 0.0, 1.0
    for i in range(500):
        _, m, v = step(m, v, 0.0, 0.0, float(i % 2), 0.2)
    assert 0.04 < v < 0.5


def test_repeat_offset_features():
    cfg, at = Config(), datetime(2026, 1, 10)
    off = (0.8, -0.2, 0.3, 0.9)
    assert repeat_offset(None, at, off, cfg) == 0.0
    assert repeat_offset((True, at - timedelta(days=3)), at, off, cfg) == pytest.approx(0.8)
    assert repeat_offset((True, at - timedelta(hours=2)), at, off, cfg) == pytest.approx(1.1)
    assert repeat_offset((False, at - timedelta(days=3)), at, off, cfg) == pytest.approx(-0.2)
    assert repeat_offset((False, at - timedelta(hours=2)), at, off, cfg) == pytest.approx(0.7)


def test_fit_offsets_finds_the_optimum():
    import random
    rng, true = random.Random(1), (1.0, -0.3, 0.4, 0.8)
    design = []
    for _ in range(4000):
        z = rng.gauss(0, 1)
        right = rng.random() < 0.6
        short = rng.random() < 0.3
        x = (float(right), float(not right), float(right and short), float((not right) and short))
        y = 1.0 if rng.random() < sigmoid(z + sum(a * b for a, b in zip(true, x))) else 0.0
        design.append((z, *x, y))
    w = fit_offsets(design, ridge=1.0)
    assert all(abs(a - b) < 0.25 for a, b in zip(w, true))
    for i in range(4):                                          # zero gradient at the answer
        g = sum((sigmoid(z + sum(a * b for a, b in zip(w, x))) - y) * x[i] for z, *x, y in design) + w[i]
        assert abs(g) < 1e-6
    assert fit_offsets([], 1.0) == (0.0, 0.0, 0.0, 0.0)


def test_fit_tau_prefers_change_when_students_learn():
    cfg = Config()
    t0, rows = datetime(2026, 1, 1), []
    for s in range(60):
        for i in range(60):                                     # chance rises from 20% to 80%
            p = 0.2 + 0.6 * i / 59
            rows.append(resp(response_id=f"{s}-{i}", student_id=f"s{s}", question_id=f"q{i}",
                             answered_at=t0 + timedelta(minutes=i), is_correct=((s * 7 + i * 13) % 100) / 100 < p))
    params = LiveParams(tau=0.0)
    assert fit_tau(rows, {}, params, cfg, use_offsets=False) > 0.0


def test_start_values():
    cfg = Config()
    assert start_values({}, cfg) == (0.0, 1.0)
    mean, var = start_values({("a", "t"): 1500.0, ("b", "t"): 1500 + 400 / math.log(10)}, cfg)
    assert mean == pytest.approx(0.5) and var == pytest.approx(0.25)


# --------------------------------------------------------------------------- the model


def test_v2_calibration_and_live_update(responses):
    train, test = time_split(responses)
    model = calibrate(train)
    assert model.info.converged and model.live is not None and model.student_states
    assert model.live.tau in Config().tau_grid()
    r = sorted(test, key=lambda x: x.sort_key())[0]
    m, v = model.student_state(r.student_id, r.topic_id)
    expected = model.predict(r.student_id, r.question_id, r.topic_id, at=r.answered_at)
    p = model.update(r)
    assert p == pytest.approx(expected)
    m2, v2 = model.student_state(r.student_id, r.topic_id)
    assert (m2 > m) == r.is_correct and v2 < v + model.live.tau ** 2


def test_final_replay_matches_states(responses):
    model = calibrate(copy.deepcopy(responses))
    ordered = sorted(responses, key=lambda r: r.sort_key())
    logits = {q: to_logit(st.rating, model.config) for q, st in model.questions.items()}
    again = replay(ordered, logits, model.live, model.config)
    assert again.states == model.student_states


def test_repeat_offset_applied_live(responses):
    model = calibrate(responses)
    model = Model.from_dict(json.loads(json.dumps(model.to_dict())))
    model.live = LiveParams(tau=model.live.tau, offsets=(1.0, -0.5, 0.5, 0.5), start_mean=model.live.start_mean,
                            start_var=model.live.start_var)
    r = copy.deepcopy(sorted(responses, key=lambda x: x.sort_key())[-1])
    first = resp(response_id="new1", student_id="new", question_id=r.question_id, topic_id=r.topic_id,
                 answered_at=r.answered_at + timedelta(days=5), is_correct=True)
    model.update(first)
    m, _ = model.student_state("new", r.topic_id)
    later = first.answered_at + timedelta(days=3)
    b = to_logit(model.question_rating(r.question_id), model.config)
    assert model.predict("new", r.question_id, r.topic_id, at=later) == pytest.approx(sigmoid(m - b + 1.0))
    soon = first.answered_at + timedelta(hours=1)
    assert model.predict("new", r.question_id, r.topic_id, at=soon) == pytest.approx(sigmoid(m - b + 1.5))


def test_select_question_by_predicted_chance(responses):
    model = calibrate(responses)
    qid = model.select_question("s1", "t", target=0.65)
    best = min(abs(model.predict("s1", q, "t") - 0.65) for q in model.questions)
    assert abs(model.predict("s1", qid, "t") - 0.65) == pytest.approx(best)


def test_paper_preset_live_update_is_eq2(responses):
    train, test = time_split(responses)
    model = calibrate(train, Config.paper())
    assert model.live is None and model.student_ratings
    r = sorted(test, key=lambda x: x.sort_key())[0]
    before = model.student_rating(r.student_id, r.topic_id)
    p = model.update(r)
    assert p == pytest.approx(1 / (1 + 10 ** ((model.question_rating(r.question_id) - before) / 400)))


def test_calibration_question_ratings_do_not_depend_on_live_update(responses):
    a = calibrate(copy.deepcopy(responses), Config.v2())
    b = calibrate(copy.deepcopy(responses), Config.v2(live_update="elo", repeat_offset=False))
    assert {k: q.rating for k, q in a.questions.items()} == {k: q.rating for k, q in b.questions.items()}


def test_centred_mstep_changes_ratings(responses):
    a = calibrate(copy.deepcopy(responses), Config.v2())
    b = calibrate(copy.deepcopy(responses), Config.v2(centred_mstep=False))
    assert {k: q.rating for k, q in a.questions.items()} != {k: q.rating for k, q in b.questions.items()}
    assert all(q.rc is not None for q in a.questions.values() if q.difficulty is not None)


def test_v2_round_trip(tmp_path, responses):
    model = calibrate(responses)
    path = tmp_path / "model.json"
    model.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format_version"] == 2 and data["version"] == "v2"
    loaded = Model.load(path)
    assert loaded.config == model.config and loaded.live == model.live
    assert loaded.student_states == model.student_states and loaded.last_answers == model.last_answers
    at = datetime(2026, 3, 1)
    assert loaded.predict("s1", "q1", "t", at=at) == model.predict("s1", "q1", "t", at=at)


def test_format_1_file_loads_as_paper(tmp_path, responses):
    model = calibrate(responses, Config.paper())
    data = model.to_dict()
    data["format_version"] = 1
    for k in ("version", "live", "student_states", "last_answers"):
        data.pop(k, None)
    for k in ("centred_mstep", "live_update", "repeat_offset", "tau_grid_max", "tau_grid_step", "repeat_short_days",
              "offset_ridge"):
        data["config"].pop(k)
    for q in data["questions"]:
        q.pop("rc")
    loaded = Model.from_dict(data)
    assert loaded.config == Config.paper()
    assert loaded.predict("s1", "q1", "t") == model.predict("s1", "q1", "t")


def test_new_metrics_and_evaluate(responses):
    assert log_loss([0.5, 0.5], [1, 0]) == pytest.approx(math.log(2))
    assert brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    v2 = evaluate(make_responses(seed=5))
    paper = evaluate(make_responses(seed=5), Config.paper())
    for rep in (v2, paper):
        assert 0 < rep.all_responses.log_loss < 1 and 0 < rep.all_responses.brier < 0.25
