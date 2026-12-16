"""The calibrated model: question ratings from the last calibration plus live student ratings.

Between calibrations question ratings stay fixed; after each new answer only the student's rating moves (Algorithm 1,
line 7). The model also keeps what live answers need from the calibration: time caps, guess thresholds, each
student's qualified-attempt count, and the last attempt per (student, question) to detect repeats.

Two live updates (``Config.live_update``):

* V2, "belo" (the default): each (student, topic) has a mean ``m`` and variance ``v`` on the logit scale; the
  prediction is sigmoid(m - b + repeat offset) and the update is Bayesian Elo (see ``belo.py``). No components.
* paper, "elo": one rating per (student, topic), Eq. 1 prediction and Eq. 2 update with K 80/40 and the components.

A student's displayed rating is on the paper's scale in both: R0 + m S / ln 10 for V2.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .belo import LastAnswer, LiveParams, repeat_offset, sigmoid, step, to_logit, to_rating
from .config import Config
from .equations import expected_outcome, fatigue_adjusted, is_qualified, k_student, observed_outcome
from .preprocessing import TimeStats
from .records import QuestionState, Response

FORMAT_VERSION = 2              # 1: the paper's model (before V2); still readable
StudentKey = tuple[str, str]   # (student_id, topic_id)


@dataclass
class CalibrationInfo:
    iterations: int = 0
    converged: bool = False
    max_rating_changes: list = field(default_factory=list)
    responses: int = 0
    calibrated_at: str | None = None


@dataclass
class Model:
    config: Config
    questions: dict[str, QuestionState]
    student_ratings: dict[StudentKey, float]          # paper live update only
    student_attempts: dict[StudentKey, int]
    time_stats: TimeStats
    last_attempt: dict[tuple[str, str], datetime]
    info: CalibrationInfo = field(default_factory=CalibrationInfo)
    student_states: dict[StudentKey, tuple[float, float]] = field(default_factory=dict)   # V2: (m, v)
    live: LiveParams | None = None                                                        # V2: tau, offsets, start
    last_answers: dict[tuple[str, str], LastAnswer] = field(default_factory=dict)          # V2: (right, when)

    def __post_init__(self) -> None:
        if self.config.uses_belo and self.live is None:
            raise ValueError("a Bayesian Elo model needs its live parameters (calibrate with this config)")

    # ------------------------------------------------------------------ queries

    def student_state(self, student_id: str, topic_id: str) -> tuple[float, float]:
        """V2: the student's (m, v) in logits; a new student gets the calibration's start values."""
        if self.live is None:
            raise ValueError("student_state is for the V2 (Bayesian Elo) live update")
        return self.student_states.get((student_id, topic_id), (self.live.start_mean, self.live.start_var))

    def student_rating(self, student_id: str, topic_id: str) -> float:
        """The student's rating on the paper's scale (1500 = average)."""
        if self.config.uses_belo:
            return to_rating(self.student_state(student_id, topic_id)[0], self.config)
        return self.student_ratings.get((student_id, topic_id), self.config.initial_rating)

    def question_rating(self, question_id: str) -> float:
        q = self.questions.get(question_id)
        return self.config.initial_rating if q is None else q.rating

    def predict(self, student_id: str, question_id: str, topic_id: str, at: datetime | None = None) -> float:
        """P(correct) for the student's next answer to this question. Paper: Eq. 1. V2: sigmoid(m - b + offset), the
        offset depending on the student's last answer to this question and how long before ``at`` it was (``at``
        defaults to now)."""
        if not self.config.uses_belo:
            return expected_outcome(self.student_rating(student_id, topic_id), self.question_rating(question_id),
                                    self.config)
        m, _ = self.student_state(student_id, topic_id)
        return sigmoid(m - self._b(question_id) + self._offset(student_id, question_id, at))

    def select_question(self, student_id: str, topic_id: str, target: float,
                        candidates: Iterable[str] | None = None, at: datetime | None = None) -> str | None:
        """The candidate whose predicted chance of a correct answer is closest to ``target``. Paper: Section 4.9,
        Eq. 12, the rating closest to R_s + S log10((1 - target) / target) (nearly always the same pick when
        no offset applies).
        Candidates default to every known question of the topic."""
        if not 0.0 < target < 1.0:
            raise ValueError("target must be in (0, 1)")
        pool = (list(candidates) if candidates is not None
                else [qid for qid, q in self.questions.items() if q.topic_id == topic_id])
        if not pool:
            return None
        if self.config.uses_belo:
            return min(pool, key=lambda qid: abs(self.predict(student_id, qid, topic_id, at) - target))
        ideal = self.student_rating(student_id, topic_id) + self.config.scale * math.log10((1.0 - target) / target)
        return min(pool, key=lambda qid: abs(self.question_rating(qid) - ideal))

    # ------------------------------------------------------------------ live updates

    def update(self, r: Response) -> float:
        """Record a new answer: derive repeat, time and guess fields, update the student's rating and return the
        prediction made just before the answer. A question the student opened and skipped is a wrong answer
        (``is_correct=False``); one still open when the session ends should not be sent."""
        cfg = self.config
        key = (r.student_id, r.topic_id)
        prev = self.last_attempt.get((r.student_id, r.question_id))
        r.is_repeat = prev is not None
        r.days_since_last_attempt = (r.answered_at - prev).total_seconds() / 86400.0 if prev is not None else None
        self.last_attempt[(r.student_id, r.question_id)] = r.answered_at
        self.time_stats.apply(r, cfg)
        if cfg.uses_belo:
            return self._update_belo(r, key)

        q = self.questions.get(r.question_id)
        rs = self.student_rating(r.student_id, r.topic_id)
        r.snapshot = rs
        prediction = expected_outcome(rs, self.question_rating(r.question_id), cfg)
        e = fatigue_adjusted(prediction, r, cfg)
        attempts = self.student_attempts.get(key, 0)
        self.student_ratings[key] = rs + k_student(r, q, attempts, cfg) * (observed_outcome(r, q, cfg) - e)
        if is_qualified(r, cfg):
            self.student_attempts[key] = attempts + 1
        return prediction

    def _update_belo(self, r: Response, key: StudentKey) -> float:
        m, v = self.student_state(*key)
        r.snapshot = to_rating(m, self.config)
        off = self._offset(r.student_id, r.question_id, r.answered_at)
        p, m, v = step(m, v, self._b(r.question_id), off, 1.0 if r.is_correct else 0.0, self.live.tau)
        self.student_states[key] = (m, v)
        self.last_answers[(r.student_id, r.question_id)] = (bool(r.is_correct), r.answered_at)
        return p

    def _b(self, question_id: str) -> float:
        return to_logit(self.question_rating(question_id), self.config)

    def _offset(self, student_id: str, question_id: str, at: datetime | None) -> float:
        if not self.config.repeat_offset:
            return 0.0
        prev = self.last_answers.get((student_id, question_id))
        if prev is None:
            return 0.0
        when = at if at is not None else datetime.now(prev[1].tzinfo)
        return repeat_offset(prev, when, self.live.offsets, self.config)

    # ------------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        out = {
            "format_version": FORMAT_VERSION,
            "version": self.config.version,
            "config": asdict(self.config),
            "info": asdict(self.info),
            "questions": [asdict(q) for q in self.questions.values()],
            "students": [{"student_id": s, "topic_id": t, "rating": v,
                          "qualified_attempts": self.student_attempts.get((s, t), 0)}
                         for (s, t), v in self.student_ratings.items()],
            "time_caps": [{"student_id": s, "topic_id": t, "cap": v} for (s, t), v in self.time_stats.caps.items()],
            "guess_thresholds": self.time_stats.thresholds,
            "last_attempt": [{"student_id": s, "question_id": q, "at": ts.isoformat()}
                             for (s, q), ts in self.last_attempt.items()],
        }
        if self.live is not None:
            out["live"] = {"tau": self.live.tau, "offsets": list(self.live.offsets),
                           "start_mean": self.live.start_mean, "start_var": self.live.start_var}
            out["student_states"] = [{"student_id": s, "topic_id": t, "m": m, "v": v,
                                      "qualified_attempts": self.student_attempts.get((s, t), 0)}
                                     for (s, t), (m, v) in self.student_states.items()]
            out["last_answers"] = [{"student_id": s, "question_id": q, "correct": c, "at": ts.isoformat()}
                                   for (s, q), (c, ts) in self.last_answers.items()]
        return out

    @classmethod
    def from_dict(cls, data: dict) -> Model:
        fmt = data.get("format_version")
        if fmt not in (1, FORMAT_VERSION):
            raise ValueError(f"unsupported model format {fmt!r}")
        cfg = Config.from_dict(data["config"], missing_as="paper" if fmt == 1 else "v2")
        questions = {}
        for q in data["questions"]:
            q = dict(q)
            q["hint_credit"] = {int(k): v for k, v in q["hint_credit"].items()}
            q["hint_penalty"] = {int(k): v for k, v in q["hint_penalty"].items()}
            questions[q["question_id"]] = QuestionState(**q)
        students = {(s["student_id"], s["topic_id"]): s["rating"] for s in data["students"]}
        attempts = {(s["student_id"], s["topic_id"]): s["qualified_attempts"] for s in data["students"]}
        stats = TimeStats(caps={(c["student_id"], c["topic_id"]): c["cap"] for c in data["time_caps"]},
                          thresholds=dict(data["guess_thresholds"]))
        last = {(a["student_id"], a["question_id"]): datetime.fromisoformat(a["at"]) for a in data["last_attempt"]}
        live, states, answers = None, {}, {}
        if "live" in data:
            lv = data["live"]
            live = LiveParams(tau=lv["tau"], offsets=tuple(lv["offsets"]), start_mean=lv["start_mean"],
                              start_var=lv["start_var"])
            for s in data["student_states"]:
                states[(s["student_id"], s["topic_id"])] = (s["m"], s["v"])
                attempts[(s["student_id"], s["topic_id"])] = s["qualified_attempts"]
            answers = {(a["student_id"], a["question_id"]): (a["correct"], datetime.fromisoformat(a["at"]))
                       for a in data["last_answers"]}
        return cls(config=cfg, questions=questions, student_ratings=students, student_attempts=attempts,
                   time_stats=stats, last_attempt=last, info=CalibrationInfo(**data["info"]),
                   student_states=states, live=live, last_answers=answers)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Model:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
