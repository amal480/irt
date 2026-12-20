# Dynamic ability snapshot calibration: implementation

This folder shows how the approach in the paper (`paper/item_response_theory_updated.pdf`) is implemented, with the
data it was evaluated on, so the implementation and the results can be checked.

**The approach in one paragraph.** Classic calibration (IRT) treats each student's ability as fixed, so on a learning
platform questions met early in students' histories look harder than they are (the *static ability bias*). Here each
answer is rated against the student's ability **at the moment of that answer**. An EM loop alternates:

- **E-step:** replay every answer in time order with Elo updates and store each student's rating just before each
  answer (the snapshot `R_s,i`);
- **M-step:** recompute each question's difficulty from its answers, weighting each answer by how surprising it was
  given that snapshot.

Between calibrations, question ratings stay fixed and only student ratings move after each new answer.

## Two versions: V2 (production) and the paper

Both are in the code, each a preset in `irt/config.py`:

```python
cfg = Config.v2()      # the default (Config() is the same): use this in production
cfg = Config.paper()   # exactly the paper's method: reproduces the paper's Table 2
```

V2 keeps the paper's calibration and changes three things. Each is its own setting in `Config`:

| setting | V2 | paper | what it does |
|---|---|---|---|
| `centred_mstep` | on | off | **Fix (b) of the M-step.** Each answer's surprise is measured against the question's own current rating instead of the average question, and the rating moves from where it is, so the EM loop settles at the most likely difficulty given the snapshots (a true M-step; the paper takes only the first step, from 1500). Question ratings are more consistent between student groups; no clear change in prediction |
| `live_update` | `"belo"` | `"elo"` | **Bayesian Elo for students.** Each student has a mean `m` (best guess) and a variance `v` (how unsure we are). New students move fast and settled ones slowly, worked out from `v`; a small `tau` per answer lets students keep changing. No components in live updates |
| `repeat_offset` | on | off | **Repeated questions.** The prediction gets an offset from the student's last answer to the same question (right or wrong, within a day or not) |

`tau` and the four offsets are fitted from the data at every calibration run, so nothing has to be tuned by hand. The
full explanation, with the equations and worked numbers, is in [V2.md](V2.md).

**Results on v3** (latest 10% held out; log-loss, lower is better): paper 0.5134, V2 0.4932 (best of all methods
tried, including Elo with uncertainty-based K and TrueSkill Through Time). V2 was also confirmed on a fresh month
of data (12 Nov to 12 Dec 2026, recalibrated nightly): paper 0.5260, V2 0.5046.

## For developers: running V2

```python
from irt import calibrate, read_responses_csv, Model, Response

# 1. Calibration run: all answers so far (scheduled job; see "how often" below)
model = calibrate(read_responses_csv("data/prepared/english.csv"))
model.save("english_model.json")

# 2. Live service: load the latest model
model = Model.load("english_model.json")
qid = model.select_question(student_id, "English", target=0.65, candidates=allowed_ids)   # practice
p = model.predict(student_id, qid, "English")              # chance of a correct answer (optional)
model.update(Response(response_id=..., student_id=student_id, question_id=qid, topic_id="English",
                      answered_at=now, is_correct=answer_was_right))   # after every answer
rating = model.student_rating(student_id, "English")         # for display, 1500 = average
```

- **One rating per student per subject.** Use the subject as `topic_id` (as in the data).
- **Skips.** A question the student opened and skipped (moved on without answering) is sent as a wrong answer
  (`is_correct=False`). A question still open when the session ends is not sent. This is the paper's rule, and the one
  every result above was measured with.
- **Practice.** One question at a time, chosen with `select_question` at a 65% target from the latest rating, works
  best. If questions are fetched in batches, every question in a batch is chosen from the rating at the start of the
  batch: keep batches small (5-10), and smaller for new students, whose rating moves most at first. Calling
  `update` for each answer in order gives the same ratings whether answers arrive one by one or with the batch.
- **Mocks.** Fixed papers: no selection needed; call `update` for each answer in order when the paper is submitted.
- **Log what the calibration needs.** Every answer, including skips, with its time, position in the session and
  time spent: the calibration uses them (fatigue, guess detection, time signal), the live update does not.
- **How often to calibrate.** `calibrate` is one full run (questions, then `tau` and offsets, then every student's
  `m, v`); the schedule is your choice. Only nightly runs have been tested with V2 (31 nights: `tau` barely moved).
  With the paper's live update, nightly, 3-day and weekly runs were almost identical.
- **Saved model.** `format_version` 2 holds the question ratings, every student's `m, v`, each student's last answer
  per question, `tau`, the offsets and the version. Format 1 files (paper models) still load.
- **Known limit.** V2's predicted chances are slightly over-confident in places (calibration error ECE 0.014 on v3,
  versus 0.007 for the best baseline). Ranking and log-loss are the best of all methods tried.

## Folder layout

```
V2.md                                    how V2 (the production version) works
paper/item_response_theory_updated.pdf   the paper (Sections 4-5: method, 6-7: experiments and results)
data/raw/          raw platform exports, one per subject (v3 snapshot, 17 Sep - 11 Nov 2026)
data/prepared/     the same data after stage 1 (below); the input the method reads
irt/               the implementation
scripts/           prepare the data, reproduce the paper's results
tests/             unit tests of the equations and the calibration
```

## Data handling

**Stage 1: raw export -> prepared file** (`irt/prepare_export.py`, run by `scripts/prepare_data.py`). Exactly the code
that produced `data/prepared/`:

1. registered users only;
2. a row is **answered** when an option was selected and scored; **unanswered** when the question was opened but has
   no scored answer; never-opened rows are dropped;
3. unanswered rows are timed by when the question was first opened; the **last question opened** in each session is
   marked;
4. a hint recorded on a question that offered none is reset to 0 (export bug);
5. position in session and session length come from the event-time order (the export has no position column);
6. mock vs practice test is kept as `context_type`.

**Stage 2: prepared file -> method input** (`irt/loader.py`, `irt/preprocessing.py`), as in the paper's Section 4.3:

1. unanswered rule: an unanswered question that was the **last one opened** in its session is dropped; every other
   unanswered question is kept as a **wrong** answer;
2. answers are put in time order (ties: position in session, then id) and **repeat attempts** are marked, with the
   days since the previous attempt;
3. response times are **winsorized** per student and topic (own 90th percentile, at most 300 s, if the student has
   more than 10 responses there);
4. each question gets a **guess threshold** `min(10th percentile of its times, 3 s)`; a faster MCQ answer is a
   probable guess.

Steps 3-4 are fitted on the calibration responses only and then applied to later (held-out or live) answers.

## Where each part of the paper is

| paper | code |
|---|---|
| Notation, qualified responses, stable questions (4.1) | `irt/equations.py` `is_qualified`, `irt/mstep.py` `run_mstep` |
| Algorithm 1, EM loop (4.2) | `irt/calibration.py` `calibrate` |
| Preprocessing (4.3) | `irt/loader.py`, `irt/preprocessing.py` |
| E-step, Eqs. 1-2 (4.4) | `irt/estep.py` `run_estep`, `irt/equations.py` `expected_outcome` |
| M-step, Eqs. 3-8 (4.5) | `irt/mstep.py` `correctness_difficulty`, `time_difficulty`, `composite_difficulty`, `difficulty_to_rating`; Eq. 4 in `irt/equations.py` `surprise_weight` |
| Bootstrap, Eqs. 9-10 (4.8) | `irt/estep.py` `run_bootstrap` |
| Question selection, Eq. 12 (4.9) | `irt/model.py` `Model.select_question` |
| Fatigue, Eq. 13 (5.1) | `irt/equations.py` `fatigue_adjusted` |
| Hints, Eqs. 14-18 (5.2-5.3) | `irt/equations.py` `observed_outcome`, `irt/mstep.py` `assign_hint_effectiveness` |
| Effective K, guess damping, repeats, discrimination, context, Eqs. 19-22 (5.4) | `irt/equations.py` `k_student`, `k_multipliers`, `repeat_multiplier`; `irt/mstep.py` `point_biserial`, `discrimination_multiplier` |
| Time winsorizing, Eq. 23 (5.5) | `irt/preprocessing.py` `fit_time_stats` |
| Live updates between calibrations (Algorithm 1, line 7) | `irt/model.py` `Model.update`, `Model.predict` |
| Baselines: naive p-correct, standard Elo, Rasch by marginal maximum likelihood (6.2) | `irt/baselines.py` |
| Split and metrics ECE / RMSE / AUC, Eqs. 24-26 (6); log-loss and Brier | `irt/evaluation.py`, `scripts/evaluate.py` |
| Stronger baselines (not in the paper): Elo with uncertainty-based K, TrueSkill Through Time, Rasch (online ability), Rasch + practice, Best-LR; tuning rule | `irt/extra_baselines.py`, `scripts/compare_baselines.py` |
| **V2:** centred M-step (fix b) | `irt/equations.py` `surprise_theta`, `irt/mstep.py` `centred_difficulty` |
| **V2:** Bayesian Elo live update, repeat offset, fitting tau and the offsets | `irt/belo.py`; `irt/model.py` `Model.update`, `Model.predict`, `Model.select_question` |
| **V2:** a calibration run (questions, then tau, offsets and every student's m, v) | `irt/calibration.py` `calibrate` |

All hyperparameters are in `irt/config.py`. The calibration defaults are the configuration behind the paper's results: a question is
stable after 10 qualified responses (first attempts that are not probable guesses); the M-step uses the qualified
responses of every student, weighted by each student's rating at that moment; student K is 80 until 10 qualified
attempts, then 40 (the paper's printed default is 40/20); question K 32/16 in the bootstrap; EM stops when no
question rating moves by more than 1 point (at most 50 iterations).

Each auxiliary component is a switch in `Components` (`irt/config.py`): `fatigue`, `guess_detection`,
`repeat_damping`, `discrimination`, `time_signal`, `hint_adjustment`, `context_weight`. All are on, as in the paper.

## Running it

Python 3.10+. The method uses the standard library only; stage 1, the Rasch baseline and the evaluation script
need pandas and numpy; the stronger baselines also need scipy, scikit-learn and trueskillthroughtime.

```bash
pip install -r requirements.txt

python scripts/prepare_data.py --check     # stage 1: re-prepare data/raw/ and check it equals data/prepared/
python scripts/evaluate.py                 # V2 vs Elo, Rasch, p-correct
python scripts/evaluate.py --version paper # the paper's Table 2
python scripts/evaluate.py --boot 0        # the same without the significance marks
python scripts/evaluate.py --disable time_signal discrimination   # our method with components switched off
python scripts/compare_baselines.py --workers 4                   # V2 vs the stronger baselines (tuned as reported)
python scripts/compare_baselines.py --data DIR --nights 2026-11-12 2026-12-12 --workers 4
                                           # the fresh-month run: everything refitted every night, v3 settings
                                           # (about 1.5 hours for the split with 4 workers; the nightly run is much
                                           # longer: 31 nights x 4 subjects of fits. Tuned settings and log-loss match
                                           # the reported v3 results exactly)
python -m pytest                           # unit tests
```

Using it from code:

```python
from irt import Config, calibrate, read_responses_csv

model = calibrate(read_responses_csv("data/prepared/english.csv"))               # V2
paper = calibrate(read_responses_csv("data/prepared/english.csv"), Config.paper())  # the paper's method
p = model.predict(student_id, question_id, "English")            # chance of a correct answer
q = model.select_question(student_id, "English", target=0.65)    # question nearest a 65% chance
p_before = model.update(response)                                 # after each new answer
model.save("model.json")
```