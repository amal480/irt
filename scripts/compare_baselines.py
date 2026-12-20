"""V2 against the stronger baselines (`irt.extra_baselines`): Elo with uncertainty-based K, TrueSkill Through Time,
Rasch (online ability), Rasch + practice and Best-LR (no student term).

    python scripts/compare_baselines.py                          # held-out split, baselines tuned (the v3 results)
    python scripts/compare_baselines.py --settings v3            # held-out split, the settings chosen on v3
    python scripts/compare_baselines.py --data data/fresh --nights 2026-11-12 2026-12-12      # the fresh-month run
    python scripts/compare_baselines.py --workers 4 --save results.json

Data: data/prepared/<subject>.csv (or --data DIR), loaded with the method's loader (the paper's unanswered rule).

Held-out split (default): for each subject, hold out the latest 10% of responses per topic (as scripts/evaluate.py);
the calibration rows are the rest. Tuned baselines (Elo: a, b; TrueSkill Through Time: gamma, prior SD; Best-LR: C)
are tuned on a validation slice, the latest 10% of the calibration rows per topic, fitted on the rows before it and
scored by log-loss (see irt.extra_baselines.tune), then refitted on all calibration rows. V2 is calibrated on all
calibration rows as in production (tau and repeat offsets fitted there; nothing tuned on the validation slice).
Every method predicts the held-out responses in time order, each before its answer.

Nightly (--nights FROM TO, the fresh-month schedule): for every night d from FROM to TO (00:00 of the data's clock),
every method is refitted on all rows before d and predicts the rows with d <= time < d + 1 day, in time order, each
before its answer. Baseline settings are fixed (--settings v3, the default here: the settings chosen on the
17 Sep - 11 Nov 2026 data); V2 is calibrated every night as in production. Nights with no rows are skipped.

Scores are pooled over subjects (and nights): log-loss, Brier, ECE, RMSE (lower is better) and AUC (higher is
better), on all scored responses and on first attempts. Differences are V2 minus each baseline with 95% bootstrap
intervals, resampling students within each subject (--boot resamples, seed 0). Only aggregates are printed or saved.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-threaded maths: the same numbers on every run

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from functools import lru_cache
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from evaluate import HIGHER_IS_BETTER, METRICS, SUBJECTS  # noqa: E402

from irt import Config, calibrate, read_responses_csv, time_split  # noqa: E402
from irt import extra_baselines as X  # noqa: E402
from irt.preprocessing import chronological  # noqa: E402

V2 = "V2"
METHODS = (V2,) + X.METHODS


@lru_cache(maxsize=None)
def _load(data_dir: str, subject: str):
    return tuple(read_responses_csv(os.path.join(data_dir, f"{subject}.csv")))


def _fresh(data_dir: str, subject: str):
    """A fresh copy of the subject's rows (calibration modifies derived fields in place)."""
    from copy import copy
    return [copy(r) for r in _load(data_dir, subject)]


def predict_all(train, test, settings: dict) -> tuple[dict, list]:
    """Every method's held-out predictions for one fit (V2 last: its live updates mark the repeat attempts)."""
    preds = {m: X.predict(m, train, test, settings.get(m)) for m in X.METHODS}
    model = calibrate(train, Config.v2())
    ordered = chronological(test)
    preds[V2] = {r.response_id: model.update(r) for r in ordered}
    return preds, ordered


def _pack(preds, ordered):
    return {"y": [1.0 if r.is_correct else 0.0 for r in ordered],
            "first": [not r.is_repeat for r in ordered],
            "student": [r.student_id for r in ordered],
            "p": {m: [preds[m][r.response_id] for r in ordered] for m in METHODS}}


def split_job(args):
    data_dir, subject, mode = args
    t = time.time()
    rows = _fresh(data_dir, subject)
    train, test = time_split(rows)
    settings, tuning = {}, {}
    if mode == "tune":
        fit, val = time_split(train)
        for m in X.TUNED:
            best, scores, added = X.tune(m, fit, val)
            settings[m] = best
            tuning[m] = {"chosen": best, "extended": added, "validation_log_loss": {str(k): v for k, v in scores.items()}}
    else:
        settings = dict(X.V3_SETTINGS[subject])
    preds, ordered = predict_all(train, test, settings)
    print(f"{subject}: {len(train):,} calibration rows, {len(test):,} held out; settings "
          + "; ".join(f"{m} {settings[m]}" for m in X.TUNED) + f" ({time.time() - t:.0f}s)", flush=True)
    return subject, None, _pack(preds, ordered), {"settings": settings, "tuning": tuning}


def night_job(args):
    data_dir, subject, night = args
    d0 = datetime.combine(night, datetime.min.time())
    d1 = d0 + timedelta(days=1)
    rows = _fresh(data_dir, subject)
    train = [r for r in rows if r.answered_at < d0]
    test = [r for r in rows if d0 <= r.answered_at < d1]
    if not test or not train:
        return subject, night.isoformat(), None, {}
    preds, ordered = predict_all(train, test, dict(X.V3_SETTINGS[subject]))
    print(f"{subject} {night}: {len(train):,} training rows, {len(test):,} scored", flush=True)
    return subject, night.isoformat(), _pack(preds, ordered), {}


def pool_rows(parts: list[dict], answer_set: str):
    """Concatenate subjects (and nights); bootstrap groups = students within subject."""
    y, p, groups = [], {m: [] for m in METHODS}, []
    by_subject: dict[str, list] = {}
    for subject, d in parts:
        by_subject.setdefault(subject, []).append(d)
    offset = 0
    for subject in SUBJECTS:
        students: dict[str, list[int]] = {}
        for d in by_subject.get(subject, []):
            sel = np.array(d["first"]) if answer_set == "first" else np.ones(len(d["y"]), bool)
            for i, s in enumerate(np.array(d["student"])[sel]):
                students.setdefault(s, []).append(offset + i)
            y.append(np.array(d["y"])[sel])
            for m in METHODS:
                p[m].append(np.array(d["p"][m])[sel])
            offset += int(sel.sum())
        groups.append([np.array(g) for g in students.values()])
    return np.concatenate(y), {m: np.concatenate(v) for m, v in p.items()}, groups


def summarise(parts, answer_set: str, boot: int) -> dict:
    y, p, groups = pool_rows(parts, answer_set)
    rng = np.random.default_rng(0)
    samples = [np.concatenate([g[j] for g in groups for j in rng.integers(0, len(g), len(g))]) for _ in range(boot)]
    out = {"responses": int(len(y)), "values": {}, "v2_minus": {}}
    for m in METHODS:
        out["values"][m] = {name: fn(p[m], y) for name, fn in METRICS.items()}
    for m in X.METHODS:
        out["v2_minus"][m] = {}
        for name, fn in METRICS.items():
            d = fn(p[V2], y) - fn(p[m], y)
            cell = {"d": d}
            if boot:
                diffs = np.array([fn(p[V2][ix], y[ix]) - fn(p[m][ix], y[ix]) for ix in samples])
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                better = (lo > 0) if name in HIGHER_IS_BETTER else (hi < 0)
                worse = (hi < 0) if name in HIGHER_IS_BETTER else (lo > 0)
                cell.update(lo=float(lo), hi=float(hi), reading="V2 better" if better else "V2 worse" if worse else "level")
            out["v2_minus"][m][name] = cell
    return out


def print_summary(title: str, s: dict) -> None:
    names = list(METRICS)
    print(f"\n### {title} ({s['responses']:,} responses)\n")
    print("| method | " + " | ".join(f"{n} ({'higher' if n in HIGHER_IS_BETTER else 'lower'} better)" for n in names)
          + " |\n|---|" + "---|" * len(names))
    for m in METHODS:
        print(f"| {m} | " + " | ".join(f"{s['values'][m][n]:.4f}" for n in names) + " |")
    print("\n| V2 minus | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for m in X.METHODS:
        cells = []
        for n in names:
            c = s["v2_minus"][m][n]
            cells.append(f"{c['d']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] {c['reading']}" if "lo" in c
                         else f"{c['d']:+.4f}")
        print(f"| {m} | " + " | ".join(cells) + " |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "prepared"), help="folder with <subject>.csv")
    ap.add_argument("--nights", nargs=2, metavar=("FROM", "TO"), type=date.fromisoformat,
                    help="nightly schedule: refit every night from FROM to TO (dates, inclusive)")
    ap.add_argument("--settings", choices=("tune", "v3"), default=None,
                    help="baseline settings: tune on a validation slice (default for the split) or the v3 choices "
                         "(the only option, and the default, with --nights)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (0 = no intervals)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes")
    ap.add_argument("--save", help="write the aggregates and chosen settings to this JSON file")
    a = ap.parse_args()
    if a.nights and a.settings == "tune":
        ap.error("--nights uses fixed settings (--settings v3)")
    mode = a.settings or ("v3" if a.nights else "tune")
    data_dir = os.path.abspath(a.data)

    if a.nights:
        first, last = a.nights
        nights = [first + timedelta(days=i) for i in range((last - first).days + 1)]
        jobs, fn = [(data_dir, s, n) for s in SUBJECTS for n in nights], night_job
    else:
        jobs, fn = [(data_dir, s, mode) for s in SUBJECTS], split_job
    t = time.time()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            results = pool.map(fn, jobs, chunksize=1)
    else:
        results = [fn(j) for j in jobs]
    parts = [(subject, d) for subject, _, d, _ in results if d is not None]
    info = {subject: extra for subject, _, d, extra in results if extra}

    what = (f"nightly, {a.nights[0]} to {a.nights[1]}, {len({n for _, n, d, _ in results if d is not None})} nights"
            if a.nights else "held-out split (latest 10% per topic)")
    print(f"\nV2 against the extra baselines: {what}; baseline settings: {mode}; four subjects pooled "
          f"({time.time() - t:.0f}s)")
    summary = {k: summarise(parts, k, a.boot) for k in ("all", "first")}
    print_summary("All scored responses", summary["all"])
    print_summary("First attempts", summary["first"])
    used = {s: (info[s]["settings"] if s in info else X.V3_SETTINGS[s]) for s in SUBJECTS}
    print("\nBaseline settings per subject (Elo (a, b); TrueSkill Through Time (gamma, prior SD); Best-LR C):")
    for s in SUBJECTS:
        print(f"  {s}: " + "; ".join(f"{m} {used[s][m]}" for m in X.TUNED))
    if a.save:
        with open(a.save, "w", encoding="utf-8") as fh:
            json.dump({"mode": what, "settings_rule": mode, "settings": used, "summary": summary,
                       "tuning": {s: v.get("tuning") for s, v in info.items()}}, fh, indent=1, default=str)
        print(f"\nSaved {a.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
