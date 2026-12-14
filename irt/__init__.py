"""irt: question difficulty calibration with dynamic ability snapshots.

Typical use (V2, the production version, is the default; ``Config.paper()`` gives the paper's method)::

    from irt import Config, calibrate, read_responses_csv

    model = calibrate(read_responses_csv("data/prepared/english.csv"))   # a calibration run (schedule: your choice)
    next_q = model.select_question(student_id, topic_id, target=0.65)  # practice question near a 65% chance
    p = model.predict(student_id, question_id, topic_id)               # chance of a correct answer
    model.update(response)                                             # after each answer (a skip is wrong)
    model.save("model.json")
"""

from .belo import LiveParams
from .calibration import calibrate
from .config import Components, Config
from .evaluation import EvaluationReport, evaluate, time_split
from .loader import read_responses_csv
from .model import Model
from .records import QuestionState, Response

__all__ = ["Components", "Config", "EvaluationReport", "LiveParams", "Model", "QuestionState", "Response",
           "calibrate", "evaluate", "read_responses_csv", "time_split"]
__version__ = "2.0.0"
