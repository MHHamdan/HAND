"""Guard for the one-time final READ 2016 test evaluation (author approval: once per level, after the
configuration is frozen on validation).

Every evaluator that can read a test split calls `require_final_test(split)`. For a non-test split it does nothing.
For a test split it requires the environment variable HAND_FINAL_TEST to name an existing freeze record
(experiments/arxiv_v1_reconstruction/FINAL_SUBMISSION_FREEZE*.json) and refuses to run twice for the same level and
round: a marker file per level and round is created atomically before any test sample is read. Round 2 (author decision
) is a single, disclosed second evaluation of the page levels after the localiser change.
"""
import json
import os

from hand_paper_v1.training.provenance import ROOT

MARKERS = os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "test", "final_opened")


def require_final_test(split, level):
    if "test" not in split:
        return None
    rec = os.environ.get("HAND_FINAL_TEST")
    if not rec or not os.path.exists(rec):
        raise SystemExit(f"refusing to read the {split} split: HAND_FINAL_TEST must name the freeze record")
    freeze = json.load(open(rec))
    if level not in freeze.get("levels", {}):
        raise SystemExit(f"level {level!r} is not in the freeze record {rec}")
    os.makedirs(MARKERS, exist_ok=True)
    rnd = int(freeze.get("round", 1))                  # round 2 = the author-approved, disclosed second evaluation
    if rnd not in (1, 2, 3):                           # round 3: author-approved disclosed rescoring round
        raise SystemExit(f"test round {rnd} is not allowed")
    corpus = freeze.get("corpus")                     # multi-corpus records: one marker per corpus and level
    stem = level if not corpus else f"{corpus}.{level}"
    marker = os.path.join(MARKERS, f"{stem}.opened" if rnd == 1 else f"{stem}.round{rnd}.opened")
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"the final {level} test evaluation has already been run ({marker}); it is run once")
    with os.fdopen(fd, "w") as f:
        json.dump({"level": level, "split": split, "freeze_record": os.path.relpath(rec, ROOT)}, f)
    return freeze
