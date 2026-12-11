"""
common.py -- the pieces every model script must share.

WHY THIS FILE EXISTS
--------------------
Model A, model B and the baselines have to be compared on *identical* data,
identical folds and identical metrics, or the comparison measures the harness
instead of the models. Defining splits and metrics once, here, is what makes
"same audio, same split, same metric" (D13) a fact rather than an intention.

It also keeps the leakage control in one place. The split unit is the app
instance (D6); if each script built its own folds, one of them would eventually
build them wrong and the control would quietly stop controlling anything.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

N_FOLDS = 5
GROUP_COLUMN = "uuid"          # the app instance -- see D6

# The task: why is the baby crying. 'drop' lists label values that are not
# classes -- 'dk' ("don't know") is the absence of an answer, not a kind of cry,
# and 17 % of uploads carry it.
# Each task carries its own manifest and its own frozen fold file, because the
# two tasks do not cover the same clips: the reason task drops 'dk', the expert
# task drops the three classes KTH abandoned (see 02b_kth_label.py). The paths
# are passed on the command line; these are the defaults every script uses.
TASKS = {
    # The headline task: why is the baby crying, as the uploading parent said.
    # 'dk' ("don't know") is the absence of an answer, not a kind of cry, and
    # 17 % of uploads carry it.
    "reason": {
        "column": "reason", "drop": ["dk"], "role": "headline",
        "manifest": "results/01_manifest_kept.csv",
        "folds": "results/03b_folds.csv",
    },
    # The contrast task: would an expert accept this recording into a cry
    # corpus. Same audio, same split unit, same metric -- a label produced by
    # people who listened, instead of by the parent who uploaded. This is what
    # makes "the ceiling is in the labels" a measurement and not an excuse.
    "quality": {
        "column": "expert_verdict", "drop": [], "role": "contrast",
        "manifest": "results/02b_manifest_quality.csv",
        "folds": "results/03b_folds_quality.csv",
    },
}

SPLIT_MODES = {
    # The split we believe in: no app instance on both sides.
    "grouped": "grouped 5-fold on app instance (D6)",
    # The split we report as a control: clips shuffled freely, so the same baby
    # on the same phone minutes apart lands on both sides. Experiment I is the
    # difference between these two columns.
    "random": "random 5-fold over clips (control, expected to inflate)",
}


def load_task(manifest_path, task):
    """The manifest rows for one task, with the label in column 'y'.

    Returns a fresh DataFrame with a reset index, because every fold index
    produced below indexes into *this* frame's positions.
    """
    spec = TASKS[task]
    frame = pd.read_csv(manifest_path)
    frame = frame[~frame[spec["column"]].astype(str).isin(spec["drop"])]
    frame = frame.reset_index(drop=True)
    frame["y"] = frame[spec["column"]].astype(str)
    return frame


def load_frozen_folds(fold_path, frame, mode):
    """The committed folds, as a list of (train, val, test) position arrays.

    WHY A FILE AND NOT A FUNCTION CALL
    ----------------------------------
    StratifiedGroupKFold with a fixed random_state is reproducible on one
    machine, but not across scikit-learn versions: the laptop and Colab
    produced different fold boundaries from the same data and the same seed.
    Numbers from two machines were therefore not comparable, which is the kind
    of thing you discover at the worst possible moment.

    So the folds are computed ONCE by scripts/03b_make_folds.py, written to a
    CSV, and committed. Every script reads that file. The split is now an
    artefact with a commit hash behind it, not a function of the environment.

    The file is long format -- one row per (split mode, fold, clip) with the
    clip's role -- so it says in plain text where every clip was in every fold,
    and an examiner can recompute any number from it.
    """
    table = pd.read_csv(fold_path)
    table = table[table["split_mode"] == mode]
    if table.empty:
        raise ValueError(f"{fold_path} has no rows for split mode '{mode}'")

    position = {path: i for i, path in enumerate(frame["wav_path"])}
    folds = []
    for fold in sorted(table["fold"].unique()):
        part = table[table["fold"] == fold]
        parts = {}
        for role in ("train", "val", "test"):
            paths = part.loc[part["role"] == role, "wav_path"].tolist()
            unknown = [p for p in paths if p not in position]
            if unknown:
                raise AssertionError(
                    f"{fold_path}: fold {fold} names {len(unknown)} clip(s) "
                    f"that are not in the manifest, e.g. {unknown[0]}")
            parts[role] = np.array([position[p] for p in paths], dtype=int)

        covered = sum(len(v) for v in parts.values())
        if covered != len(frame):
            raise AssertionError(
                f"{fold_path}: fold {fold} covers {covered} clips, "
                f"manifest has {len(frame)}")
        folds.append((parts["train"], parts["val"], parts["test"]))

    if mode == "grouped":
        for i, (train_idx, val_idx, test_idx) in enumerate(folds):
            groups = {name: set(frame.loc[idx, GROUP_COLUMN])
                      for name, idx in (("train", train_idx), ("val", val_idx),
                                        ("test", test_idx))}
            for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
                shared = groups[a] & groups[b]
                if shared:
                    raise AssertionError(
                        f"fold {i}: {len(shared)} app instance(s) in both "
                        f"{a} and {b}")
    return folds


def make_folds(frame, mode, seed=0, n_folds=N_FOLDS):
    """Build folds from scratch. ONLY scripts/03b_make_folds.py should call this.

    Everything else reads the committed file through load_frozen_folds, so that
    no two runs can disagree about the split. See that function's docstring.

    List of (train_positions, test_positions) for one split mode.

    grouped: StratifiedGroupKFold keeps every clip of one app instance inside
             one fold, while keeping the class proportions as even as it can.
             With 12 clips in the smallest class this is best-effort, not a
             guarantee -- which is why per-class support is reported next to
             every per-class score (D13).
    random:  StratifiedKFold over clips, ignoring the group entirely. This is
             the wrong thing to do, on purpose, and reported as such.
    """
    y = frame["y"].to_numpy()
    if mode == "grouped":
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                        random_state=seed)
        groups = frame[GROUP_COLUMN].to_numpy()
        return list(splitter.split(np.zeros(len(y)), y, groups))
    if mode == "random":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True,
                                   random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y))
    raise ValueError(f"unknown split mode: {mode}")


def check_no_group_leak(frame, folds):
    """Assert that no group appears in both sides of any fold.

    Called by every script that trains under the grouped split. A leakage
    control that is never asserted is a comment, not a control.
    """
    for i, (train_idx, test_idx) in enumerate(folds):
        train_groups = set(frame.loc[train_idx, GROUP_COLUMN])
        test_groups = set(frame.loc[test_idx, GROUP_COLUMN])
        overlap = train_groups & test_groups
        if overlap:
            raise AssertionError(
                f"fold {i}: {len(overlap)} app instance(s) on both sides")
    return True


def scores(y_true, y_pred, labels=None):
    """The metrics the project reports, and only those (D7).

    macro-F1 and balanced accuracy weight every class equally, so predicting
    the majority class scores badly. Plain accuracy is kept only to be shown
    next to the majority baseline, as evidence that it is useless here.
    """
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro",
                             labels=labels, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
    }


def majority_predictor(y_train):
    """The simple baseline required by requirement 3: always the top class."""
    values, counts = np.unique(y_train, return_counts=True)
    return values[np.argmax(counts)]


def summarise(fold_scores):
    """mean and sd over folds, as the report prints them (requirement 8)."""
    out = {}
    for key in fold_scores[0]:
        values = np.array([s[key] for s in fold_scores], dtype=float)
        out[f"{key}_mean"] = float(values.mean())
        out[f"{key}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    out["n_folds"] = len(fold_scores)
    return out


def per_class_table(y_true, y_pred, labels):
    """Per-class F1 with its support, as one DataFrame.

    Support is not optional here: an F1 computed on 12 clips spread over 7
    contributors is a number, not a finding (D13).
    """
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=labels,
                            zero_division=0)
    support = [int(np.sum(np.asarray(y_true) == label)) for label in labels]
    return pd.DataFrame({"class": labels, "f1": f1_per_class,
                         "support": support})


def confusion(y_true, y_pred, labels):
    """Confusion matrix as a labelled DataFrame (rows true, columns predicted)."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(matrix, index=[f"true_{l}" for l in labels],
                        columns=[f"pred_{l}" for l in labels])
