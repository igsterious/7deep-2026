"""
03b_make_folds.py -- build the splits ONCE and write them to a committed file.

WHY THIS STEP EXISTS
--------------------
StratifiedGroupKFold with a fixed seed is reproducible on one machine but not
across scikit-learn versions: the laptop and Colab produced different fold
boundaries from the same data and the same seed (laptop fold 0: 604/140/184,
Colab: 658/91/179). Results from the two machines were therefore not
comparable, and nothing in the code would have said so.

This script is the only place allowed to build a split. It writes
`results/03b_folds.csv`, which is committed to git, and every other script
reads that file. The split becomes an artefact with a commit behind it.

WHAT IS IN THE FILE
-------------------
One row per (split mode, fold, clip):

    split_mode, fold, role, wav_path, uuid, y

role is train, val or test. Long format on purpose: it states in plain text
where every clip sat in every fold, so any number in the report can be
recomputed from it without rerunning anything.

THE TWO SPLIT MODES
-------------------
grouped  no app instance (~ one baby, one phone) appears on two sides. This is
         the split we believe in: 86.8 % of clips come from a contributor who
         uploaded others, so a random split would put the same baby, recorded
         minutes apart, in training and in test.
random   clips shuffled freely, groups ignored. Reported as a control, to
         measure how much a careless split would have inflated the score.

THE VALIDATION PART
-------------------
Within each fold's training data, 15 % of the *app instances* are held out to
decide when to stop training. Grouped, not random: a validation set sharing
babies with training would pick the epoch that overfits those babies best.
Under the random split mode the validation part is drawn by clip, to keep the
control consistently careless.

USAGE
    python -I scripts/03b_make_folds.py results/01_manifest_kept.csv \
        results/03b_folds.csv reason
    python -I scripts/03b_make_folds.py results/02b_manifest_quality.csv \
        results/03b_folds_quality.csv quality
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

FOLD_SEED = 0            # the seed that built this file, recorded in the report
VAL_SEED = 0
VAL_FRACTION = 0.15


def validation_part(frame, train_all, mode, seed):
    """Split a fold's training rows into (train, val).

    grouped: hold out whole app instances. random: hold out clips.
    """
    rng = np.random.default_rng(seed)
    if mode == "grouped":
        groups = frame.loc[train_all, common.GROUP_COLUMN].to_numpy()
        unique = np.unique(groups)
        rng.shuffle(unique)
        n_val = max(1, int(round(VAL_FRACTION * len(unique))))
        chosen = set(unique[:n_val])
        is_val = np.array([g in chosen for g in groups])
        return train_all[~is_val], train_all[is_val]

    shuffled = rng.permutation(train_all)
    cut = max(1, int(round(VAL_FRACTION * len(shuffled))))
    return shuffled[cut:], shuffled[:cut]


def main(manifest_path, out_path, task):
    frame = common.load_task(manifest_path, task)
    rows = []

    print("=" * 72)
    print("BUILDING THE SPLITS -- this is the only script that may do this")
    print("=" * 72)
    print(f"  task {task}   clips {len(frame)}   "
          f"instances {frame[common.GROUP_COLUMN].nunique()}   "
          f"classes {frame['y'].nunique()}")
    print(f"  fold seed {FOLD_SEED}   validation seed {VAL_SEED}   "
          f"validation fraction {VAL_FRACTION}")
    print(f"  scikit-learn {__import__('sklearn').__version__} "
          f"(recorded because it is what made this necessary)")

    for mode in common.SPLIT_MODES:
        folds = common.make_folds(frame, mode, seed=FOLD_SEED)
        if mode == "grouped":
            common.check_no_group_leak(frame, folds)
        print()
        print(f"  {mode}: {common.SPLIT_MODES[mode]}")
        print("      fold   train   val  test")
        for fold, (train_all, test_idx) in enumerate(folds):
            train_idx, val_idx = validation_part(frame, train_all, mode, VAL_SEED)
            print(f"      {fold:>4} {len(train_idx):>7} {len(val_idx):>5} "
                  f"{len(test_idx):>5}")
            for role, idx in (("train", train_idx), ("val", val_idx),
                              ("test", test_idx)):
                part = frame.loc[idx]
                rows.append(pd.DataFrame({
                    "split_mode": mode, "fold": fold, "role": role,
                    "wav_path": part["wav_path"].to_numpy(),
                    "uuid": part[common.GROUP_COLUMN].to_numpy(),
                    "y": part["y"].to_numpy(),
                }))

    table = pd.concat(rows, ignore_index=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    table.to_csv(out_path, index=False)

    print()
    print(f"  written: {out_path}  ({len(table)} rows)")
    print("  COMMIT THIS FILE. Every other script reads it and must never")
    print("  build a split of its own.")
    print()
    print("  Verify it with: python -I scripts/check_splits.py "
          f"{manifest_path} {out_path}")


if __name__ == "__main__":
    # The task is the third argument. Each task gets its OWN fold file: the two
    # tasks do not cover the same clips, so one file could not serve both, and
    # silently reusing the reason folds would mean scoring on clips that were
    # never in them.
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else "reason")
