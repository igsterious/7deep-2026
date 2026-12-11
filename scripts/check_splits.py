"""
check_splits.py -- prove the committed splits do what we say they do.

Run this before the defence, and after any change to the manifest or the fold
file. It answers, with numbers rather than prose:

  1. Does the fold file match the manifest exactly -- same clips, no extras,
     none missing?
  2. Does any app instance (~ one baby, one phone) appear on two sides of any
     boundary, under the grouped split?
  3. Is every clip used as test data exactly once per split mode?
  4. Does every fold's test set actually contain the classes it is scored on?

A leakage control that is never checked is a comment, not a control. This is
the check, and it reads the committed file rather than rebuilding the split --
so it verifies what the models actually trained on.

USAGE
    python -I scripts/check_splits.py results/01_manifest_kept.csv results/03b_folds.csv
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

GROUP = common.GROUP_COLUMN


def main(manifest_path, fold_path, task):
    frame = common.load_task(manifest_path, task)
    table = pd.read_csv(fold_path)
    problems = []

    print("=" * 74)
    print(f"SPLIT CHECK -- {fold_path}  (task: {task})")
    print("=" * 74)
    print(f"  manifest : {len(frame)} clips, {frame[GROUP].nunique()} instances, "
          f"{frame['y'].nunique()} classes")
    print(f"  fold file: {len(table)} rows, modes "
          f"{sorted(table['split_mode'].unique())}")

    # 1 -- the fold file and the manifest describe the same corpus
    in_manifest = set(frame["wav_path"])
    in_folds = set(table["wav_path"])
    if in_folds - in_manifest:
        problems.append(f"{len(in_folds - in_manifest)} clips in the fold file "
                        f"are not in the manifest")
    if in_manifest - in_folds:
        problems.append(f"{len(in_manifest - in_folds)} manifest clips are "
                        f"missing from the fold file")
    print(f"  same clips in both                   : "
          f"{'YES' if in_folds == in_manifest else 'NO'}")

    group_of = dict(zip(frame["wav_path"], frame[GROUP]))

    for mode in sorted(table["split_mode"].unique()):
        part = table[table["split_mode"] == mode]
        print()
        print(f"  {mode}")
        print("      fold   train   val  test |  instances tr/val/te |"
              " overlaps tr-te tr-val val-te | classes in test")

        test_counts = {}
        for fold in sorted(part["fold"].unique()):
            f = part[part["fold"] == fold]
            sets = {role: f.loc[f["role"] == role, "wav_path"].tolist()
                    for role in ("train", "val", "test")}
            groups = {role: {group_of[p] for p in paths}
                      for role, paths in sets.items()}

            overlaps = (len(groups["train"] & groups["test"]),
                        len(groups["train"] & groups["val"]),
                        len(groups["val"] & groups["test"]))
            n_classes = f.loc[f["role"] == "test", "y"].nunique()

            covered = sum(len(v) for v in sets.values())
            if covered != len(frame):
                problems.append(f"{mode} fold {fold} covers {covered} clips, "
                                f"manifest has {len(frame)}")
            if mode == "grouped" and sum(overlaps):
                problems.append(f"{mode} fold {fold} has instance overlap "
                                f"{overlaps}")
            for p in sets["test"]:
                test_counts[p] = test_counts.get(p, 0) + 1

            print(f"      {fold:>4} {len(sets['train']):>7} {len(sets['val']):>5} "
                  f"{len(sets['test']):>5} | {len(groups['train']):>5}/"
                  f"{len(groups['val']):<3}/{len(groups['test']):<4} |"
                  f" {overlaps[0]:>11} {overlaps[1]:>6} {overlaps[2]:>6} |"
                  f" {n_classes:>7} of {frame['y'].nunique()}")

        counts = np.array(list(test_counts.values()))
        once = len(test_counts) == len(frame) and set(np.unique(counts)) == {1}
        print(f"      every clip is test exactly once  : "
              f"{'YES' if once else 'NO'}")
        if not once:
            problems.append(f"{mode}: clips are not tested exactly once")

    print()
    if problems:
        print("  FAIL")
        for p in problems:
            print(f"      - {p}")
        return 1
    print("  PASS -- the committed splits are complete, disjoint by app")
    print("  instance under the grouped mode, and test every clip once.")
    return 0


if __name__ == "__main__":
    # manifest folds [task]. The task decides which column is the label, so a
    # wrong default would check the wrong thing while still printing PASS.
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        sys.exit(1)
    raise SystemExit(main(sys.argv[1], sys.argv[2],
                          sys.argv[3] if len(sys.argv) == 4 else "reason"))
