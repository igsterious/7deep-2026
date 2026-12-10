"""
04_baseline.py -- the required simple baseline, and experiment I's table.

This one script answers two requirements at once, because they are the same
measurement seen from two sides:

requirement 3   a simple baseline, evaluated with the same metrics as the
                neural models: the majority class, plus the standard
                pre-deep-learning audio model (MFCC summary statistics into
                logistic regression).

experiment I    grouped split vs random split, on all three tasks. The gap
                between the two columns is the size of the leakage that a
                random clip-level split would have bought us -- and `gender`,
                which has no acoustic signal to find in infants (D5), is the
                clearest reading of it, because any score above its majority
                baseline under the random split is pure contributor identity.

WHAT MAKES THE COMPARISON FAIR
------------------------------
Same audio, same features, same folds, same metrics, same model class; only
the split rule changes. The folds come from the committed file written by
03b_make_folds.py, so the baselines and the neural models are scored on
byte-identical splits on every machine.

The scaler is fitted INSIDE each fold, on the training part only. Fitting it on
the whole corpus first would leak test statistics into training -- a small leak,
but one an examiner looks for, and it costs nothing to do correctly.

USAGE
    python -I scripts/04_baseline.py results/01_manifest_kept.csv cache/features.npz \
        results/03b_folds.csv results
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402  (same directory, imported after the path fix)

SEED = 0


def load_features(cache_path, frame):
    """The cached MFCC statistics, aligned to this task's manifest rows.

    The cache stores wav_path, so alignment is checked rather than assumed:
    the task frame is a subset of the manifest (reason drops 'dk'), and a
    silent misalignment here would attach the wrong label to every clip.
    """
    cache = np.load(cache_path, allow_pickle=False)
    index = {path: i for i, path in enumerate(cache["wav_path"])}
    rows = [index[p] for p in frame.wav_path]
    return cache["mfcc_stats"][rows]


def run_cell(frame, features, mode, fold_path, seed=SEED):
    """One split mode: fit both baselines over the committed folds.

    The validation part is folded back into training here: logistic regression
    has no epochs, so it needs no held-out set to stop on. It must still see
    exactly the clips the neural model saw, which is why the fold file keeps
    train and val as separate roles rather than merging them.
    """
    folds = common.load_frozen_folds(fold_path, frame, mode)

    labels = sorted(frame["y"].unique())
    y = frame["y"].to_numpy()
    majority_scores, logreg_scores = [], []
    held_out_true, held_out_pred = [], []
    fit_seconds = 0.0

    for train_part, val_part, test_idx in folds:
        train_idx = np.concatenate([train_part, val_part])
        y_train, y_test = y[train_idx], y[test_idx]

        # -- baseline 1: always the most frequent training class -----------
        constant = common.majority_predictor(y_train)
        majority_scores.append(
            common.scores(y_test, np.full(len(y_test), constant), labels))

        # -- baseline 2: MFCC statistics -> logistic regression -------------
        # class_weight="balanced" because the reported metric is macro-F1:
        # an unweighted fit on a corpus that is 80 % "hungry" optimises the
        # wrong thing, and the mismatch would flatter the neural models later.
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced",
                               random_state=seed),
        )
        started = time.perf_counter()
        model.fit(features[train_idx], y_train)
        fit_seconds += time.perf_counter() - started
        predicted = model.predict(features[test_idx])
        logreg_scores.append(common.scores(y_test, predicted, labels))

        held_out_true.append(y_test)
        held_out_pred.append(predicted)

    return {
        "majority": common.summarise(majority_scores),
        "logreg": common.summarise(logreg_scores),
        "fit_seconds": fit_seconds,
        "labels": labels,
        "y_true": np.concatenate(held_out_true),
        "y_pred": np.concatenate(held_out_pred),
    }


def main(manifest_path, cache_path, fold_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    say = common_report = []
    def line(text=""):
        print(text)
        common_report.append(text)

    line("=" * 70)
    line("BASELINES AND EXPERIMENT I (split-rule comparison)")
    line("=" * 70)
    line(f"  folds per cell : {common.N_FOLDS}")
    line(f"  folds read from: {fold_path}  (committed; never rebuilt here)")
    line(f"  group unit     : {common.GROUP_COLUMN}")
    line("  metrics        : macro-F1 and balanced accuracy (D7); plain")
    line("                   accuracy shown only beside the majority class")

    tidy = []
    details = {}

    for task, spec in common.TASKS.items():
        frame = common.load_task(manifest_path, task)
        features = load_features(cache_path, frame)
        line("")
        line("-" * 70)
        line(f"TASK: {task}  ({spec['role']})   n={len(frame)}  "
             f"classes={frame['y'].nunique()}  groups={frame[common.GROUP_COLUMN].nunique()}")
        line("-" * 70)
        line(f"  {'split':<9} {'model':<9} {'macro-F1':>16} {'balanced acc':>16} "
             f"{'accuracy':>16}")

        for mode in common.SPLIT_MODES:
            result = run_cell(frame, features, mode, fold_path)
            details[(task, mode)] = result
            for model_name in ("majority", "logreg"):
                s = result[model_name]
                line(f"  {mode:<9} {model_name:<9} "
                     f"{s['macro_f1_mean']:>9.3f} ±{s['macro_f1_sd']:<5.3f} "
                     f"{s['balanced_acc_mean']:>9.3f} ±{s['balanced_acc_sd']:<5.3f} "
                     f"{s['accuracy_mean']:>9.3f} ±{s['accuracy_sd']:<5.3f}")
                tidy.append({
                    "task": task, "role": spec["role"], "split": mode,
                    "model": model_name, "n": len(frame),
                    "n_classes": frame["y"].nunique(),
                    "n_groups": int(frame[common.GROUP_COLUMN].nunique()),
                    **{k: v for k, v in s.items()},
                })

        grouped = details[(task, "grouped")]["logreg"]
        random = details[(task, "random")]["logreg"]
        delta = random["macro_f1_mean"] - grouped["macro_f1_mean"]
        line("")
        line(f"  EXPERIMENT I READING -- random minus grouped macro-F1: "
             f"{delta:+.3f}")
        line(f"      grouped {grouped['macro_f1_mean']:.3f} -> "
             f"random {random['macro_f1_mean']:.3f}")
        if task == "gender":
            line("      This is the leakage control (D5). Infants have no vocal")
            line("      dimorphism, so the grouped number should sit near chance.")
            line("      Whatever the random split adds here is contributor")
            line("      identity, not gender.")

    # -- per-class detail for the headline task under the split we believe in
    headline = details[("reason", "grouped")]
    line("")
    line("=" * 70)
    line("HEADLINE TASK DETAIL -- reason, grouped split, logistic regression")
    line("=" * 70)
    table = common.per_class_table(headline["y_true"], headline["y_pred"],
                                   headline["labels"])
    line("  per-class F1 with the support it rests on (D13):")
    for _, row in table.sort_values("support").iterrows():
        warn = "   <-- below 30 clips: reported, not claimed" if row.support < 30 else ""
        line(f"      {row['class']:<4} f1={row.f1:.3f}  support={int(row.support):>4}{warn}")
    line("")
    line("  confusion matrix, all folds pooled (rows true, columns predicted):")
    for text_line in common.confusion(headline["y_true"], headline["y_pred"],
                                      headline["labels"]).to_string().splitlines():
        line("      " + text_line)

    # -- cost (requirement 9) ---------------------------------------------
    line("")
    line("=" * 70)
    line("COST")
    line("=" * 70)
    total_fit = sum(d["fit_seconds"] for d in details.values())
    line(f"  logistic regression, all {len(details)} cells x {common.N_FOLDS} folds: "
         f"{total_fit:.1f} s total on CPU")
    line("  Parameters: 80 features x (classes - 1). The neural models are")
    line("  compared against this on quality AND on cost (requirement 9).")

    csv_path = os.path.join(out_dir, "04_baseline.csv")
    txt_path = os.path.join(out_dir, "04_baseline.txt")
    pd.DataFrame(tidy).to_csv(csv_path, index=False)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(common_report) + "\n")
    print(f"\nwritten: {csv_path}")
    print(f"written: {txt_path}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
