"""
07_search.py -- the hyperparameter search (requirement 6).

WHAT IT DOES
------------
Runs a grid over model A and over model B's head, on BOTH labels, and logs every
cell to CSV. For each configuration it records two numbers per fold: the score
on the validation part and the score on the test part.

THE SELECTION RULE, WHICH IS THE WHOLE POINT
--------------------------------------------
The winner is chosen by **mean validation macro-F1**, and only then is that
configuration's test score reported. The test folds never enter the decision.
This is the one discipline that makes every other number in the project
quotable: if the search had picked the configuration with the best test score,
the reported score would be the maximum of 9 or 12 draws and would mean nothing.

The script prints both, side by side, so the gap between "best by validation"
and "best by test" is visible instead of hidden. That gap is the cost of
honesty, measured.

WHY BOTH LABELS GET THE SAME GRID
---------------------------------
The expected result is asymmetric, and that asymmetry is evidence:

* On the **expert's verdict** (a label produced by people who listened), the
  search should move the score, and validation should predict test.
* On the **parent's reason tag**, every configuration should land near the
  0.111 majority baseline and the ranking should be noise -- so the
  correlation between validation and test across configurations collapses.

If that is what comes out, then "the limit is the label, not the tuning" stops
being an opinion. Nobody can answer the result with "you didn't tune it".

SCOPE AND COST
--------------
* Grouped split only. The random split is a leakage control, not something to
  tune on; tuning on it would be tuning on the leak.
* One seed (0) during the search, because 9 or 12 configurations x 5 folds is
  already the budget. The selected configuration is then re-run with three
  seeds by the model scripts themselves -- that is where mean +- sd comes from.
* Model A: ~47 s per fold, so ~35 min per label. Model B's head: ~2.5 s per
  fold, so ~2.5 min per label. The AST encoder is not re-run; its embeddings
  are cached (step 6a).

OUTPUT
    results/07_search.csv        one row per (task, model, configuration)
    results/07_search_folds.csv  one row per fold, so any cell is recomputable
    results/07_search.txt        the tables and the selection, as printed

USAGE
    python -I scripts/07_search.py cache/features.npz cache/ast_pad.npz results \
        --smoke                      # 2 minutes: does it run at all?
    python -I scripts/07_search.py cache/features.npz cache/ast_pad.npz results
"""

import importlib.util
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH_SEED = 0
SPLIT = "grouped"

# Model A is searched along TWO SLICES through the reported configuration
# rather than over a full cube:
#
#   slice 1  lr x dropout, at the default width   -- how much regularisation?
#   slice 2  lr x width,   at the default dropout -- was the model too small?
#
# Why slices and not 3 x 3 x 3: with five folds, a 27-cell cube would mostly
# rank noise, and the second slice is the one that answers the obvious
# objection to a negative result ("you didn't give it enough capacity").
# 15,354 / 60,658 / 241,122 parameters is a 16x capacity range. The cost of
# slicing is that an interaction between width and dropout would go unseen --
# stated in the report rather than quietly ignored.
A_LEARNING_RATES = (1e-4, 3e-4, 1e-3)
A_DROPOUTS = (0.1, 0.3, 0.5)
A_WIDTHS = ((8, 16, 32, 32), (16, 32, 64, 64), (32, 64, 128, 128))
A_DEFAULT_DROPOUT = 0.3
A_DEFAULT_WIDTH = (16, 32, 64, 64)       # the width every reported number used
A_EPOCHS = 40

# Model B's head: learning rate, head shape, weight decay. The encoder is
# frozen, so this searches the probe, not the representation.
B_LEARNING_RATES = (3e-4, 1e-3, 3e-3)
B_HEADS = ("linear", "mlp")
B_WEIGHT_DECAYS = (1e-2, 1e-1)
B_EPOCHS = 60


def load_module(filename, name):
    """Import a numbered pipeline script.

    `import 05_model_a` is not legal Python, and copying the training loop in
    here would be worse: the search would then measure a second implementation
    of the model instead of the model. So the real file is loaded by path.
    """
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Config(dict):
    """A configuration: a dict that can also be used as `args` by model B."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:                      # pragma: no cover
            raise AttributeError(key) from exc

    def label(self):
        return "  ".join(f"{k}={v}" for k, v in self.items())


def task_data(task):
    """(frame, y, n_classes, folds) for one task, from its registered files."""
    spec = common.TASKS[task]
    frame = common.load_task(spec["manifest"], task)
    labels = sorted(frame["y"].unique())
    y = frame["y"].map({name: i for i, name in enumerate(labels)}).to_numpy()
    folds = common.load_frozen_folds(spec["folds"], frame, SPLIT)
    return frame, y, labels, folds


def take(cache, key, frame):
    """Rows of a cache array in manifest order."""
    position = {path: i for i, path in enumerate(cache["wav_path"])}
    return cache[key][np.array([position[p] for p in frame["wav_path"]])]


def main(features_path, embed_path, out_dir, smoke=False, tag="07_search"):
    os.makedirs(out_dir, exist_ok=True)
    global A_LEARNING_RATES, A_DROPOUTS, A_EPOCHS
    global B_LEARNING_RATES, B_HEADS, B_WEIGHT_DECAYS, B_EPOCHS
    global A_WIDTHS
    if smoke:
        # A few tiny configurations per model, two epochs: proves the whole
        # script runs end to end before it is given real GPU time. Not a result.
        A_LEARNING_RATES, A_DROPOUTS, A_EPOCHS = (3e-4,), (0.3, 0.5), 2
        A_WIDTHS = ((8, 16, 32, 32), (16, 32, 64, 64))
        B_LEARNING_RATES, B_HEADS, B_WEIGHT_DECAYS, B_EPOCHS = (1e-3,), ("linear",), (1e-2, 1e-1), 3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hardware = (torch.cuda.get_device_name(0) if device.type == "cuda"
                else "CPU")
    model_a = load_module("05_model_a.py", "model_a")
    model_b = load_module("06_model_b.py", "model_b")
    features_cache = np.load(features_path, allow_pickle=False)
    embed_cache = np.load(embed_path, allow_pickle=False)

    report = []

    def line(text=""):
        print(text, flush=True)
        report.append(text)

    line("=" * 78)
    line("HYPERPARAMETER SEARCH -- selection on validation, test reported after")
    line("=" * 78)
    line(f"  device        : {device} ({hardware})")
    line(f"  split         : {SPLIT} only (tuning on the random split would be "
         "tuning on the leak)")
    line(f"  seed          : {SEARCH_SEED} during the search; the winner is "
         "re-run with three")
    line(f"  model A slices: lr {A_LEARNING_RATES} x dropout {A_DROPOUTS} at "
         f"width {A_DEFAULT_WIDTH}, and lr x width {A_WIDTHS} at dropout "
         f"{A_DEFAULT_DROPOUT}")
    line(f"                  (15,354 / 60,658 / 241,122 parameters -- a 16x "
         "capacity range, so 'the model was too small' is testable)")
    line(f"  model B grid  : lr {B_LEARNING_RATES} x head {B_HEADS} x "
         f"weight decay {B_WEIGHT_DECAYS} = "
         f"{len(B_LEARNING_RATES) * len(B_HEADS) * len(B_WEIGHT_DECAYS)} "
         "configurations")

    fold_rows, config_rows = [], []

    for task in ("quality", "reason"):
        frame, y, labels, folds = task_data(task)
        n_classes = len(labels)
        log_mel = take(features_cache, "log_mel", frame)
        n_frames = take(features_cache, "n_frames", frame)
        embeddings = take(embed_cache, "embedding", frame)

        line("")
        line("-" * 78)
        line(f"TASK: {task}  ({common.TASKS[task]['role']})   "
             f"{len(frame)} clips, {n_classes} classes")
        line("-" * 78)

        # Build the two slices, then drop the duplicate where they cross (the
        # default dropout at the default width appears in both).
        unique = {}
        for lr, dropout in itertools.product(A_LEARNING_RATES, A_DROPOUTS):
            unique.setdefault((lr, dropout, A_DEFAULT_WIDTH), []).append("lr_x_dropout")
        for lr, width in itertools.product(A_LEARNING_RATES, A_WIDTHS):
            unique.setdefault((lr, A_DEFAULT_DROPOUT, width), []).append("lr_x_width")

        plans = []
        for (lr, dropout, width), slices in unique.items():
            plans.append(("model_a", Config(
                lr=lr, dropout=dropout, channels="-".join(map(str, width)),
                epochs=A_EPOCHS, batch_size=32, weight_decay=1e-2,
                slice="+".join(slices))))
        for lr, head, weight_decay in itertools.product(
                B_LEARNING_RATES, B_HEADS, B_WEIGHT_DECAYS):
            plans.append(("model_b", Config(lr=lr, head=head,
                                            weight_decay=weight_decay,
                                            epochs=B_EPOCHS, batch_size=32,
                                            hidden=128, dropout=0.3,
                                            task=task, slice="head")))

        for model_name, config in plans:
            val_scores, test_scores = [], []
            started = time.perf_counter()
            for fold_i, (train_idx, val_idx, test_idx) in enumerate(folds):
                if model_name == "model_a":
                    result = model_a.train_one_fold(
                        (log_mel, n_frames, y), train_idx, val_idx, test_idx,
                        n_classes, device, SEARCH_SEED, config["epochs"],
                        config["batch_size"], config["lr"],
                        config["weight_decay"], config["dropout"],
                        channels=tuple(int(c) for c in
                                       config["channels"].split("-")))
                else:
                    result = model_b.train_one_fold(
                        embeddings, y, train_idx, val_idx, test_idx, n_classes,
                        device, SEARCH_SEED, config)
                test_f1 = common.scores(result["test_true"], result["test_pred"],
                                        labels=list(range(n_classes)))["macro_f1"]
                val_scores.append(result["final_val_macro_f1"])
                test_scores.append(test_f1)
                fold_rows.append({"task": task, "model": model_name,
                                  **config, "fold": fold_i,
                                  "val_macro_f1": result["final_val_macro_f1"],
                                  "test_macro_f1": test_f1})
            seconds = time.perf_counter() - started
            config_rows.append({
                "task": task, "model": model_name, **config,
                "val_macro_f1_mean": float(np.mean(val_scores)),
                "val_macro_f1_sd": float(np.std(val_scores, ddof=1)),
                "test_macro_f1_mean": float(np.mean(test_scores)),
                "test_macro_f1_sd": float(np.std(test_scores, ddof=1)),
                "n_parameters": result["n_parameters"],
                "seconds_5_folds": seconds,
                "hardware": hardware,
            })
            line(f"  {model_name:<8} {config.label():<58} "
                 f"val {np.mean(val_scores):.3f}  test {np.mean(test_scores):.3f}  "
                 f"({seconds:.0f} s)")

    table = pd.DataFrame(config_rows)
    folds_table = pd.DataFrame(fold_rows)

    # ---- selection, and whether validation deserved to be trusted ----------
    line("")
    line("=" * 78)
    line("SELECTION -- the winner is the best VALIDATION score, not the best test")
    line("=" * 78)
    for (task, model_name), part in table.groupby(["task", "model"], sort=False):
        chosen = part.loc[part["val_macro_f1_mean"].idxmax()]
        best_test = part.loc[part["test_macro_f1_mean"].idxmax()]
        spearman = part["val_macro_f1_mean"].corr(part["test_macro_f1_mean"],
                                                  method="spearman")
        keys = [k for k in ("lr", "dropout", "channels", "head", "weight_decay")
                if k in part.columns and part[k].notna().any()]
        shown = "  ".join(f"{k}={chosen[k]}" for k in keys)
        line("")
        line(f"  {task} / {model_name}  ({len(part)} configurations)")
        line(f"      chosen by validation : {shown}")
        line(f"      its test score       : {chosen['test_macro_f1_mean']:.3f} "
             f"(validation said {chosen['val_macro_f1_mean']:.3f})")
        line(f"      best test in the grid: {best_test['test_macro_f1_mean']:.3f}"
             f"   <- NOT reported as a result; shown to price the discipline")
        line(f"      cost of honesty      : "
             f"{chosen['test_macro_f1_mean'] - best_test['test_macro_f1_mean']:+.3f}")
        # A tie across the grid makes the correlation undefined; say so rather
        # than printing nan into a table someone will read as a result.
        shown_corr = ("undefined (scores tied)" if pd.isna(spearman)
                      else f"{spearman:+.3f}")
        line(f"      val/test rank corr.  : {shown_corr}"
             "   <- does validation know anything here?")

    line("")
    line("  READING: a positive rank correlation means the validation part is")
    line("  informative, so tuning is possible. Near zero or negative means the")
    line("  grid is being ranked by noise -- the honest response is to stop")
    line("  tuning and report the baseline-level score, which is what the")
    line("  parent's reason label gets.")

    csv_path = os.path.join(out_dir, f"{tag}.csv")
    folds_path = os.path.join(out_dir, f"{tag}_folds.csv")
    txt_path = os.path.join(out_dir, f"{tag}.txt")
    table.to_csv(csv_path, index=False)
    folds_table.to_csv(folds_path, index=False)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nwritten: {csv_path}")
    print(f"written: {folds_path}")
    print(f"written: {txt_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features_path", help="cache/features.npz (log-mel)")
    parser.add_argument("embed_path", help="cache/ast_pad.npz (frozen AST)")
    parser.add_argument("out_dir")
    parser.add_argument("--smoke", action="store_true",
                        help="2 tiny configurations, 2 epochs: check the script "
                             "runs before spending GPU time on it")
    parser.add_argument("--tag", default="07_search")
    parsed = parser.parse_args()
    raise SystemExit(main(parsed.features_path, parsed.embed_path,
                          parsed.out_dir, parsed.smoke, parsed.tag))
