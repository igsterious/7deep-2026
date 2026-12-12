"""
09_table.py -- assemble the one results table (requirement 9).

WHAT IT DOES
------------
Reads the committed result CSVs and writes a single table in three forms:
Markdown for the report and slides, CSV for machine reading, and a plain-text
version with a provenance block naming the file every number came from.

It computes nothing new. If a number is not in `results/`, it does not appear
here -- which is the point: at the defence, every figure on a slide can be
traced to a file with a commit behind it.

WHAT IS IN THE TABLE
--------------------
For each model and each of the two labels, on the grouped split (the honest
one):

  macro-F1        mean over 3 seeds +- the spread across those seeds
  balanced acc    the same, as a second metric that ignores class imbalance
  leak            random-split macro-F1 minus grouped: what a careless split
                  would have added
  parameters      trained, and frozen where a pretrained encoder is used
  cost            training seconds per 5-fold run, inference clips/s, hardware

ON HARDWARE
-----------
The runs were made on two machines, and timings across them are not
comparable. Rows carry their own `hardware` column where the script that wrote
them recorded it; for the earlier runs it is supplied here from the documented
mapping below, because those scripts did not yet record it. Timings are only
compared within a machine, and the table says which.

USAGE
    python -I scripts/09_table.py results
"""

import os
import re
import sys

import numpy as np
import pandas as pd

LABELS = {
    "reason": "parent's label (why the baby cries, 8 classes)",
    "quality": "expert's label (accept this recording, 2 classes)",
}

# Hardware for runs whose scripts did not yet record it. The 08_* runs were
# made in the Colab session of 12 Dec 2026 on an L4; the 04/05/06 runs on the
# laptop's T550. Stated here rather than inferred, so it can be checked.
T550 = "NVIDIA T550 Laptop GPU"
L4 = "NVIDIA L4"
CPU = "CPU"

MODELS = [
    {"name": "majority class", "kind": "baseline", "hardware": CPU,
     "files": {"reason": "04_baseline.csv", "quality": "04_baseline_quality.csv"},
     "where": {"model": "majority"}},
    {"name": "MFCC stats + logistic regression", "kind": "baseline", "hardware": CPU,
     "files": {"reason": "04_baseline.csv", "quality": "04_baseline_quality.csv"},
     "where": {"model": "logreg"}},
    {"name": "A: CNN on log-mel, default", "kind": "neural", "hardware": T550,
     "files": {"reason": "05_model_a_final.csv",
               "quality": "05_model_a_quality.csv"}},
    {"name": "A: CNN on log-mel, tuned", "kind": "neural", "hardware": L4,
     "files": {"reason": "08_tuned_model_a_reason.csv",
               "quality": "08_tuned_model_a_quality.csv"}},
    {"name": "B: frozen AST + linear probe", "kind": "neural", "hardware": T550,
     "files": {"reason": "06_model_b.csv", "quality": "06_model_b_quality.csv"}},
    {"name": "B: frozen AST + MLP head, tuned", "kind": "neural", "hardware": L4,
     "files": {"reason": "08_tuned_model_b_reason.csv",
               "quality": "08_tuned_model_b_quality.csv"}},
]


def cell(frame, model, task, out_dir, provenance):
    """One row of the table for one model on one task."""
    path = os.path.join(out_dir, model["files"][task])
    table = pd.read_csv(path)
    if "where" in model:
        for column, value in model["where"].items():
            table = table[table[column] == value]
    if task in table.get("task", pd.Series(dtype=object)).values:
        table = table[table["task"] == task]
    provenance.add(model["files"][task])

    parts = {}
    for split in ("grouped", "random"):
        part = table[table["split"] == split]
        if part.empty:
            return None
        # Baselines have one row per split; neural models have one per seed.
        parts[split] = {
            "macro_f1": float(part["macro_f1_mean"].mean()),
            "seed_sd": (float(part["macro_f1_mean"].std(ddof=1))
                        if len(part) > 1 else np.nan),
            "fold_sd": float(part["macro_f1_sd"].mean()),
            "balanced_acc": float(part["balanced_acc_mean"].mean()),
            "n_seeds": len(part),
        }

    grouped, random_split = parts["grouped"], parts["random"]
    row = {
        "model": model["name"],
        "task": task,
        "macro_f1_grouped": round(grouped["macro_f1"], 3),
        "seed_sd": (round(grouped["seed_sd"], 3)
                    if not np.isnan(grouped["seed_sd"]) else None),
        "fold_sd": round(grouped["fold_sd"], 3),
        "balanced_acc_grouped": round(grouped["balanced_acc"], 3),
        "macro_f1_random": round(random_split["macro_f1"], 3),
        "leak_delta": round(random_split["macro_f1"] - grouped["macro_f1"], 3),
        "n_seeds": grouped["n_seeds"],
    }

    source = table[table["split"] == "grouped"]
    row["n_parameters"] = (int(source["n_parameters"].iloc[0])
                           if "n_parameters" in source else None)
    row["n_parameters_frozen"] = (int(source["n_parameters_frozen"].iloc[0])
                                  if "n_parameters_frozen" in source else None)
    row["train_seconds_5_folds"] = (round(float(source["train_seconds_total"].mean()), 1)
                                    if "train_seconds_total" in source else None)
    for column in ("inference_clips_per_s", "head_clips_per_s"):
        if column in source:
            row["inference_clips_per_s"] = round(float(source[column].mean()))
            break
    else:
        row["inference_clips_per_s"] = None
    # Prefer what the run itself recorded over the mapping above.
    recorded = source["hardware"].iloc[0] if "hardware" in source else None
    row["hardware"] = recorded if isinstance(recorded, str) else model["hardware"]
    return row


def encoder_cost(out_dir, provenance):
    """AST's own throughput, from the two step-6a reports."""
    # The T550 figure comes from the 160-clip timing run on an IDLE card, not
    # from the full-corpus pass: that one shared the GPU with a model A run and
    # reports 0.5 clips/s, which measures the contention, not the encoder.
    found = {}
    for name, hardware in (("06a_embed_ast_pad_first160.txt", T550),
                           ("06a_embed_ast_pad_l4.txt", L4)):
        path = os.path.join(out_dir, name)
        if not os.path.exists(path):
            continue
        text = open(path, encoding="utf-8").read()
        match = re.search(r"throughput\s*:\s*([\d.]+) clips/s", text)
        if match:
            found[hardware] = float(match.group(1))
            provenance.add(name)
    return found


def main(out_dir):
    provenance = set()
    rows = [r for model in MODELS for task in LABELS
            if (r := cell(pd, model, task, out_dir, provenance)) is not None]
    table = pd.DataFrame(rows)
    encoder = encoder_cost(out_dir, provenance)

    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    say("# Results")
    say()
    say("Macro-F1 on the **grouped** 5-fold split (no app instance on two "
        "sides), mean over 3 seeds where the model has seeds. `leak` is what "
        "the random-split control would have added.")

    for task, description in LABELS.items():
        part = table[table["task"] == task]
        say()
        say(f"## {description}")
        say()
        say("| model | trained params | frozen | macro-F1 | balanced acc | leak |")
        say("|---|---:|---:|---:|---:|---:|")
        for _, r in part.iterrows():
            score = (f"**{r.macro_f1_grouped:.3f}** ± {r.seed_sd:.3f}"
                     if r.seed_sd is not None and not pd.isna(r.seed_sd)
                     else f"{r.macro_f1_grouped:.3f}")
            def count(value):
                return "—" if value is None or pd.isna(value) else f"{int(value):,}"

            trained, frozen = count(r.n_parameters), count(r.n_parameters_frozen)
            say(f"| {r.model} | {trained} | {frozen} | {score} | "
                f"{r.balanced_acc_grouped:.3f} | {r.leak_delta:+.3f} |")

    say()
    say("## Cost")
    say()
    say("Timings are comparable only within a machine; the hardware is named "
        "per row.")
    say()
    say("| model | label | train s / 5 folds | inference clips/s | hardware |")
    say("|---|---|---:|---:|---|")
    # Model B's figure is the HEAD alone, which is why it looks absurd. Saying
    # so in the table matters more than the number does.
    for _, r in table.iterrows():
        if (r.train_seconds_5_folds is None or pd.isna(r.train_seconds_5_folds)
                or r.inference_clips_per_s is None
                or pd.isna(r.inference_clips_per_s)):
            continue
        speed = f"{int(r.inference_clips_per_s):,}"
        if r.model.startswith("B:"):
            speed += " (head only)"
        say(f"| {r.model} | {r.task} | {r.train_seconds_5_folds:.0f} | "
            f"{speed} | {r.hardware} |")
    if encoder:
        say()
        say("Model B's head is effectively free, which is why its figure above "
            "is absurd. The frozen AST encoder runs once per clip before the "
            "head sees anything, so **this** is model B's real inference "
            "cost:")
        say()
        for hardware, rate in sorted(encoder.items(), key=lambda kv: kv[1]):
            say(f"* **{rate} clips/s** on {hardware}")

    say()
    say("## Where every number comes from")
    say()
    for name in sorted(provenance):
        say(f"* `results/{name}`")
    say()
    say("Assembled by `scripts/09_table.py`, which reads those files and "
        "computes nothing of its own.")

    stem = os.path.join(out_dir, "09_results_table")
    table.to_csv(stem + ".csv", index=False)
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwritten: {stem}.csv")
    print(f"written: {stem}.md")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    raise SystemExit(main(sys.argv[1]))
