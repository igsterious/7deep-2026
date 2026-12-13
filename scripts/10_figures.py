"""Figures for the report and the slides.

Reads only committed result files and computes nothing of its own beyond
re-plotting them, exactly like 09_table.py.  Three figures:

  10_results.png    macro-F1 per model, one panel per label, with the two
                    reference lines a score has to be read against
  10_leak.png       what the random split would have added (the leakage
                    experiment, which is the central measurement)
  10_per_class.png  per-class F1 against per-class support for the best
                    model on the parent's label -- why 0.151 is not a result

Usage:  python -I scripts/10_figures.py results results/figures
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display in Colab or on a laptop over ssh
import matplotlib.pyplot as plt
import pandas as pd

# Shorter names than the table uses: a bar label has to fit under a bar.
SHORT = {
    "majority class": "majority",
    "MFCC stats + logistic regression": "MFCC\n+logreg",
    "A: CNN on log-mel, default": "A: CNN\ndefault",
    "A: CNN on log-mel, tuned": "A: CNN\ntuned",
    "B: frozen AST + linear probe": "B: AST\n+linear",
    "B: frozen AST + MLP head, tuned": "B: AST\n+MLP tuned",
}
# chance = 1/n_classes; the majority-class macro-F1 comes from the table itself
CHANCE = {"reason": 1 / 8, "quality": 1 / 2}
TITLE = {
    "reason": "parent's label: why the baby cries (8 classes)",
    "quality": "expert's label: accept this recording (2 classes)",
}
GREY, BLUE = "#9e9e9e", "#1f77b4"


def results_figure(table, out_path):
    """macro-F1 per model, one panel per label, shared bar order."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, task in zip(axes, ("reason", "quality")):
        rows = table[table["task"] == task]
        names = [SHORT[m] for m in rows["model"]]
        values = rows["macro_f1_grouped"].to_numpy()
        errors = rows["seed_sd"].fillna(0).to_numpy()  # baselines have no seeds
        # the first two bars are reference rows, not models -- grey them out
        colours = [GREY, GREY] + [BLUE] * (len(values) - 2)
        ax.bar(names, values, yerr=errors, capsize=3, color=colours)
        majority = float(rows.iloc[0]["macro_f1_grouped"])
        ax.axhline(majority, color="#d62728", lw=1, ls="--",
                   label=f"majority class ({majority:.3f})")
        ax.set_title(TITLE[task], fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("macro-F1, grouped 5-fold")
    fig.suptitle("Identical audio, folds, metric and code; one different label",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def leak_figure(table, out_path):
    """What a random clip-level split would have added, per model and label."""
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    models = [m for m in SHORT if m != "majority class"]
    width = 0.38
    for offset, task, colour in ((-width / 2, "reason", "#d62728"),
                                 (+width / 2, "quality", "#2ca02c")):
        rows = table[table["task"] == task].set_index("model")
        values = [float(rows.loc[m, "leak_delta"]) for m in models]
        positions = [i + offset for i in range(len(models))]
        ax.bar(positions, values, width, color=colour, label=TITLE[task].split(":")[0])
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([SHORT[m] for m in models], fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("macro-F1 added by a\nrandom clip-level split")
    ax.set_title("The leak fills a vacuum: it inflates the task the model cannot learn",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def per_class_figure(per_class, out_path):
    """Per-class F1 beside per-class support for the best parent-label model."""
    per_class = per_class.sort_values("support", ascending=False)
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ax.bar(per_class["class"], per_class["f1"], color=BLUE)
    ax.set_ylabel("per-class F1")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    for x, (f1, support) in enumerate(zip(per_class["f1"], per_class["support"])):
        ax.text(x, f1 + 0.03, f"n={support}", ha="center", fontsize=8)
    ax.set_title("Best model on the parent's label (B: AST + MLP, tuned, seed 0):\n"
                 "macro-F1 0.151 is one class working and seven at nothing",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    results_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(results_dir / "09_results_table.csv")
    # keep the table's own row order, which runs baseline -> A -> B
    order = {name: i for i, name in enumerate(SHORT)}
    table = table.sort_values("model", key=lambda s: s.map(order), kind="stable")
    per_class = pd.read_csv(results_dir / "08_tuned_model_b_reason_per_class_seed0.csv")

    written = []
    for name, fn, arg in (("10_results.png", results_figure, table),
                          ("10_leak.png", leak_figure, table),
                          ("10_per_class.png", per_class_figure, per_class)):
        fn(arg, out_dir / name)
        written.append(out_dir / name)

    report = results_dir / "10_figures.txt"
    report.write_text(
        "Figures written from committed result files only.\n\n"
        "sources:\n"
        "  results/09_results_table.csv\n"
        "  results/08_tuned_model_b_reason_per_class_seed0.csv\n\n"
        "written:\n" + "".join(f"  {p.as_posix()}\n" for p in written),
        encoding="utf-8")
    for p in written:
        print(f"wrote {p.as_posix()}")
    print(f"wrote {report.as_posix()}")


if __name__ == "__main__":
    main()
