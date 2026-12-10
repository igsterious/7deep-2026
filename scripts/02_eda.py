"""
02_eda.py -- exploratory analysis on the manifest, and the exclusion rule.

Reads results/01_manifest.csv and nothing else (D-rule: one source of truth).
Writes a text report and three figures. Every number quoted in the report comes
from here; nothing is typed by hand.

WHAT THIS SCRIPT IS FOR
-----------------------
Four questions, in the order they have to be answered:

Q1  Are all the clips actually recordings?
    No. Eleven are shorter than 5 s against a median of 7.0 s, and two are
    4 milliseconds long. They come from a single app instance and all carry
    the same label. Padding a 4 ms clip up to a model's input window produces
    silence labelled "tired" -- label noise we would be adding ourselves.
    The exclusion rule and its cost are therefore decided and published here
    (D8: counted, never silently dropped).

Q2  Does the recording platform predict the label?
    Yes, significantly. That matters because platform is perfectly recoverable
    from the native sample rate (Android 8 kHz AMR, iOS 16 kHz ADPCM), so a
    model fed the native band could score by identifying the phone and using
    that phone's label prior. This is the second leakage channel in this
    corpus, after baby identity (D6), and it is why every clip is forced
    through a 4 kHz band limit in step 01 (D14).

Q3  How concentrated are the groups?
    The split unit is the app instance (D6). This re-measures it on the data
    that survives exclusion, because the exclusion removed a whole instance.

Q4  Can the headline task support per-class claims under grouped 5-fold?
    For the rare classes, no -- and the per-class support printed here is what
    goes next to every per-class F1 in the report (D13).

USAGE
    python -I scripts/02_eda.py results/01_manifest.csv results/02_eda.txt results/figures
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")           # no display in Colab or in a terminal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

# --- the exclusion rule -------------------------------------------------
# A cry needs to be audible for longer than this to be a cry. 1.0 s is chosen
# rather than 3.0 s because it is the smallest rule that removes the clips that
# are unambiguously not recordings (4 ms, 360 ms, 644 ms) while discarding the
# least data; the sensitivity of the rule is printed below so the choice can be
# checked rather than taken on trust.
MIN_DURATION_S = 1.0

REASON_NAMES = {"hu": "hungry", "dk": "don't know", "ti": "tired",
                "dc": "discomfort", "bp": "belly pain", "lo": "lonely",
                "bu": "needs burping", "sc": "scared", "ch": "cold/hot"}
AGE_NAMES = {"04": "0-4 weeks", "48": "4-8 weeks", "26": "2-6 months",
             "72": "7 mo - 2 yr", "22": "over 2 years"}
N_FOLDS = 5


class Report:
    """Collects printed lines so the same text goes to stdout and to a file."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)

    def head(self, title):
        self("")
        self("=" * 70)
        self(title)
        self("=" * 70)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


def majority_baseline(series):
    """Accuracy of always predicting the most frequent class, as a percentage."""
    return 100.0 * series.value_counts().iloc[0] / len(series)


def main(manifest_path, report_path, figure_dir):
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    m = pd.read_csv(manifest_path)
    say = Report()

    # ------------------------------------------------------------------ Q1
    say.head("Q1  ARE ALL THE CLIPS RECORDINGS?  (the exclusion rule)")
    d = m.out_duration_s
    say(f"  clips in manifest : {len(m)}")
    say(f"  duration seconds  : min {d.min():.3f} / median {d.median():.2f} / "
        f"max {d.max():.2f}")
    say("")
    say("  sensitivity of the exclusion threshold:")
    say("      threshold    clips dropped    instances affected    labels affected")
    for t in (0.5, 1.0, 2.0, 3.0, 5.0):
        drop = m[d < t]
        say(f"      < {t:>4.1f} s {len(drop):>14} {drop.uuid.nunique():>21} "
            f"{', '.join(sorted(drop.reason.unique())) or '-':>18}")

    dropped = m[d < MIN_DURATION_S]
    say("")
    say(f"  RULE APPLIED: drop clips shorter than {MIN_DURATION_S} s "
        f"-> {len(dropped)} clips dropped, {len(m) - len(dropped)} kept")
    if len(dropped):
        say("  every dropped clip, named (D8 -- counted, never silently dropped):")
        for _, r in dropped.sort_values("out_duration_s").iterrows():
            say(f"      {r.out_duration_s:>6.3f} s  {r.platform:<8} "
                f"reason={r.reason} age={r.age} gender={r.gender}")
            say(f"               {r.source_file}")
        say("")
        say(f"  All of them come from {dropped.uuid.nunique()} app instance(s) and "
            f"carry the label(s): {', '.join(sorted(dropped.reason.unique()))}.")
        say("  This is why the rule is published: the dropped clips are not spread")
        say("  evenly, so dropping them changes one class more than the others.")
        for reason in sorted(dropped.reason.unique()):
            before = (m.reason == reason).sum()
            after = before - (dropped.reason == reason).sum()
            say(f"      class '{reason}' ({REASON_NAMES[reason]}): "
                f"{before} -> {after} clips")

    kept = m[d >= MIN_DURATION_S].copy()

    # ------------------------------------------------------------------ Q2
    say.head("Q2  DOES THE PLATFORM PREDICT THE LABEL?  (the second leak)")
    say("  Native format is a perfect proxy for platform:")
    for (platform, rate, codec), n in (
            kept.groupby(["platform", "native_sample_rate", "codec"])
                .size().items()):
        say(f"      {platform:<8} {rate:>6} Hz  {codec:<14} {n:>5} clips")
    say("")
    say(f"  iOS share of the whole corpus: {100 * (kept.platform == 'ios').mean():.1f} %")
    say("")
    for task in ("reason", "age", "gender"):
        table = pd.crosstab(kept.platform, kept[task])
        chi2, p, dof, _ = chi2_contingency(table)
        say(f"  platform x {task:<7} chi2={chi2:>7.1f}  dof={dof:<3} p={p:.2e}"
            f"   {'<-- not independent' if p < 0.05 else '(independent)'}")
        share = (100 * table.loc["ios"] / table.sum(axis=0)).round(1)
        say("      iOS share per class: " +
            "  ".join(f"{c}={share[c]:.0f}%" for c in table.columns))
    say("")
    say("  READ THIS AS: a model that can hear which phone recorded a clip can")
    say("  predict the label better than chance without hearing the cry at all.")
    say("  Native sample rate makes the phone trivially audible, so step 01")
    say("  forces every clip through a 4 kHz band (D14). The random-split")
    say("  control in experiment I measures what that is worth.")

    # ------------------------------------------------------------------ Q3
    say.head("Q3  GROUP STRUCTURE AFTER EXCLUSION  (the split unit, D6)")
    per_uuid = kept.groupby("uuid").size()
    multi = per_uuid[per_uuid > 1]
    say(f"  clips                                  : {len(kept)}")
    say(f"  app instances (~ unique babies)        : {len(per_uuid)}")
    say(f"  instances contributing more than 1 clip: {len(multi)}")
    say(f"  largest single instance                : {per_uuid.max()} clips")
    say(f"  mean clips per instance                : {per_uuid.mean():.2f}")
    say(f"  clips from a multi-clip instance        : "
        f"{100 * multi.sum() / len(kept):.1f} %")
    mixed = kept.groupby("uuid").reason.nunique()
    say(f"  instances with more than one reason    : {(mixed > 1).sum()}")

    # ------------------------------------------------------------------ Q4
    say.head("Q4  CAN THE RARE CLASSES SUPPORT A PER-CLASS CLAIM?")
    say("  Headline task: reason, 'dk' excluded (D13). Contrast: age. Control: gender.")
    for task, names in (("reason", REASON_NAMES), ("age", AGE_NAMES),
                        ("gender", {"m": "male", "f": "female"})):
        subset = kept[kept.reason != "dk"] if task == "reason" else kept
        say("")
        say(f"  {task.upper()}  (n={len(subset)}, {subset[task].nunique()} classes, "
            f"majority baseline {majority_baseline(subset[task]):.1f} % accuracy)")
        say("      class                 clips   instances   clips per fold "
            f"(grouped {N_FOLDS}-fold)")
        counts = subset.groupby(task).agg(n=(task, "size"),
                                          uuids=("uuid", "nunique"))
        for cls, row in counts.sort_values("n").iterrows():
            per_fold = row.n / N_FOLDS
            flag = "  <-- too few to claim anything" if per_fold < 5 else ""
            say(f"      {cls:<4} {names.get(cls, ''):<16} {row.n:>6} "
                f"{row.uuids:>11} {per_fold:>14.1f}{flag}")

    # --------------------------------------------------------------- figures
    say.head("FIGURES")
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.hist(m.out_duration_s, bins=60, color="#4c72b0")
    ax.axvline(MIN_DURATION_S, color="#c44e52", ls="--",
               label=f"exclusion rule: {MIN_DURATION_S} s")
    ax.set_xlabel("clip duration (s)")
    ax.set_ylabel("clips")
    ax.set_title("Clip durations, all 1,126 uploads")
    ax.legend()
    fig.tight_layout()
    p1 = os.path.join(figure_dir, "02_durations.png")
    fig.savefig(p1)
    plt.close(fig)
    say(f"  {p1}")

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, task, names in zip(axes, ("reason", "age", "gender"),
                               (REASON_NAMES, AGE_NAMES,
                                {"m": "male", "f": "female"})):
        counts = kept[task].value_counts()
        ax.barh([names.get(c, c) for c in counts.index], counts.values,
                color="#4c72b0")
        ax.set_title(f"{task} (n={len(kept)})")
        ax.set_xlabel("clips")
    fig.tight_layout()
    p2 = os.path.join(figure_dir, "02_label_distribution.png")
    fig.savefig(p2)
    plt.close(fig)
    say(f"  {p2}")

    table = pd.crosstab(kept.reason, kept.platform, normalize="index") * 100
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    im = ax.imshow(table.values, cmap="RdBu_r", vmin=0, vmax=100,
                   aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table.index)),
                  [REASON_NAMES[c] for c in table.index])
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.values[i, j]:.0f}", ha="center",
                    va="center", fontsize=8)
    ax.set_title("Platform share per reason (%)\n"
                 f"corpus iOS share: {100 * (kept.platform == 'ios').mean():.0f} %")
    fig.colorbar(im, ax=ax, label="% of class")
    fig.tight_layout()
    p3 = os.path.join(figure_dir, "02_platform_confound.png")
    fig.savefig(p3)
    plt.close(fig)
    say(f"  {p3}")

    # --------------------------------------------------------------- output
    kept_path = manifest_path.replace(".csv", "_kept.csv")
    kept.to_csv(kept_path, index=False)
    say("")
    say(f"  manifest after exclusion: {kept_path}  ({len(kept)} rows)")
    say("  Downstream scripts read THAT file, so the exclusion cannot be")
    say("  forgotten by one script and applied by another.")
    say.save(report_path)
    print(f"\nreport written: {report_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
