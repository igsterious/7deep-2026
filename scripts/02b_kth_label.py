"""
02b_kth_label.py -- recover the second, independent label layer.

WHAT THIS IS
------------
The corpus ships twice over. The two upload buckets hold every clip a parent
ever submitted, tagged by that parent. Alongside them sits
`donateacry_corpus_cleaned_and_updated_data`, the subset the KTH research group
kept after listening to the recordings themselves.

The cleaned files kept their original filenames. So matching filename stems
between the two recovers, for free, a label nobody published as a label:
**did an expert accept this recording, or throw it out?**

That label is independent of the parent's tag, it was produced by people who
listened to the audio, and it is nearly balanced. Everything the project says
about the reason task being at the label ceiling depends on having a second
task where the same pipeline works -- this is that task.

WHAT IT IS NOT
--------------
KTH did not record *why* each clip was dropped. A rejected clip may be silence,
room noise, a distorted recording, a non-cry vocalisation, or a cry whose tag
they disbelieved. So the label is "would an expert accept this recording into a
cry corpus", not "is this a cry". The slides and the report must say so; the
task is still well posed, because acceptance is a property of the audio.

THE ONE CONFOUND, AND HOW IT IS REMOVED
---------------------------------------
KTH dropped three of the parent classes wholesale -- `dk` (194 clips), `lo`
(23) and `sc` (15) kept 0 % -- so on the full corpus "rejected" would partly
mean "belongs to a class KTH abandoned", which is a property of the tag rather
than of the sound. Those classes are therefore excluded here. Inside the six
classes KTH retained, the acceptance rate runs from 41 % to 59 %, so the parent
tag no longer predicts the verdict and the label has to be earned from audio.

OUTPUT
    results/02b_manifest_quality.csv   the manifest for this task, with an
                                       `expert_verdict` column (accept/reject)
    results/02b_kth_label.txt          the counts behind every claim above

USAGE
    python -I scripts/02b_kth_label.py results/01_manifest_kept.csv \\
        data/donateacry_corpus_cleaned_and_updated_data results
"""

import os
import pathlib
import sys

import pandas as pd

# The six parent classes KTH kept clips from. Derived, not assumed: the report
# this script writes prints the acceptance rate of every class, including the
# three that are 0 % and therefore excluded.
KTH_RETAINED = ("hu", "ti", "dc", "bp", "bu", "ch")


def main(manifest_path, cleaned_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    report = []

    def line(text=""):
        print(text)
        report.append(text)

    accepted_stems = {p.stem for p in pathlib.Path(cleaned_dir).rglob("*")
                      if p.is_file()}
    frame = pd.read_csv(manifest_path)
    frame["stem"] = [pathlib.Path(p).stem for p in frame["wav_path"]]
    frame["accepted"] = frame["stem"].isin(accepted_stems)

    line("=" * 70)
    line("THE SECOND LABEL LAYER -- did an expert accept this recording?")
    line("=" * 70)
    line(f"  manifest           : {manifest_path}  ({len(frame)} clips)")
    line(f"  cleaned subset     : {cleaned_dir}  ({len(accepted_stems)} files)")
    line(f"  stems matched      : {int(frame['accepted'].sum())}")
    line("")
    line("  acceptance rate by the parent's own tag:")
    line(f"      {'tag':<6} {'clips':>6} {'accepted':>9} {'rate':>7}   kept by KTH?")
    table = (frame.groupby("reason")["accepted"]
             .agg(clips="size", accepted="sum").reset_index())
    table["rate"] = table["accepted"] / table["clips"]
    for _, row in table.sort_values("clips", ascending=False).iterrows():
        used = "yes" if row["reason"] in KTH_RETAINED else "NO -- 0 %, excluded"
        line(f"      {row['reason']:<6} {int(row['clips']):>6} "
             f"{int(row['accepted']):>9} {row['rate']:>7.3f}   {used}")

    kept = frame[frame["reason"].isin(KTH_RETAINED)].copy()
    kept["expert_verdict"] = kept["accepted"].map({True: "accept", False: "reject"})
    kept = kept.drop(columns=["stem", "accepted"]).reset_index(drop=True)

    counts = kept["expert_verdict"].value_counts()
    line("")
    line("  the task, after excluding the three abandoned classes:")
    line(f"      clips           : {len(kept)}")
    line(f"      accept          : {int(counts.get('accept', 0))}")
    line(f"      reject          : {int(counts.get('reject', 0))}")
    line(f"      majority share  : {counts.max() / len(kept):.3f}"
         "   <- near balanced, unlike the 80 % of the reason task")
    line(f"      app instances   : {kept['uuid'].nunique()}"
         "   <- still the split unit (D6)")

    out_csv = os.path.join(out_dir, "02b_manifest_quality.csv")
    kept.to_csv(out_csv, index=False)
    out_txt = os.path.join(out_dir, "02b_kth_label.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nwritten: {out_csv}")
    print(f"written: {out_txt}")
    print("\nNext: build this task's own folds, then run the models on them.")
    print(f"  python -I scripts/03b_make_folds.py {out_csv} "
          "results/03b_folds_quality.csv quality")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    raise SystemExit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
