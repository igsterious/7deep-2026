"""
00_inspect_corpus.py -- establish the basic facts about the donateacry corpus.

WHY THIS SCRIPT EXISTS
----------------------
Every number quoted in the plan, the report and the defence has to come from a
script you can re-run, not from something someone told you. This script prints
all of them. If a number in the report does not appear in this output, it is
wrong.

It deliberately does no machine learning and makes no decisions. It answers four
questions, in this order, because each one decides something about the project:

  Q1  How much data is there, really?          -> decides whether the task is feasible
  Q2  How are the labels distributed?          -> decides the metric (accuracy is useless
                                                  if one class is 84% of the data)
  Q3  Do clips repeat per contributor?         -> decides the SPLIT (this is the leakage
                                                  question, and it is the centrepiece)
  Q4  Is the filename metadata parseable?      -> decides whether age/gender tasks exist

USAGE
    python -I scripts/00_inspect_corpus.py data

  The `-I` flag runs Python in isolated mode: it ignores the current directory
  and user site-packages when importing. We are reading files from a directory
  we downloaded from the internet, and this removes any chance that a stray
  module sitting next to the data gets imported instead of the real one.
  The data directory is passed as an argument for the same reason -- the script
  lives in scripts/, the data lives in data/, and they never mix.

ONLY THE STANDARD LIBRARY is used here, on purpose: this script must run before
any environment is set up, so that "can I even read this data" is never blocked
on an install.
"""

import collections
import os
import statistics
import sys
import wave

# ---------------------------------------------------------------------------
# The filename schema, straight from the corpus README. This is the whole
# reason this dataset is usable for more than one task: every clip carries
# five pieces of metadata in its name.
#
#   iOS      0D1AD73E-4C5E-45F3-85C4-9A3CB71E8856-1430742197-1.0-m-04-hu.caf
#   Android  0c8f14a9-6999-485b-97a2-913c1cbf099c-1431028888092-1.7-m-26-sc.3gp
#            |------------- uuid (5 dash-parts) -------------|-ts--|ver|g|age|reason
#
# The UUID itself contains four dashes, so splitting the name on "-" gives
# 5 UUID parts followed by 4 metadata parts. That is why the code below slices
# at index 5 rather than using a regex -- it is the simplest thing that is also
# obviously correct when you read it next to the schema above.
# ---------------------------------------------------------------------------

AGE_BANDS = {
    "04": "0-4 weeks",
    "48": "4-8 weeks",
    "26": "2-6 months",
    "72": "7 months - 2 years",
    "22": "over 2 years",
}

REASONS = {
    "hu": "hungry",
    "bu": "needs burping",
    "bp": "belly pain",
    "dc": "discomfort",
    "ti": "tired",
    "lo": "lonely",
    "ch": "cold/hot",
    "sc": "scared",
    "dk": "don't know",
}

RAW_BUCKETS = ["donateacry-android-upload-bucket", "donateacry-ios-upload-bucket"]
CLEANED_DIR = "donateacry_corpus_cleaned_and_updated_data"


def parse_filename(name):
    """Return a dict of metadata for one clip, or None if the name is malformed.

    Returning None rather than raising is deliberate: the corpus is
    user-uploaded and unchecked, so malformed names are *data*, not bugs. We
    want to count them and report them, not crash on them.
    """
    stem = name.rsplit(".", 1)[0]
    parts = stem.split("-")

    # 5 UUID parts + timestamp + version + gender + age + reason = 10 parts.
    if len(parts) != 10:
        return None

    uuid = "-".join(parts[0:5])
    timestamp, version, gender, age, reason = parts[5:10]

    # Sanity-check the three categorical fields against the README's own
    # vocabulary. Anything outside it is a malformed upload.
    if gender not in ("m", "f") or age not in AGE_BANDS or reason not in REASONS:
        return None

    return {
        "uuid": uuid,
        "timestamp": timestamp,
        "version": version,
        "gender": gender,
        "age": age,
        "reason": reason,
    }


def show_distribution(title, counter, total, vocabulary=None):
    """Print a count table. Used for every categorical field, so the report's
    tables and this output always have the same shape."""
    print(f"\n{title}")
    print(f"  {'code':<6}{'meaning':<22}{'n':>6}{'%':>8}")
    for code, n in counter.most_common():
        meaning = vocabulary.get(code, "?") if vocabulary else ""
        print(f"  {code:<6}{meaning:<22}{n:>6}{100 * n / total:>7.1f}%")
    print(f"  {'':<6}{'TOTAL':<22}{total:>6}")


def main(data_dir):
    # -----------------------------------------------------------------------
    # Q1 + Q4 -- read every raw filename and parse it.
    # We use the RAW buckets, not the cleaned subset, because the cleaned
    # subset dropped four of the nine reason classes and resampled everything
    # to 8 kHz. Starting from raw keeps that decision ours to make and to
    # justify, rather than inheriting someone else's.
    # -----------------------------------------------------------------------
    clips = []
    malformed = []

    for bucket in RAW_BUCKETS:
        bucket_path = os.path.join(data_dir, bucket)
        for name in sorted(os.listdir(bucket_path)):
            if name.startswith("."):
                continue
            meta = parse_filename(name)
            if meta is None:
                malformed.append((bucket, name))
                continue
            meta["bucket"] = "android" if "android" in bucket else "ios"
            meta["path"] = os.path.join(bucket_path, name)
            clips.append(meta)

    print("=" * 70)
    print("Q1  HOW MUCH DATA IS THERE?")
    print("=" * 70)
    print(f"  clips with a well-formed name : {len(clips)}")
    print(f"  clips with a malformed name   : {len(malformed)}")
    for bucket, name in malformed:
        print(f"      [{bucket}] {name}")
    print()
    print("  Malformed names are kept in this report rather than silently")
    print("  dropped. They are the first evidence that this is user-uploaded,")
    print("  unchecked data -- which is exactly why it was chosen.")

    by_bucket = collections.Counter(c["bucket"] for c in clips)
    print(f"\n  by recording platform: {dict(by_bucket)}")
    print("  Platform matters: Android uploads are .3gp (AMR) and iOS are .caf.")
    print("  Different codecs and microphones = a potential distribution shift,")
    print("  and a confound if one platform's users skew to one label.")

    # -----------------------------------------------------------------------
    # Q2 -- label distributions, for all three candidate target variables.
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Q2  HOW ARE THE LABELS DISTRIBUTED?")
    print("=" * 70)

    n = len(clips)
    show_distribution("REASON  (self-reported by the parent -- a guess)",
                      collections.Counter(c["reason"] for c in clips), n, REASONS)
    show_distribution("AGE BAND  (self-reported, but a fact the parent knows)",
                      collections.Counter(c["age"] for c in clips), n, AGE_BANDS)
    show_distribution("GENDER  (a fact; expected to be acoustically unlearnable in infants)",
                      collections.Counter(c["gender"] for c in clips), n,
                      {"m": "male", "f": "female"})

    # The majority-class share is the number that kills accuracy as a metric.
    for field, vocab in (("reason", REASONS), ("age", AGE_BANDS)):
        counts = collections.Counter(c[field] for c in clips)
        top_code, top_n = counts.most_common(1)[0]
        print(f"\n  majority-class baseline for '{field}': predict "
              f"'{vocab[top_code]}' every time -> {100 * top_n / n:.1f}% accuracy")
    print("\n  This is why the project reports macro-F1 and balanced accuracy.")
    print("  A model can score 65.8% on reason while having learned nothing.")

    # -----------------------------------------------------------------------
    # Q3 -- the leakage question. This is the most important block in the file.
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Q3  DO CLIPS REPEAT PER CONTRIBUTOR?  (the leakage question)")
    print("=" * 70)

    clips_per_uuid = collections.Counter(c["uuid"] for c in clips)
    repeated = [u for u, k in clips_per_uuid.items() if k > 1]

    print(f"  unique app instances (~ unique babies) : {len(clips_per_uuid)}")
    print(f"  instances contributing >1 clip         : {len(repeated)}")
    print(f"  max clips from a single instance       : {max(clips_per_uuid.values())}")
    print(f"  mean clips per instance                : "
          f"{statistics.mean(clips_per_uuid.values()):.2f}")

    reasons_per_uuid = collections.defaultdict(set)
    for c in clips:
        reasons_per_uuid[c["uuid"]].add(c["reason"])
    multi_reason = sum(1 for v in reasons_per_uuid.values() if len(v) > 1)
    print(f"  instances with >1 distinct reason label: {multi_reason}")

    share = 100 * sum(clips_per_uuid[u] for u in repeated) / n
    print(f"\n  => {share:.1f}% of all clips come from an instance that also")
    print("     contributed at least one other clip.")
    print()
    print("  WHY THIS DECIDES THE SPLIT:")
    print("  A random train/test split puts clips of the SAME baby, recorded on")
    print("  the SAME phone, minutes apart, on both sides of the split. A model")
    print("  can then score well by recognising the baby and the room, not by")
    print("  recognising anything about the cry. The split unit must therefore")
    print("  be the app-instance UUID, not the clip.")
    print("  We will report the random-split number anyway, as a control, to")
    print("  measure how large that inflation is.")

    # -----------------------------------------------------------------------
    # Q1 continued -- audio duration. Read from the cleaned WAVs because the
    # standard library can decode WAV but not AMR (.3gp) or CAF (.caf).
    # Converting the raw files needs ffmpeg and happens in a later step; this
    # gives us an order-of-magnitude answer now, for free.
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Q1b HOW MUCH AUDIO, IN MINUTES?  (measured on the cleaned WAV subset)")
    print("=" * 70)

    durations = []
    rates = set()
    cleaned_root = os.path.join(data_dir, CLEANED_DIR)
    for class_name in sorted(os.listdir(cleaned_root)):
        class_path = os.path.join(cleaned_root, class_name)
        if not os.path.isdir(class_path):
            continue
        files = [f for f in os.listdir(class_path) if f.endswith(".wav")]
        print(f"  {class_name:<14}{len(files):>5} clips")
        for f in files:
            with wave.open(os.path.join(class_path, f)) as w:
                durations.append(w.getnframes() / w.getframerate())
                rates.add(w.getframerate())

    print(f"\n  clips            : {len(durations)}")
    print(f"  sample rate(s)   : {sorted(rates)} Hz")
    print(f"  duration seconds : min {min(durations):.1f} / "
          f"median {statistics.median(durations):.1f} / max {max(durations):.1f}")
    print(f"  TOTAL AUDIO      : {sum(durations) / 60:.1f} minutes")
    print()
    print("  52 minutes is very little. Two consequences we must live with:")
    print("   1. A single train/test split would be too noisy to conclude")
    print("      anything, so the evaluation uses GROUPED k-fold instead.")
    print("   2. Fine-tuning a large pretrained encoder on this will overfit")
    print("      almost immediately -- which makes 'frozen vs fine-tuned' a")
    print("      real experiment rather than a formality.")
    print()
    print("  Note the sample rate: 8 kHz. Pretrained audio encoders expect")
    print("  16 kHz. That is a decision we have to make and justify later;")
    print("  see DECISIONS.md, D6.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
