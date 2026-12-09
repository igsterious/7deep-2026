"""
01_convert_audio.py -- decode the raw uploads and build the manifest.

WHAT IT DOES, AND WHY IN THIS ORDER
-----------------------------------
Step 1  MEASURE every raw file with ffprobe, convert nothing.
        Decision D9 (sample rate) is still open, and it cannot be decided
        without knowing what the native rates actually are. Measuring first
        means the decision is made on evidence, and the measurement itself
        goes in the report.

Step 2  CONVERT to 16 kHz mono WAV.
        16 kHz because every pretrained audio encoder we might use for model B
        (AST, wav2vec2, BEATs) was trained at 16 kHz. Mono because the source
        is phone-microphone audio and any second channel is duplicated.
        NOTE: if step 1 shows the native rate is 8 kHz, upsampling does NOT
        recover the missing 4-8 kHz band -- it only makes the tensor the right
        shape. That limitation is real and goes in the report; see D9.

Step 3  WRITE ONE MANIFEST CSV.
        Every downstream script reads this single table and never walks the
        filesystem again. One place where a clip's label, group and path are
        defined means they cannot drift apart between scripts -- which is the
        most common way a leakage control quietly stops controlling anything.

WHY ffmpeg
    The raw uploads are AMR inside 3GP (Android) and Apple Core Audio (iOS).
    Neither is readable by the Python standard library, by soundfile, or by
    torchaudio without a backend. ffmpeg reads both and is preinstalled in
    Colab. This script is therefore expected to run in Colab (decision D12).

USAGE
    python -I scripts/01_convert_audio.py data data/wav16k results/01_manifest.csv

    arg1  directory holding the two raw upload buckets
    arg2  output directory for converted WAVs (created if missing)
    arg3  output path for the manifest CSV
"""

import csv
import json
import os
import shutil
import subprocess
import sys

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1

RAW_BUCKETS = {
    "android": "donateacry-android-upload-bucket",
    "ios": "donateacry-ios-upload-bucket",
}

AGE_BANDS = {"04", "48", "26", "72", "22"}
REASONS = {"hu", "bu", "bp", "dc", "ti", "lo", "ch", "sc", "dk"}


def parse_filename(name):
    """Metadata encoded in the filename, or None if malformed.

    Schema (corpus README):
        <uuid: 5 dash-parts>-<timestamp>-<version>-<gender>-<age>-<reason>.<ext>

    Malformed names are data, not bugs -- this corpus is user-uploaded and
    unchecked -- so we return None and count them rather than raising. See D8.
    """
    parts = name.rsplit(".", 1)[0].split("-")
    if len(parts) != 10:
        return None
    gender, age, reason = parts[7], parts[8], parts[9]
    if gender not in ("m", "f") or age not in AGE_BANDS or reason not in REASONS:
        return None
    return {
        "uuid": "-".join(parts[0:5]),   # the GROUP for every split -- see D6
        "timestamp": parts[5],
        "app_version": parts[6],
        "gender": gender,
        "age": age,
        "reason": reason,
    }


def probe(path):
    """Native sample rate, channel count and duration of one file, via ffprobe.

    Returns None if ffprobe cannot read the file. A file ffprobe rejects is a
    corrupt upload: we count it and move on rather than letting one bad clip
    stop the run.
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels,duration,codec_name",
         "-of", "json", path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        return None
    s = streams[0]
    return {
        "codec": s.get("codec_name", "?"),
        "native_sample_rate": int(s.get("sample_rate", 0)),
        "native_channels": int(s.get("channels", 0)),
        "duration_s": float(s.get("duration", 0.0)),
    }


def convert(src_path, dst_path):
    """Decode to 16 kHz mono 16-bit WAV. Returns True on success.

    -y            overwrite, so the script is safe to re-run
    -ac 1         mix down to mono
    -ar 16000     resample
    -sample_fmt   16-bit PCM, which is what torchaudio and soundfile expect
    """
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", src_path,
         "-ac", str(TARGET_CHANNELS), "-ar", str(TARGET_SAMPLE_RATE),
         "-sample_fmt", "s16", dst_path],
        capture_output=True, text=True,
    )
    return result.returncode == 0 and os.path.exists(dst_path)


def main(data_dir, out_dir, manifest_path):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        sys.exit("ffmpeg/ffprobe not found. This script is meant to run in "
                 "Colab, where both are preinstalled (decision D12).")

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)

    rows = []
    malformed = []
    unreadable = []
    failed_conversion = []

    for platform, bucket in RAW_BUCKETS.items():
        bucket_path = os.path.join(data_dir, bucket)
        for name in sorted(os.listdir(bucket_path)):
            if name.startswith("."):
                continue

            meta = parse_filename(name)
            if meta is None:
                malformed.append(name)
                continue

            src = os.path.join(bucket_path, name)
            measured = probe(src)
            if measured is None:
                unreadable.append(name)
                continue

            # Keep the original stem as the new filename: the filename IS the
            # metadata, and preserving it means any row of the manifest can be
            # traced back to the exact upload it came from.
            dst_name = name.rsplit(".", 1)[0] + ".wav"
            dst = os.path.join(out_dir, dst_name)

            if not convert(src, dst):
                failed_conversion.append(name)
                continue

            meta.update(measured)
            meta["platform"] = platform
            meta["source_file"] = name
            meta["wav_path"] = os.path.join(out_dir, dst_name).replace("\\", "/")
            rows.append(meta)

    # -- manifest ----------------------------------------------------------
    fields = ["wav_path", "source_file", "platform", "uuid", "timestamp",
              "app_version", "gender", "age", "reason",
              "codec", "native_sample_rate", "native_channels", "duration_s"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # -- report ------------------------------------------------------------
    # Printed to stdout AND committed, because requirement 10 asks for the
    # reproduction path and these counts are the first thing an examiner
    # recomputes.
    import collections
    print("=" * 68)
    print("CONVERSION REPORT")
    print("=" * 68)
    print(f"  converted successfully : {len(rows)}")
    print(f"  malformed filename     : {len(malformed)}")
    print(f"  unreadable by ffprobe  : {len(unreadable)}")
    print(f"  conversion failed      : {len(failed_conversion)}")
    for label, items in (("malformed", malformed),
                         ("unreadable", unreadable),
                         ("failed", failed_conversion)):
        for name in items:
            print(f"      [{label}] {name}")

    print("\n" + "=" * 68)
    print("D9 EVIDENCE -- native audio properties BEFORE conversion")
    print("=" * 68)
    for field in ("codec", "native_sample_rate", "native_channels"):
        counts = collections.Counter(r[field] for r in rows)
        print(f"  {field:<22}{dict(counts.most_common())}")

    by_platform_rate = collections.Counter(
        (r["platform"], r["native_sample_rate"]) for r in rows)
    print(f"  platform x rate       {dict(by_platform_rate)}")

    durations = [r["duration_s"] for r in rows]
    durations.sort()
    print(f"\n  duration s: min {durations[0]:.1f} / "
          f"median {durations[len(durations) // 2]:.1f} / max {durations[-1]:.1f}")
    print(f"  TOTAL AUDIO: {sum(durations) / 60:.1f} minutes")

    print(f"\n  manifest written: {manifest_path}  ({len(rows)} rows)")
    print("  Every downstream script reads this file and nothing else.")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
