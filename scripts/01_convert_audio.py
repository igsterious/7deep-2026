"""
01_convert_audio.py -- decode the raw uploads and build the manifest.

WHAT IT DOES, AND WHY IN THIS ORDER
-----------------------------------
Step 1  MEASURE every raw file, convert nothing (`--measure-only`).
        Decision D9 (sample rate) cannot be made without knowing the native
        rates. Measuring first means the decision is made on evidence, and the
        measurement itself goes in the report.

Step 2  CONVERT to a single common format.
        Two things happen here, and they are separate decisions:

          a) BAND LIMIT to --band-limit-hz (default 4000 Hz).
             Android uploads are AMR-NB at 8 kHz; iOS uploads are 16 kHz.
             An 8 kHz recording carries no information above 4 kHz, so a model
             given 16 kHz audio can tell the two platforms apart from the empty
             upper band alone -- and platform is not the label. Forcing every
             clip through 8 kHz removes that channel. See D14.

          b) RESAMPLE to --target-rate (default 16000 Hz).
             Every pretrained audio encoder considered for model B (AST,
             wav2vec2, BEATs) expects 16 kHz. Upsampling does not create
             information: after (a) the usable band is 4 kHz on every clip,
             whatever the output rate says. The rate makes the tensor the
             shape the encoder wants; it does not make the audio better.

Step 3  WRITE ONE MANIFEST CSV.
        Every downstream script reads this single table and never walks the
        filesystem again. One place where a clip's label, group and path are
        defined means they cannot drift apart between scripts -- which is the
        most common way a leakage control quietly stops controlling anything.

WHY PyAV AND NOT THE ffmpeg BINARY  (D14)
        The raw uploads are AMR inside 3GP (Android) and Apple Core Audio
        (iOS). Neither is readable by the standard library, soundfile, or
        torchaudio without a backend. PyAV *is* ffmpeg -- the same libraries,
        called through Python instead of a subprocess -- so one code path
        produces identical audio on Windows (no system ffmpeg) and in Colab.
        Two backends would have meant two sets of numbers to defend.

USAGE
    python -I scripts/01_convert_audio.py data data/wav16k results/01_manifest.csv
    python -I scripts/01_convert_audio.py data data/wav16k results/01_manifest.csv --measure-only

    arg1  directory holding the two raw upload buckets
    arg2  output directory for converted WAVs (created if missing)
    arg3  output path for the manifest CSV
    --measure-only      probe every file, write nothing
    --target-rate N     output sample rate        (default 16000)
    --band-limit-hz N   usable band after (a)     (default 4000, i.e. 8 kHz)
"""

import argparse
import collections
import csv
import os
import sys
import time

import av
import numpy as np
import soundfile as sf
from av.audio.resampler import AudioResampler
from scipy.signal import resample_poly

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
    """Native codec, sample rate, channels and duration of one file.

    Reads the container header only -- no decoding -- so the measure pass over
    1,128 files takes seconds. Returns None if the file cannot be opened at
    all: a file PyAV rejects is a corrupt upload, which we count and move on
    from rather than letting one bad clip stop the run.
    """
    try:
        with av.open(path) as container:
            stream = container.streams.audio[0]
            codec = stream.codec_context
            channels = getattr(codec, "channels", None)
            if channels is None:                      # PyAV >= 14 drops .channels
                channels = codec.layout.nb_channels
            duration = (float(stream.duration * stream.time_base)
                        if stream.duration else 0.0)
            return {
                "codec": codec.name,
                "native_sample_rate": int(codec.sample_rate),
                "native_channels": int(channels),
                "duration_s": round(duration, 3),
            }
    except Exception:
        return None


def decode_mono(path, rate):
    """Decode a whole file to mono int16 at `rate`. Returns a 1-D array.

    The resampler is ffmpeg's own: it applies the anti-alias filter that makes
    downsampling correct. Frames are decoded in sequence and concatenated; the
    final resample(None) flushes whatever the resampler still holds, which is
    how the last few milliseconds of every clip survive.
    """
    chunks = []
    resampler = AudioResampler(format="s16", layout="mono", rate=rate)
    with av.open(path) as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray())
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks, axis=1).reshape(-1)   # (1, n) -> (n,)


def convert(src_path, dst_path, target_rate, band_limit_hz):
    """Decode -> band limit -> target rate -> 16-bit mono WAV.

    The band limit is applied by *actually passing the signal through*
    2 * band_limit_hz: decode at that rate (ffmpeg low-passes on the way down),
    then rational-resample up to target_rate. An iOS clip therefore loses the
    4-8 kHz band it had, and an Android clip, which never had it, is unchanged.
    Both then look the same to the model. See D14.

    Returns the number of samples written, or None on failure.
    """
    band_rate = 2 * band_limit_hz
    audio = decode_mono(src_path, band_rate)
    if audio.size == 0:
        return None

    if target_rate != band_rate:
        # float32 for the filter, back to int16 for storage
        up, down = _ratio(target_rate, band_rate)
        resampled = resample_poly(audio.astype(np.float32), up, down)
        audio = np.clip(resampled, -32768, 32767).astype(np.int16)

    sf.write(dst_path, audio, target_rate, subtype="PCM_16")
    return int(audio.size)


def _ratio(a, b):
    """a/b as the smallest integer pair, e.g. (16000, 8000) -> (2, 1)."""
    from math import gcd
    g = gcd(a, b)
    return a // g, b // g


def main():
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("data_dir")
    parser.add_argument("out_dir")
    parser.add_argument("manifest_path")
    parser.add_argument("--measure-only", action="store_true")
    parser.add_argument("--target-rate", type=int, default=16000)
    parser.add_argument("--band-limit-hz", type=int, default=4000)
    args = parser.parse_args()

    if not args.measure_only:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(os.path.dirname(args.manifest_path) or ".", exist_ok=True)

    rows, malformed, unreadable, failed = [], [], [], []
    started = time.perf_counter()

    for platform, bucket in RAW_BUCKETS.items():
        bucket_path = os.path.join(args.data_dir, bucket)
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

            meta.update(measured)
            meta["platform"] = platform
            meta["source_file"] = name

            if args.measure_only:
                rows.append(meta)
                continue

            # The original stem becomes the new filename: the filename IS the
            # metadata, so every manifest row traces back to its exact upload.
            dst_name = name.rsplit(".", 1)[0] + ".wav"
            dst = os.path.join(args.out_dir, dst_name)
            n_samples = convert(src, dst, args.target_rate, args.band_limit_hz)
            if n_samples is None:
                failed.append(name)
                continue

            meta["wav_path"] = os.path.join(args.out_dir, dst_name).replace("\\", "/")
            meta["out_sample_rate"] = args.target_rate
            meta["band_limit_hz"] = args.band_limit_hz
            meta["out_duration_s"] = round(n_samples / args.target_rate, 3)
            rows.append(meta)

            # Progress, flushed. Without this the script is silent for its whole
            # run, and a slow filesystem is indistinguishable from a hang -- which
            # cost an hour of guessing on Colab, where the output is also piped.
            if len(rows) % 50 == 0:
                done = len(rows)
                rate = done / max(time.perf_counter() - started, 1e-9)
                print(f"    {done:>5} converted  {rate:>5.1f} clips/s", flush=True)

    # -- manifest ----------------------------------------------------------
    if not args.measure_only:
        fields = ["wav_path", "source_file", "platform", "uuid", "timestamp",
                  "app_version", "gender", "age", "reason",
                  "codec", "native_sample_rate", "native_channels", "duration_s",
                  "out_sample_rate", "band_limit_hz", "out_duration_s"]
        with open(args.manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    # -- report ------------------------------------------------------------
    # Printed to stdout AND committed, because requirement 10 asks for the
    # reproduction path and these counts are the first thing an examiner
    # recomputes.
    mode = "MEASURE ONLY" if args.measure_only else "CONVERSION"
    print("=" * 68)
    print(f"{mode} REPORT")
    print("=" * 68)
    print(f"  files read             : {len(rows)}")
    print(f"  malformed filename     : {len(malformed)}")
    print(f"  unreadable by PyAV     : {len(unreadable)}")
    print(f"  conversion failed      : {len(failed)}")
    for label, items in (("malformed", malformed),
                         ("unreadable", unreadable),
                         ("failed", failed)):
        for name in items:
            print(f"      [{label}] {name}")

    print("\n" + "=" * 68)
    print("D9 / D14 EVIDENCE -- native audio properties BEFORE conversion")
    print("=" * 68)
    for field in ("codec", "native_sample_rate", "native_channels"):
        counts = collections.Counter(r[field] for r in rows)
        print(f"  {field:<22}{dict(counts.most_common())}")

    print("\n  platform x native rate x codec")
    combos = collections.Counter(
        (r["platform"], r["native_sample_rate"], r["codec"]) for r in rows)
    for (platform, rate, codec), n in sorted(combos.items(), key=lambda kv: -kv[1]):
        print(f"      {platform:<8} {rate:>6} Hz  {codec:<14} {n:>5}")

    # Does native rate predict the label? If it does, rate is a confound.
    print("\n  native rate x reason label (counts)")
    rates = sorted({r["native_sample_rate"] for r in rows})
    reasons = sorted({r["reason"] for r in rows})
    print("      reason  " + "".join(f"{r:>9}" for r in rates))
    for reason in reasons:
        line = f"      {reason:<8}"
        for rate in rates:
            line += f"{sum(1 for r in rows if r['reason'] == reason and r['native_sample_rate'] == rate):>9}"
        print(line)

    durations = sorted(r["duration_s"] for r in rows)
    if durations:
        print(f"\n  native duration s: min {durations[0]:.1f} / "
              f"median {durations[len(durations) // 2]:.1f} / max {durations[-1]:.1f}")
        print(f"  TOTAL AUDIO: {sum(durations) / 60:.1f} minutes")

    if args.measure_only:
        print("\n  Nothing written (--measure-only).")
    else:
        print(f"\n  WAVs written to : {args.out_dir}")
        print(f"  manifest written: {args.manifest_path}  ({len(rows)} rows)")
        print(f"  output format   : {args.target_rate} Hz mono PCM_16, "
              f"band limited to {args.band_limit_hz} Hz")
        print("  Every downstream script reads the manifest and nothing else.")


if __name__ == "__main__":
    sys.exit(main())
