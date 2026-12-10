"""
03_features.py -- compute every feature once and cache it.

WHY CACHE
---------
1,122 clips is 128 minutes of audio. Recomputing spectrograms inside the
training loop would make every experiment wait on the same arithmetic, and
hyperparameter search and 5 seeds x 5 folds would spend most of their time in
the feature extractor. Computed once, the whole corpus fits in about 110 MB and
every later run starts instantly. It also removes a silent risk: two scripts
computing "the same" features slightly differently.

WHAT IS CACHED
--------------
log_mel   (N, 64, 751) float16
          64 mel bands, 25 ms window, 10 ms hop, padded to 7.5 s.
          This is the input to model A, and the padded length is deliberate:
          the full clip is kept so the training loop can take a RANDOM 5 s crop
          as augmentation while evaluation always takes the CENTRE crop. If a
          fixed crop were baked in here, that augmentation would be impossible.
          float16 halves the cache with no measurable effect: the values are
          log-magnitudes spanning ~10 orders, far inside float16's range.

n_frames  (N,) int32
          Real length of each clip in frames, so padding is never mistaken for
          audio. A model that trains on zero-padding learns the padding.

mfcc_stats (N, 80) float32
          20 MFCCs and their first differences, each summarised by mean and
          standard deviation over time. This is the feature for the classical
          baseline (requirement 3): the standard pre-deep-learning
          representation for this task, so beating it has to mean something.

WHY 64 MELS AND A 4 kHz CEILING
-------------------------------
The mel filterbank stops at 4000 Hz because step 01 band limited every clip to
4 kHz (D14): there is nothing above it but resampling artefacts, and filters
placed over an empty band would hand the model the platform fingerprint the
band limit exists to remove.

USAGE
    python -I scripts/03_features.py results/01_manifest_kept.csv cache/features.npz
"""

import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio.transforms as T

SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 400          # 25 ms
HOP = 160            # 10 ms
F_MIN, F_MAX = 20, 4000      # the band that survives step 01 (D14)
STORE_SECONDS = 7.5          # longest clip is 7.28 s
STORE_FRAMES = int(STORE_SECONDS * SAMPLE_RATE / HOP) + 1
N_MFCC = 20


def load_wav(path):
    """One clip as float32 mono at SAMPLE_RATE. Raises if the rate is wrong.

    The rate is asserted rather than resampled: step 01 already produced a
    single rate, so a mismatch here means the cache and the manifest disagree,
    and silently resampling would hide that.
    """
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: {rate} Hz, expected {SAMPLE_RATE}")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio


def main(manifest_path, cache_path):
    import pandas as pd

    frame = pd.read_csv(manifest_path)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)

    mel = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT,
                           hop_length=HOP, n_mels=N_MELS,
                           f_min=F_MIN, f_max=F_MAX, power=2.0)
    to_db = T.AmplitudeToDB(stype="power", top_db=80.0)
    mfcc = T.MFCC(sample_rate=SAMPLE_RATE, n_mfcc=N_MFCC,
                  melkwargs={"n_fft": N_FFT, "hop_length": HOP,
                             "n_mels": N_MELS, "f_min": F_MIN, "f_max": F_MAX})
    deltas = T.ComputeDeltas()

    n = len(frame)
    log_mel = np.zeros((n, N_MELS, STORE_FRAMES), dtype=np.float16)
    n_frames = np.zeros(n, dtype=np.int32)
    mfcc_stats = np.zeros((n, 4 * N_MFCC), dtype=np.float32)

    started = time.perf_counter()
    for i, path in enumerate(frame.wav_path):
        audio = torch.from_numpy(load_wav(path))

        spec = to_db(mel(audio))                     # (64, frames)
        frames = min(spec.shape[1], STORE_FRAMES)
        log_mel[i, :, :frames] = spec[:, :frames].numpy().astype(np.float16)
        n_frames[i] = frames

        coeffs = mfcc(audio)                         # (20, frames)
        d = deltas(coeffs)
        mfcc_stats[i] = np.concatenate([
            coeffs.mean(dim=1).numpy(), coeffs.std(dim=1).numpy(),
            d.mean(dim=1).numpy(), d.std(dim=1).numpy(),
        ])

        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{n} clips")
    elapsed = time.perf_counter() - started

    np.savez_compressed(cache_path, log_mel=log_mel, n_frames=n_frames,
                        mfcc_stats=mfcc_stats,
                        wav_path=frame.wav_path.to_numpy().astype("U"))

    size_mb = os.path.getsize(cache_path) / 1e6
    print("=" * 68)
    print("FEATURE CACHE")
    print("=" * 68)
    print(f"  clips                 : {n}")
    print(f"  log_mel               : {log_mel.shape} {log_mel.dtype}")
    print(f"  real frames           : min {n_frames.min()} / "
          f"median {int(np.median(n_frames))} / max {n_frames.max()}")
    print(f"  mfcc_stats            : {mfcc_stats.shape} {mfcc_stats.dtype}")
    print(f"  mel band              : {F_MIN}-{F_MAX} Hz, {N_MELS} bands")
    print(f"  extraction time       : {elapsed:.1f} s "
          f"({1000 * elapsed / n:.1f} ms per clip, CPU)")
    print(f"  cache file            : {cache_path}  ({size_mb:.1f} MB)")
    print("  Row order is the manifest's row order -- the cache carries")
    print("  wav_path so that assumption can be asserted, not trusted.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
