"""
06a_embed_ast.py -- run the frozen AST encoder once over every clip.

WHAT THIS IS  (first half of requirement 5)
-------------------------------------------
AST (Audio Spectrogram Transformer, `MIT/ast-finetuned-audioset-10-10-0.4593`,
86.2 M parameters) is a transformer trained on AudioSet: ~2 M ten-second
YouTube clips labelled with 527 sound events. One of those 527 classes is
"Baby cry, infant cry".

This script loads that network, freezes it, pushes all 1,122 clips through it
once, and stores one 768-dimensional vector per clip. Nothing is trained here.
The vectors go to a cache file; `06_model_b.py` trains a small head on them.

WHY AST AND NOT A SPEECH ENCODER
--------------------------------
The alternative was wav2vec2 (960 h of adult read speech). Its features are
tuned to phonetics -- which phoneme is being pronounced -- and an infant cry
has no phonemes. AST was trained to answer "what event is making this sound",
and its label set proves it was trained on infant crying specifically. So if
the *reason* for a cry is recoverable from sound at all, a representation good
enough to spot crying in a YouTube soundtrack is the reasonable place to look
for it. That is the claim model B tests, and a negative result from AST is
worth more than a negative result from an encoder that had never heard a baby.

WHY FROZEN, AND WHY `pooler_output`
-----------------------------------
* **Frozen.** 86.2 M parameters fine-tuned on ~740 training clips would
  memorise them; the honest way to ask what the pretrained representation
  already contains is to leave it untouched and train a linear probe on top.
  That is also the standard protocol in the transfer-learning literature, so
  the number is comparable to how other people report it.
* **`pooler_output`.** AST's own AudioSet classifier reads exactly this vector:
  the mean of the CLS and distillation tokens after the final layer norm. By
  taking it, we read the representation at the point the pretrained task read
  it, rather than inventing our own pooling over the 1,214 patch tokens.

TWO HONEST MISMATCHES, STATED HERE SO THEY ARE NOT DISCOVERED LATER
-------------------------------------------------------------------
1. **Band.** Every clip was forced through a 4 kHz band limit (D14) because the
   native sample rate identified the recording platform and the platform
   predicts the label (p = 1.8e-07). AST was pretrained on full-band 16 kHz
   audio, so the mel bins above 4 kHz now carry only the resampler's floor.
   We kept the leakage control and accepted the mismatch; the opposite choice
   would have let model B score on a platform fingerprint.
2. **Length.** AST expects 10.24 s (1,024 frames); our clips are ~7 s. `--fill
   pad` lets AST's own feature extractor zero-pad, which is what it saw during
   pretraining on short AudioSet clips. `--fill tile` repeats the clip instead,
   which is what model A does. Both are provided because the difference is a
   cheap, honest experiment rather than a thing to guess about.

The number this script prints as throughput is the *real* inference cost of
model B: the head is free, the encoder is not.

USAGE
    python -I scripts/06a_embed_ast.py results/01_manifest_kept.csv \\
        cache/ast_pad.npz --fill pad
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import ASTFeatureExtractor, ASTModel

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
TARGET_SECONDS = 10.24          # AST's input length: 1,024 frames at a 10 ms hop
SAMPLE_RATE = 16000


def load_clip(path, fill):
    """One clip as float32 mono at 16 kHz, prepared to AST's input length."""
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if rate != SAMPLE_RATE:
        raise AssertionError(f"{path}: {rate} Hz, expected {SAMPLE_RATE}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    want = int(TARGET_SECONDS * SAMPLE_RATE)
    if fill == "tile" and 0 < audio.size < want:
        repeats = int(np.ceil(want / audio.size))
        audio = np.tile(audio, repeats)
    # Truncation to `want` is left to the feature extractor in `pad` mode; in
    # `tile` mode we cut here so the repetition is exact.
    return audio[:want] if fill == "tile" else audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest_path")
    parser.add_argument("out_path", help="cache/ast_<fill>.npz")
    parser.add_argument("--fill", choices=("pad", "tile"), default="pad",
                        help="how clips shorter than 10.24 s reach that length")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--report-dir", default="results",
                        help="where the report goes; cache/ is not committed")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after N clips -- for measuring throughput on "
                             "an idle GPU, not for producing a usable cache")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--device", default=None, help="cuda / cpu / auto")
    args = parser.parse_args()

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    # Requirement 9 asks for the hardware, and "cuda" is not an answer: the
    # same script runs at 1.7 clips/s on a T550 and 26.5 on an L4.
    hardware = (torch.cuda.get_device_name(0) if device.type == "cuda"
                else "CPU")
    frame = pd.read_csv(args.manifest_path)
    if args.limit:
        frame = frame.iloc[:args.limit].reset_index(drop=True)

    print("=" * 70)
    print("MODEL B, STEP 1 -- frozen AST embeddings")
    print("=" * 70)
    print(f"  encoder   : {args.model_name}")
    print(f"  device    : {device} ({hardware})")
    print(f"  clips     : {len(frame)}   fill: {args.fill}   batch {args.batch_size}")

    extractor = ASTFeatureExtractor.from_pretrained(args.model_name)
    encoder = ASTModel.from_pretrained(args.model_name).to(device).eval()
    for parameter in encoder.parameters():       # frozen, and said out loud
        parameter.requires_grad_(False)
    n_frozen = sum(p.numel() for p in encoder.parameters())
    print(f"  frozen    : {n_frozen:,} parameters, none of them trained here")

    embeddings = np.zeros((len(frame), encoder.config.hidden_size), dtype=np.float32)
    started = time.perf_counter()
    for start in range(0, len(frame), args.batch_size):
        paths = frame["wav_path"].iloc[start:start + args.batch_size].tolist()
        batch = [load_clip(p, args.fill) for p in paths]
        inputs = extractor(batch, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            out = encoder(inputs["input_values"].to(device))
        embeddings[start:start + len(paths)] = out.pooler_output.float().cpu().numpy()
        if start % (args.batch_size * 20) == 0:
            done = start + len(paths)
            rate = done / (time.perf_counter() - started)
            print(f"    {done:>5}/{len(frame)}  {rate:.1f} clips/s")
    seconds = time.perf_counter() - started

    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    np.savez_compressed(
        args.out_path,
        embedding=embeddings,
        # .astype("U"): a pandas string column becomes dtype=object, and an
        # object array can only be read back with allow_pickle=True. Step 3
        # stores the same column the same way.
        wav_path=frame["wav_path"].to_numpy().astype("U"),
    )

    report = [
        f"encoder              : {args.model_name}",
        f"frozen parameters    : {n_frozen}",
        f"embedding            : {embeddings.shape} float32 (AST pooler_output)",
        f"fill mode            : {args.fill}",
        f"device               : {device}",
        f"hardware             : {hardware}",
        f"total seconds        : {seconds:.1f}",
        f"throughput           : {len(frame) / seconds:.1f} clips/s"
        "   <- the real inference cost of model B",
        f"written              : {args.out_path} "
        f"({os.path.getsize(args.out_path) / 1e6:.1f} MB)",
    ]
    print()
    print("\n".join(report))
    os.makedirs(args.report_dir, exist_ok=True)
    suffix = f"_first{args.limit}" if args.limit else ""
    report_path = os.path.join(
        args.report_dir, f"06a_embed_ast_{args.fill}{suffix}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"written              : {report_path}")


if __name__ == "__main__":
    raise SystemExit(main())
