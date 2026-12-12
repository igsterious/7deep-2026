"""
05_model_a.py -- model A: own design, trained from random initialisation.

WHAT IT IS  (requirement 4, decides D10's A half)
-------------------------------------------------
A small convolutional network over log-mel spectrograms. Four conv blocks,
each halving time and frequency, then pooling over both axes and a linear
classifier. About 90k parameters.

WHY THIS SHAPE
--------------
* **Convolution over a spectrogram, not over the waveform.** A cry's
  information is in how energy is distributed across frequency and how that
  distribution changes over ~100 ms — exactly what a 2-D kernel on a
  time-frequency image sees. Learning the filterbank from the waveform instead
  would spend most of the 128 minutes of audio relearning the mel transform.
* **Four blocks, 16→32→64→64 channels.** Each block halves both axes, so the
  receptive field grows from 25 ms to roughly a second: short enough at the
  bottom to see one cry burst, long enough at the top to see its shape. The
  channel count stops at 64 because 1,122 clips cannot support more; depth here
  buys overfitting, not accuracy.
* **BatchNorm before the non-linearity, inside every block.** Per-clip input
  normalisation already removes recording gain; BatchNorm keeps the deeper
  activations in range so a single learning rate works for all four blocks.
* **Mean AND max pooling over the final map, concatenated.** Mean asks "how is
  this clip on average", max asks "is there a moment that looks like X". A cry
  is an event in a mostly-noisy recording, so the max half matters; keeping
  both costs 64 extra features.
* **Random 5 s crops at training, the centre 5 s at evaluation.** This is the
  augmentation (the clips are ~7 s, so a crop is a genuinely different view)
  and it is also what makes the batch a fixed shape. Short clips are filled by
  repeating their own audio, never by the cache's zero padding: 0 dB is the
  *top* of the decibel scale, so zero padding would be the loudest thing in the
  batch.
* **Per-clip standardisation, not corpus statistics.** Each crop is centred and
  scaled by its own mean and standard deviation. This cannot leak test
  statistics into training, and it removes phone loudness and microphone
  distance, which are properties of the uploader, not of the cry (D14's logic
  applied to amplitude).
* **Class-weighted cross-entropy.** The reported metric is macro-F1 (D7) and
  the corpus is 80 % "hungry", so weights are the inverse class frequency. The
  logistic-regression baseline used `class_weight="balanced"` for the same
  reason; if one were weighted and the other not, the comparison would measure
  the weighting.
* **A validation split taken from the training groups.** Early stopping needs a
  held-out set, and using the test fold for it would be the leak this whole
  project is about. Inside every outer fold, 15 % of the *training* app
  instances are held out to choose the epoch; the test fold is touched once.

USAGE
    python -I scripts/05_model_a.py results/01_manifest_kept.csv cache/features.npz results \\
        --tasks reason age gender --splits grouped random --seeds 0 1 2 --epochs 30
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

CROP_FRAMES = 501          # 5.0 s at a 10 ms hop
N_MELS = 64


# --------------------------------------------------------------------------
# 1  DATA
# --------------------------------------------------------------------------
class CryClips(Dataset):
    """Log-mel crops for one set of manifest rows.

    train=True  -> a random 5 s crop (augmentation)
    train=False -> the centre 5 s crop (deterministic, so evaluation is stable)
    """

    def __init__(self, log_mel, n_frames, labels, train, seed=0):
        self.log_mel = log_mel              # (N, 64, 751) float16, in RAM
        self.n_frames = n_frames
        self.labels = labels                # (N,) int64 class indices
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        real = int(self.n_frames[i])
        clip = self.log_mel[i, :, :real].astype(np.float32)   # real frames only

        if real < CROP_FRAMES:
            # Repeat the clip instead of padding: the cache's padding is 0,
            # and 0 dB is the loudest value on this scale, not silence.
            repeats = int(np.ceil(CROP_FRAMES / real))
            clip = np.tile(clip, (1, repeats))
            real = clip.shape[1]

        if self.train:
            start = int(self.rng.integers(0, real - CROP_FRAMES + 1))
        else:
            start = (real - CROP_FRAMES) // 2
        crop = clip[:, start:start + CROP_FRAMES]

        # per-clip standardisation -- see the module docstring
        crop = (crop - crop.mean()) / (crop.std() + 1e-5)
        return torch.from_numpy(crop).unsqueeze(0), int(self.labels[i])


# --------------------------------------------------------------------------
# 2  MODEL
# --------------------------------------------------------------------------
def conv_block(c_in, c_out):
    """3x3 convolution -> BatchNorm -> ReLU -> 2x2 max pool."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CryCNN(nn.Module):
    def __init__(self, n_classes, channels=(16, 32, 64, 64), dropout=0.3):
        super().__init__()
        blocks, c_in = [], 1
        for c_out in channels:
            blocks.append(conv_block(c_in, c_out))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        # mean and max over the whole (freq x time) map, concatenated
        self.head = nn.Linear(2 * c_in, n_classes)

    def forward(self, x):
        # x: (B, 1, 64, 501) -> (B, C, 4, 31) after four 2x2 pools
        h = self.features(x)
        mean = h.mean(dim=(2, 3))
        peak = h.amax(dim=(2, 3))
        return self.head(self.dropout(torch.cat([mean, peak], dim=1)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# 3  TRAIN AND EVALUATE
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device):
    """Class indices for a whole loader. model.eval() then back to train()."""
    model.eval()
    out = []
    for x, _ in loader:
        logits = model(x.to(device, non_blocking=True))
        out.append(logits.argmax(dim=1).cpu())
    model.train()
    return torch.cat(out).numpy()


DEFAULT_CHANNELS = (16, 32, 64, 64)


def train_one_fold(data, train_idx, val_idx, test_idx, n_classes, device,
                   seed, epochs, batch_size, lr, weight_decay, dropout,
                   history=None, channels=DEFAULT_CHANNELS):
    """Train on train_idx, choose the epoch on val_idx, score test_idx once.

    If `history` is a list, the training and validation score after every epoch
    is appended to it. That curve is the answer to "is the model broken or is
    the task hard": a model that fits the training data and not the held-out
    data is working correctly on an impossible task.
    """
    torch.manual_seed(seed)
    log_mel, n_frames, y = data

    # Each loader gets only its own rows. Passing the whole corpus and indexing
    # inside the Dataset is the classic way to leak: one wrong index and the
    # test clips are in training with nothing to show it.
    loaders = {
        "train": DataLoader(
            CryClips(log_mel[train_idx], n_frames[train_idx], y[train_idx],
                     train=True, seed=seed),
            batch_size=batch_size, shuffle=True, drop_last=False),
        "val": DataLoader(
            CryClips(log_mel[val_idx], n_frames[val_idx], y[val_idx],
                     train=False), batch_size=64, shuffle=False),
        "test": DataLoader(
            CryClips(log_mel[test_idx], n_frames[test_idx], y[test_idx],
                     train=False), batch_size=64, shuffle=False),
    }

    model = CryCNN(n_classes, channels=channels, dropout=dropout).to(device)

    # inverse-frequency class weights -- macro-F1 is the metric (D7)
    counts = np.bincount(y[train_idx], minlength=n_classes).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))

    optimiser = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    # NO EPOCH SELECTION. We train a fixed number of epochs and keep the last
    # model. Choosing the best-validation epoch looked careful but was measured
    # to be harmful: across 15 grouped runs, the validation score at the
    # selected epoch correlated -0.45 with that model's test score. The
    # validation set is 97-140 clips over 8 classes, so its peaks are noise,
    # and picking a peak is fitting that noise. The validation score is still
    # computed and reported -- it is a diagnostic, not a selector.
    started = time.perf_counter()

    for epoch in range(epochs):
        for x, target in loaders["train"]:
            x = x.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), target)
            loss.backward()
            optimiser.step()
        schedule.step()

        val_pred = predict(model, loaders["val"], device)
        val_f1 = common.scores(y[val_idx], val_pred)["macro_f1"]

        if history is not None:
            train_eval = DataLoader(
                CryClips(log_mel[train_idx], n_frames[train_idx], y[train_idx],
                         train=False), batch_size=64, shuffle=False)
            train_f1 = common.scores(
                y[train_idx], predict(model, train_eval, device))["macro_f1"]
            history.append({"epoch": epoch, "lr": lr,
                            "train_macro_f1": train_f1, "val_macro_f1": val_f1})
            print(f"      epoch {epoch:>3}  train {train_f1:.3f}  val {val_f1:.3f}")

    train_seconds = time.perf_counter() - started
    final_val_macro_f1 = val_f1                   # last epoch, not the best one

    inference_started = time.perf_counter()
    test_pred = predict(model, loaders["test"], device)
    inference_seconds = time.perf_counter() - inference_started

    return {
        "test_pred": test_pred,
        "test_true": y[test_idx],
        "final_val_macro_f1": final_val_macro_f1,
        "train_seconds": train_seconds,
        "inference_clips_per_s": len(test_idx) / max(inference_seconds, 1e-6),
        "n_parameters": count_parameters(model),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest_path")
    parser.add_argument("cache_path")
    parser.add_argument("fold_path", help="results/03b_folds.csv, committed")
    parser.add_argument("out_dir")
    parser.add_argument("--tasks", nargs="+", default=["reason"])
    parser.add_argument("--splits", nargs="+", default=["grouped"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--channels", type=int, nargs="+",
                        default=list(DEFAULT_CHANNELS),
                        help="channels per conv block; width is what the search "
                             "varies to answer 'was the model too small?'")
    parser.add_argument("--tag", default="05_model_a")
    parser.add_argument("--curve", action="store_true",
                        help="one fold, per-epoch curve, then exit")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = np.load(args.cache_path, allow_pickle=False)

    print("=" * 70)
    print("MODEL A -- small CNN over log-mel, random initialisation")
    print("=" * 70)
    print(f"  device        : {device} "
          f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  epochs        : {args.epochs}   batch {args.batch_size}   "
          f"lr {args.lr}   weight decay {args.weight_decay}   dropout {args.dropout}")
    print(f"  crop          : {CROP_FRAMES} frames = "
          f"{CROP_FRAMES * 160 / 16000:.1f} s   (random in training, centre at test)")
    print(f"  channels      : {tuple(args.channels)}")
    print(f"  seeds         : {args.seeds}")

    # --curve: one fold, one learning rate, the full per-epoch curve. This is
    # the diagnostic that decides the learning rate and the epoch budget, and
    # the figure that shows the model fits the training data.
    if args.curve:
        task, split = args.tasks[0], args.splits[0]
        frame = common.load_task(args.manifest_path, task)
        index = {p: i for i, p in enumerate(cache["wav_path"])}
        take = np.array([index[p] for p in frame.wav_path])
        labels = sorted(frame["y"].unique())
        y = frame["y"].map({l: i for i, l in enumerate(labels)}).to_numpy()
        data = (cache["log_mel"][take], cache["n_frames"][take], y)

        folds = common.load_frozen_folds(args.fold_path, frame, split)
        train_idx, val_idx, test_idx = folds[0]
        print(f"  curve: {task} / {split} / fold 0 / lr {args.lr}  "
              f"(train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)})")

        history = []
        train_one_fold(data, train_idx, val_idx, test_idx, len(labels), device,
                       args.seeds[0], args.epochs, args.batch_size, args.lr,
                       args.weight_decay, args.dropout, history=history,
                       channels=tuple(args.channels))
        out = os.path.join(args.out_dir, f"{args.tag}_curve_lr{args.lr}.csv")
        pd.DataFrame(history).to_csv(out, index=False)
        print(f"\nwritten: {out}")
        return

    rows = []
    for task in args.tasks:
        frame = common.load_task(args.manifest_path, task)
        index = {p: i for i, p in enumerate(cache["wav_path"])}
        take = np.array([index[p] for p in frame.wav_path])
        log_mel = cache["log_mel"][take]
        n_frames = cache["n_frames"][take]
        labels = sorted(frame["y"].unique())
        label_to_int = {label: i for i, label in enumerate(labels)}
        y = frame["y"].map(label_to_int).to_numpy()
        data = (log_mel, n_frames, y)

        for split in args.splits:
            for seed in args.seeds:
                # The split is read, never built: see common.load_frozen_folds.
                # The seed below therefore varies only the weight
                # initialisation and the random crops, not the data.
                folds = common.load_frozen_folds(args.fold_path, frame, split)

                fold_scores, pooled_true, pooled_pred = [], [], []
                cost = []
                for fold_i, (train_idx, val_idx, test_idx) in enumerate(folds):
                    result = train_one_fold(
                        data, train_idx, val_idx, test_idx, len(labels),
                        device, seed, args.epochs, args.batch_size, args.lr,
                        args.weight_decay, args.dropout,
                        channels=tuple(args.channels))
                    fold_scores.append(
                        common.scores(result["test_true"], result["test_pred"],
                                      labels=list(range(len(labels)))))
                    pooled_true.append(result["test_true"])
                    pooled_pred.append(result["test_pred"])
                    cost.append(result)
                    print(f"    {task:<7} {split:<8} seed {seed} fold {fold_i}: "
                          f"macro-F1 {fold_scores[-1]['macro_f1']:.3f} "
                          f"(final val {result['final_val_macro_f1']:.3f}, "
                          f"{result['train_seconds']:.0f} s)")

                summary = common.summarise(fold_scores)
                rows.append({
                    "model": "model_a_cnn", "task": task, "split": split,
                    "seed": seed, "n": len(frame), "n_classes": len(labels),
                    **summary,
                    "n_parameters": cost[0]["n_parameters"],
                    "train_seconds_total": float(np.sum([c["train_seconds"] for c in cost])),
                    "inference_clips_per_s": float(np.mean(
                        [c["inference_clips_per_s"] for c in cost])),
                    "mean_final_val_macro_f1": float(np.mean(
                        [c["final_val_macro_f1"] for c in cost])),
                    "device": str(device),
                    "hardware": (torch.cuda.get_device_name(0)
                                 if device.type == "cuda" else "CPU"),
                })
                print(f"  => {task} / {split} / seed {seed}: macro-F1 "
                      f"{summary['macro_f1_mean']:.3f} ± {summary['macro_f1_sd']:.3f}"
                      f" | balanced acc {summary['balanced_acc_mean']:.3f}")

                # per-class detail for every task under the split we believe in
                if split == "grouped":
                    table = common.per_class_table(
                        np.concatenate(pooled_true), np.concatenate(pooled_pred),
                        list(range(len(labels))))
                    table["class"] = [labels[i] for i in table["class"]]
                    # The tag usually names the task already; do not say it twice.
                    stem = (args.tag if args.tag.endswith(task)
                            else f"{args.tag}_{task}")
                    table.to_csv(os.path.join(
                        args.out_dir, f"{stem}_per_class_seed{seed}.csv"),
                        index=False)

    # The file accumulates configurations across runs on purpose, but
    # re-running the SAME configuration must replace its row rather than add a
    # second copy -- otherwise a mean over the file double-counts that cell.
    out_csv = os.path.join(args.out_dir, f"{args.tag}.csv")
    existing = (pd.read_csv(out_csv) if os.path.exists(out_csv) else None)
    frame_out = pd.DataFrame(rows)
    if existing is not None:
        frame_out = pd.concat([existing, frame_out], ignore_index=True)
    frame_out = frame_out.drop_duplicates(subset=["model", "task", "split",
                                                  "seed"], keep="last")
    frame_out.to_csv(out_csv, index=False)

    with open(os.path.join(args.out_dir, f"{args.tag}_config.json"), "w",
              encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    print(f"\nwritten: {out_csv}")


if __name__ == "__main__":
    sys.exit(main())
