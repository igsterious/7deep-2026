"""
06_model_b.py -- model B: a trained head on frozen AST features.

WHAT IT IS  (second half of requirement 5)
------------------------------------------
`06a_embed_ast.py` turned every clip into one 768-dimensional vector with the
frozen AST encoder. This script trains a small classifier on those vectors,
on the same committed folds and with the same metric as the baseline and
model A, so the three numbers sit in one table and mean the same thing.

Default head: a single linear layer, 768 -> 8, i.e. 6,152 trainable
parameters against the encoder's 86,187,264 frozen ones.

WHY A LINEAR PROBE IS THE RIGHT DEFAULT
---------------------------------------
The question model B answers is "does a representation that knows what infant
crying sounds like already separate the five reasons for crying?". A linear
probe answers exactly that question and nothing else: if the classes are
linearly separable in AST's feature space, the probe finds it; if a deep head
is needed, then the separation is something the head learned, not something
the pretrained encoder knew, and the claim would be about the head. `--head
mlp` is available for contrast, which is a one-line experiment rather than a
guess.

WHAT IS SHARED WITH THE OTHER MODELS, DELIBERATELY
--------------------------------------------------
* **The folds.** Read from `results/03b_folds.csv` (D18). Not rebuilt here.
* **The metric.** `common.scores`, macro-F1 first (D7).
* **Class weighting.** Inverse frequency, as in model A and as
  `class_weight="balanced"` in the logistic-regression baseline. If one model
  were weighted and another not, the comparison would measure the weighting.
* **No epoch selection.** A fixed epoch budget, keep the last model. Choosing
  the best-validation epoch was measured to be harmful on this corpus
  (validation score at the chosen epoch correlated -0.45 with test score across
  15 runs), so no model in this project does it. The validation score is still
  computed and reported as a diagnostic.
* **Standardisation fitted inside the fold.** Each feature is centred and
  scaled by the *training* split's mean and standard deviation, exactly as the
  baseline's `StandardScaler` is fitted inside the fold. Using corpus
  statistics would leak test data into training through the scaler.

WHAT IS NECESSARILY DIFFERENT FROM MODEL A
------------------------------------------
Model A sees a random 5 s crop every epoch, so it gets augmentation for free.
Model B sees one fixed vector per clip, because the encoder ran once -- which is
the whole reason it costs seconds instead of minutes. That is a real asymmetry
and it is in model B's favour on cost and against it on augmentation; it gets
said in the report rather than hidden.

USAGE
    python -I scripts/06_model_b.py results/01_manifest_kept.csv cache/ast_pad.npz \\
        results/03b_folds.csv results --splits grouped random --seeds 0 1 2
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

FROZEN_PARAMETERS = 86_187_264      # AST encoder; reported, never trained


def build_head(kind, n_features, n_classes, hidden, dropout):
    if kind == "linear":
        return nn.Linear(n_features, n_classes)
    return nn.Sequential(
        nn.Linear(n_features, hidden),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden, n_classes),
    )


@torch.no_grad()
def predict(head, features):
    head.eval()
    out = head(features).argmax(dim=1).cpu().numpy()
    head.train()
    return out


def train_one_fold(features, y, train_idx, val_idx, test_idx, n_classes,
                   device, seed, args):
    """Train the head on train_idx, score test_idx once."""
    torch.manual_seed(seed)

    # Scaler fitted on the training split only -- see the module docstring.
    mean = features[train_idx].mean(axis=0, keepdims=True)
    sd = features[train_idx].std(axis=0, keepdims=True) + 1e-6
    scaled = {name: torch.from_numpy(((features[idx] - mean) / sd).astype(np.float32)).to(device)
              for name, idx in (("train", train_idx), ("val", val_idx),
                                ("test", test_idx))}
    targets = torch.from_numpy(y[train_idx]).long().to(device)

    head = build_head(args.head, features.shape[1], n_classes,
                      args.hidden, args.dropout).to(device)
    counts = np.bincount(y[train_idx], minlength=n_classes).astype(np.float32)
    weights = np.where(counts > 0,
                       counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimiser = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser,
                                                          T_max=args.epochs)

    order = np.arange(len(train_idx))
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    for _ in range(args.epochs):
        rng.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(head(scaled["train"][batch]), targets[batch])
            loss.backward()
            optimiser.step()
        schedule.step()
    train_seconds = time.perf_counter() - started

    val_f1 = common.scores(y[val_idx], predict(head, scaled["val"]))["macro_f1"]

    inference_started = time.perf_counter()
    test_pred = predict(head, scaled["test"])
    head_seconds = time.perf_counter() - inference_started

    return {
        "test_pred": test_pred,
        "test_true": y[test_idx],
        "final_val_macro_f1": val_f1,
        "train_seconds": train_seconds,
        # The head alone. The encoder's cost is in results/06a_embed_ast_*.txt
        # and is what actually limits model B at inference time.
        "head_clips_per_s": len(test_idx) / max(head_seconds, 1e-6),
        "n_parameters": sum(p.numel() for p in head.parameters()
                            if p.requires_grad),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest_path")
    parser.add_argument("embed_path", help="cache/ast_<fill>.npz from step 6a")
    parser.add_argument("fold_path", help="results/03b_folds.csv, committed")
    parser.add_argument("out_dir")
    parser.add_argument("--task", default="reason")
    parser.add_argument("--splits", nargs="+", default=["grouped"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--head", choices=("linear", "mlp"), default="linear")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--tag", default="06_model_b")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = np.load(args.embed_path, allow_pickle=False)
    frame = common.load_task(args.manifest_path, args.task)
    index = {path: i for i, path in enumerate(cache["wav_path"])}
    missing = [p for p in frame["wav_path"] if p not in index]
    if missing:
        raise AssertionError(
            f"{args.embed_path} has no embedding for {len(missing)} clip(s), "
            f"e.g. {missing[0]} -- re-run scripts/06a_embed_ast.py")
    features = cache["embedding"][np.array([index[p] for p in frame["wav_path"]])]

    labels = sorted(frame["y"].unique())
    y = frame["y"].map({label: i for i, label in enumerate(labels)}).to_numpy()

    print("=" * 70)
    print("MODEL B -- trained head on frozen AST features")
    print("=" * 70)
    print(f"  device    : {device} "
          f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  features  : {features.shape} from {args.embed_path}")
    print(f"  head      : {args.head}"
          + (f" (hidden {args.hidden}, dropout {args.dropout})"
             if args.head == "mlp" else ""))
    print(f"  training  : {args.epochs} epochs, batch {args.batch_size}, "
          f"lr {args.lr}, weight decay {args.weight_decay}")
    print(f"  frozen    : {FROZEN_PARAMETERS:,} encoder parameters")
    print(f"  seeds     : {args.seeds}   splits: {args.splits}")

    rows = []
    for split in args.splits:
        for seed in args.seeds:
            folds = common.load_frozen_folds(args.fold_path, frame, split)
            fold_scores, pooled_true, pooled_pred, cost = [], [], [], []
            for fold_i, (train_idx, val_idx, test_idx) in enumerate(folds):
                result = train_one_fold(features, y, train_idx, val_idx,
                                        test_idx, len(labels), device, seed,
                                        args)
                fold_scores.append(common.scores(
                    result["test_true"], result["test_pred"],
                    labels=list(range(len(labels)))))
                pooled_true.append(result["test_true"])
                pooled_pred.append(result["test_pred"])
                cost.append(result)
                print(f"    {args.task:<7} {split:<8} seed {seed} fold {fold_i}: "
                      f"macro-F1 {fold_scores[-1]['macro_f1']:.3f} "
                      f"(final val {result['final_val_macro_f1']:.3f}, "
                      f"{result['train_seconds']:.1f} s)")

            summary = common.summarise(fold_scores)
            rows.append({
                "model": f"model_b_ast_{args.head}", "task": args.task,
                "split": split, "seed": seed, "n": len(frame),
                "n_classes": len(labels), **summary,
                "n_parameters": cost[0]["n_parameters"],
                "n_parameters_frozen": FROZEN_PARAMETERS,
                "train_seconds_total": float(
                    np.sum([c["train_seconds"] for c in cost])),
                "head_clips_per_s": float(
                    np.mean([c["head_clips_per_s"] for c in cost])),
                "mean_final_val_macro_f1": float(
                    np.mean([c["final_val_macro_f1"] for c in cost])),
                "embed_path": os.path.basename(args.embed_path),
                "device": str(device),
                "hardware": (torch.cuda.get_device_name(0)
                             if device.type == "cuda" else "CPU"),
            })
            print(f"  => {args.task} / {split} / seed {seed}: macro-F1 "
                  f"{summary['macro_f1_mean']:.3f} ± {summary['macro_f1_sd']:.3f}"
                  f" | balanced acc {summary['balanced_acc_mean']:.3f}")

            if split == "grouped":
                table = common.per_class_table(
                    np.concatenate(pooled_true), np.concatenate(pooled_pred),
                    list(range(len(labels))))
                table["class"] = [labels[i] for i in table["class"]]
                # The tag usually names the task already; do not say it twice.
                stem = (args.tag if args.tag.endswith(args.task)
                        else f"{args.tag}_{args.task}")
                table.to_csv(os.path.join(
                    args.out_dir, f"{stem}_per_class_seed{seed}.csv"),
                    index=False)

    # The file accumulates configurations across runs on purpose (the search
    # needs that), but re-running the SAME configuration must replace its row
    # rather than add a second copy -- otherwise a mean over the file silently
    # double-counts whichever cell was run twice.
    identity = ["model", "task", "split", "seed"]
    out_csv = os.path.join(args.out_dir, f"{args.tag}.csv")
    existing = pd.read_csv(out_csv) if os.path.exists(out_csv) else None
    frame_out = pd.DataFrame(rows)
    if existing is not None:
        frame_out = pd.concat([existing, frame_out], ignore_index=True)
    frame_out = frame_out.drop_duplicates(subset=identity, keep="last")
    frame_out.to_csv(out_csv, index=False)
    with open(os.path.join(args.out_dir, f"{args.tag}_config.json"), "w",
              encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    print(f"\nwritten: {out_csv}")


if __name__ == "__main__":
    raise SystemExit(main())
