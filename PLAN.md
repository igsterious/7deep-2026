# Plan

Defence **Mon 14 Dec 2026**. This file tracks *what* and *when*; the *why* is in [DECISIONS.md](DECISIONS.md).

## Requirements

| # | Requirement | In this project | Status |
|---|---|---|---|
| 1 | Topic, dataset, experiment plan | donateacry corpus; two labels on identical audio — the parent's reason and the expert's verdict (D1, D13, D20) | ☑ |
| 2 | EDA, correct split, no leakage | `02_eda.py`; grouped k-fold on app instance, asserted in code (D6, D15, D16) | ☑ |
| 3 | Simple baseline, same metrics | majority class + MFCC statistics → logistic regression, both labels (D17, D20) | ☑ |
| 4 | Model A — own design, random init | small CNN over log-mel, 61,432 params; 0.108 reason / 0.863 expert | ☑ |
| 5 | Model B — pretrained, adapted | frozen AST (86.2 M) + 6,152-param linear probe; 0.093 reason / 0.889 expert (D19) | ☑ |
| 6 | Systematic hyperparameter search | `07_search.py`: 54 configurations, selection on validation only, winners re-run with 3 seeds (`08_tuned_*`) | ☑ |
| 7 | Two targeted experiments, ≥1 beyond the exercises | **I: grouped vs random split, measured on both labels and all three models (D17).** **II: label reliability — parent's tag vs expert's verdict, identical audio, folds, metric and code (D20).** | ☑ |
| 8 | ≥3 seeds, mean ± sd | 3 seeds × 5 folds × 2 splits × 2 labels for A and B; seed sd and fold sd reported separately | ☑ |
| 9 | Parameters, training time, inference speed, hardware | `09_table.py` assembles `results/09_results_table.md` from the committed CSVs and computes nothing of its own | ☑ |
| 10 | GitHub repo, README, reproduction steps | this repository | ◐ |
| 11 | LaTeX report, 5–8 pages | Overleaf, source in `report/` | ☐ |
| 12 | Presentation, defence, AI-use note | | ☐ |

## Schedule — three days left

| Day | Work |
|---|---|
| Thu 10 Dec | ✔ conversion (PyAV), EDA, exclusion rule, feature cache, baselines, experiment I, frozen folds. |
| Fri 11 Dec | ✔ model A re-run without epoch selection; model B (frozen AST + probe); **the expert label layer (D20)** — baseline, A and B on it, 3 seeds, both splits. All six cells measured and committed. |
| Sat 12 Dec | Hyperparameter search (requirement 6) — cheap now, the AST embeddings are cached. Assemble the single results table (requirement 9). **Experiment freeze in the evening: after that, nothing is measured, only written.** |
| Sun 13 Dec | Report (5–8 pages), README reproduction steps, slides (~10), AI-use note, rehearsal against the Defence lines in DECISIONS.md. |
| Mon 14 Dec | Defence. Nothing new gets built. |

**The result, as of Friday night.** Macro-F1, grouped 5-fold on app instance, 3 seeds:

| model | trained params | parent's label | expert's label |
|---|---|---|---|
| majority | 0 | 0.111 | 0.339 |
| MFCC → logreg | 728 | 0.093 ± 0.019 | 0.818 ± 0.025 |
| A: CNN from scratch | 61,432 | 0.108 ± 0.011 | 0.863 ± 0.002 |
| B: frozen AST + probe | 6,152 (+86.2 M frozen) | 0.093 ± 0.001 | 0.889 ± 0.002 |

Random-split inflation, the leakage control: parent's label +0.045 / +0.054 / +0.031,
expert's label +0.011 / +0.001 / +0.019. A careless split pays only where the model has
nothing real to learn.

**Nothing in requirements 1–8 now depends on another measurement.** If Saturday were lost
entirely, the project still defends itself from the files already committed.

## Pipeline

| Step | Script | Output | Status |
|---|---|---|---|
| 0 | `scripts/00_inspect_corpus.py` | `results/00_corpus_facts.txt` | done |
| 1 | `scripts/01_convert_audio.py` | `data/wav16k/` (1,126 WAV), `results/01_manifest.csv`, `results/01_measure.txt` | done, 35 s local |
| 2 | `scripts/02_eda.py` | `results/02_eda.txt`, `results/01_manifest_kept.csv` (1,122), 3 figures | done |
| 2b | `scripts/02b_kth_label.py` | `results/02b_manifest_quality.csv` (890), `results/02b_kth_label.txt` | done — the expert label layer (D20) |
| 3 | `scripts/03_features.py` | `cache/features.npz` (80 MB: log-mel + MFCC stats) | done, 6 s |
| 3b | `scripts/03b_make_folds.py` | `results/03b_folds.csv`, `results/03b_folds_quality.csv` — **committed**, read by every later step | done, both tasks |
| — | `scripts/check_splits.py` | verifies the committed folds; re-run before the defence | passes |
| 4 | `scripts/04_baseline.py` | `results/04_baseline.*`, `results/04_baseline_quality.*` | done, both tasks |
| 5 | `scripts/05_model_a.py` | `results/05_model_a_final.*`, `results/05_model_a_quality.*` | done, both labels |
| 6a | `scripts/06a_embed_ast.py` | `cache/ast_pad.npz`, `results/06a_embed_ast_pad.txt` | frozen AST, runs once |
| 6 | `scripts/06_model_b.py` | `results/06_model_b.*`, `results/06_model_b_quality.*` | done, both tasks |
| 7 | `scripts/07_search.py` | `results/07_search.{csv,txt}`, `07_search_folds.csv` | done, L4 |
| 8 | (the search winners, re-run) | `results/08_tuned_*` — 3 seeds, both splits | done, L4 |
| 9 | `scripts/09_table.py` | `results/09_results_table.{md,csv}` | done |

`results/03b_folds.csv` owns the folds and `scripts/common.py` owns the metrics, so every
model is scored on byte-identical splits on every machine (D18). Only `03b_make_folds.py`
may build a split; everything else reads the committed file.

**Everything runs locally.** PyAV removed the ffmpeg dependency (D14) and the whole
corpus is 80 MB of cached features, so Colab (D12) is now the fallback for model B
fine-tuning only, not the critical path.

## Rules

- Every number in the report comes from a file in `results/`, written by a script. Nothing typed by hand.
- Commit at least daily.
- Write each result's paragraph on the day the result appears.
