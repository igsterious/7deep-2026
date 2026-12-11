# Plan

Defence **Mon 14 Dec 2026**. This file tracks *what* and *when*; the *why* is in [DECISIONS.md](DECISIONS.md).

## Requirements

| # | Requirement | In this project | Status |
|---|---|---|---|
| 1 | Topic, dataset, experiment plan | donateacry corpus; one task: reason for crying (D1, D13) | ☑ |
| 2 | EDA, correct split, no leakage | `02_eda.py`; grouped k-fold on app instance, asserted in code (D6, D15, D16) | ☑ |
| 3 | Simple baseline, same metrics | majority class + MFCC statistics → logistic regression, all 3 tasks (D17) | ☑ |
| 4 | Model A — own design, random init | small CNN over log-mel, random crop augmentation | ☐ |
| 5 | Model B — pretrained, adapted | frozen audio encoder + trained head, frozen vs fine-tuned | ☐ |
| 6 | Systematic hyperparameter search | on the model A head, logged to CSV | ☐ |
| 7 | Two targeted experiments, ≥1 beyond the exercises | **I: grouped vs random split — done (D17)**. II: label reliability, reason vs age on identical audio/model/split | ◐ |
| 8 | ≥3 seeds, mean ± sd | folds done; model seeds pending | ◐ |
| 9 | Parameters, training time, inference speed, hardware | feature cost and baseline cost measured; model cost pending | ◐ |
| 10 | GitHub repo, README, reproduction steps | this repository | ◐ |
| 11 | LaTeX report, 5–8 pages | Overleaf, source in `report/` | ☐ |
| 12 | Presentation, defence, AI-use note | | ☐ |

## Schedule — four days left

| Day | Work |
|---|---|
| ~~Wed 9 Dec~~ | ~~conversion, EDA, baselines~~ → done Thu 10 Dec instead |
| Thu 10 Dec | ✔ conversion (local, PyAV), EDA, exclusion rule, feature cache, both baselines, experiment I. **Remaining: model A end to end on one task.** |
| Fri 11 Dec | Model A on all three tasks + seeds; hyperparameter search; model B frozen. |
| Sat 12 Dec | Model B fine-tuned; experiment II table; cost measurements. **Experiment freeze in the evening.** |
| Sun 13 Dec | Report (5–8 pages), README reproduction steps, slides, rehearsal against the Defence lines in DECISIONS.md. |
| Mon 14 Dec | Defence. Nothing new gets built. |

If Friday slips, cut model B's fine-tuned arm and report frozen only — D5/D17 say
fine-tuning 128 minutes of audio will overfit, so the frozen arm is the one that
carries the argument.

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
| 5 | `scripts/05_model_a.py` | `results/05_model_a_final.*`, `results/05_model_a_quality.*` | reason done; quality running |
| 6a | `scripts/06a_embed_ast.py` | `cache/ast_pad.npz`, `results/06a_embed_ast_pad.txt` | frozen AST, runs once |
| 6 | `scripts/06_model_b.py` | `results/06_model_b.*`, `results/06_model_b_quality.*` | done, both tasks |
| 7 | `scripts/07_search.py` | `results/07_search.csv` | — |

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
