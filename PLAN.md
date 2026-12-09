# Plan

Defence **Mon 14 Dec 2026**. This file tracks *what* and *when*; the *why* is in [DECISIONS.md](DECISIONS.md).

## Requirements

| # | Requirement | In this project | Status |
|---|---|---|---|
| 1 | Topic, dataset, experiment plan | donateacry corpus; reason / age / gender (D1, D13) | ☑ |
| 2 | EDA, correct split, no leakage | `00_inspect_corpus.py`; split on app-instance UUID, grouped k-fold (D6) | ◐ |
| 3 | Simple baseline, same metrics | majority class; MFCC statistics + logistic regression | ☐ |
| 4 | Model A — own design, random init | D10, open | ☐ |
| 5 | Model B — pretrained, adapted | D10, open | ☐ |
| 6 | Systematic hyperparameter search | | ☐ |
| 7 | Two targeted experiments, ≥1 technique beyond the exercises | I: grouped vs random split, gender as control. II: label reliability — reason vs age on fixed audio, model, split. *Check cvičení 2–5 for what counts as "beyond".* | ☐ |
| 8 | ≥3 seeds, mean ± sd | | ☐ |
| 9 | Parameters, training time, inference speed, hardware | Colab A100 (D12) | ☐ |
| 10 | GitHub repo, README, reproduction steps | this repository | ◐ |
| 11 | LaTeX report, 5–8 pages | Overleaf, source in `report/` | ☐ |
| 12 | Presentation, defence, AI-use note | | ☐ |

## Schedule

| Day | Work |
|---|---|
| Wed 9 Dec | Conversion in Colab → manifest; decide D9 (sample rate); EDA figures; majority + MFCC baselines |
| Thu 10 Dec | Grouped k-fold harness; model A |
| Fri 11 Dec | Model B, frozen and fine-tuned; hyperparameter search |
| Sat 12 Dec | Experiments I and II; seeds; cost measurements. **Experiment freeze in the evening.** |
| Sun 13 Dec | Report, README reproduction steps, slides, rehearsal |
| Mon 14 Dec | Defence |

## Pipeline

| Step | Script | Output | Status |
|---|---|---|---|
| 0 | `scripts/00_inspect_corpus.py` | `results/00_corpus_facts.txt` | done |
| 1 | `scripts/01_convert_audio.py` | `data/wav16k/`, `results/01_manifest.csv` | written; runs in Colab (needs ffmpeg) |

In Colab, every step runs through `notebooks/colab_runner.ipynb`: code from GitHub, outputs to `MyDrive/7deep-2026-artifacts/`.

## Rules

- Every number in the report comes from a file in `results/`, written by a script. Nothing typed by hand.
- Commit at least daily.
- Write each result's paragraph on the day the result appears.
