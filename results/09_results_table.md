# Results

Macro-F1 on the **grouped** 5-fold split (no app instance on two sides), mean over 3 seeds where the model has seeds. `leak` is what the random-split control would have added.

## parent's label (why the baby cries, 8 classes)

| model | trained params | frozen | macro-F1 | balanced acc | leak |
|---|---:|---:|---:|---:|---:|
| majority class | — | — | 0.111 | 0.125 | -0.000 |
| MFCC stats + logistic regression | — | — | 0.093 | 0.112 | +0.045 |
| A: CNN on log-mel, default | 61,432 | — | **0.108** ± 0.011 | 0.147 | +0.054 |
| A: CNN on log-mel, tuned | 61,432 | — | **0.110** ± 0.009 | 0.144 | +0.011 |
| B: frozen AST + linear probe | 6,152 | 86,187,264 | **0.093** ± 0.001 | 0.143 | +0.031 |
| B: frozen AST + MLP head, tuned | 99,464 | 86,187,264 | **0.151** ± 0.014 | 0.154 | +0.084 |

## expert's label (accept this recording, 2 classes)

| model | trained params | frozen | macro-F1 | balanced acc | leak |
|---|---:|---:|---:|---:|---:|
| majority class | — | — | 0.339 | 0.500 | -0.000 |
| MFCC stats + logistic regression | — | — | 0.818 | 0.819 | +0.011 |
| A: CNN on log-mel, default | 60,658 | — | **0.863** ± 0.002 | 0.863 | +0.001 |
| A: CNN on log-mel, tuned | 241,122 | — | **0.858** ± 0.005 | 0.858 | +0.013 |
| B: frozen AST + linear probe | 1,538 | 86,187,264 | **0.889** ± 0.002 | 0.889 | +0.018 |
| B: frozen AST + MLP head, tuned | 98,690 | 86,187,264 | **0.895** ± 0.002 | 0.895 | +0.017 |

## Cost

Timings are comparable only within a machine; the hardware is named per row.

| model | label | train s / 5 folds | inference clips/s | hardware |
|---|---|---:|---:|---|
| A: CNN on log-mel, default | reason | 242 | 1,254 | NVIDIA T550 Laptop GPU |
| A: CNN on log-mel, default | quality | 274 | 1,048 | NVIDIA T550 Laptop GPU |
| A: CNN on log-mel, tuned | reason | 67 | 2,262 | NVIDIA L4 |
| A: CNN on log-mel, tuned | quality | 115 | 1,673 | NVIDIA L4 |
| B: frozen AST + linear probe | reason | 13 | 278,411 (head only) | NVIDIA T550 Laptop GPU |
| B: frozen AST + linear probe | quality | 26 | 199,253 (head only) | NVIDIA T550 Laptop GPU |
| B: frozen AST + MLP head, tuned | reason | 9 | 508,316 (head only) | NVIDIA L4 |
| B: frozen AST + MLP head, tuned | quality | 8 | 482,126 (head only) | NVIDIA L4 |

Model B's head is effectively free, which is why its figure above is absurd. The frozen AST encoder runs once per clip before the head sees anything, so **this** is model B's real inference cost:

* **1.7 clips/s** on NVIDIA T550 Laptop GPU
* **26.5 clips/s** on NVIDIA L4

## Where every number comes from

* `results/04_baseline.csv`
* `results/04_baseline_quality.csv`
* `results/05_model_a_final.csv`
* `results/05_model_a_quality.csv`
* `results/06_model_b.csv`
* `results/06_model_b_quality.csv`
* `results/06a_embed_ast_pad_first160.txt`
* `results/06a_embed_ast_pad_l4.txt`
* `results/08_tuned_model_a_quality.csv`
* `results/08_tuned_model_a_reason.csv`
* `results/08_tuned_model_b_quality.csv`
* `results/08_tuned_model_b_reason.csv`

Assembled by `scripts/09_table.py`, which reads those files and computes nothing of its own.
