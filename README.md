# Why is the baby crying? Infant cry audio, labels and leakage

Semester project for the Deep Learning course (7DEEP, 2026). Defence 14 December 2026.

**Question.** Can the reason an infant is crying be predicted from the audio alone — and
if not, is the limit in the model or in the labels?

**Answer.** The limit is in the labels. The same code, on the same clips, with the same
folds and the same metric, scores **0.151** macro-F1 on the parent's reason tag and
**0.895** on an expert's accept/reject verdict.

![results](results/figures/10_results.png)

## The design

Two labels over **identical audio**, so that the only thing that differs between the two
columns is who produced the label:

| label | classes | clips | majority macro-F1 | who labelled it |
|---|---|---|---|---|
| **reason** — why the baby cries | 8 | 928 | 0.111 | the parent, in the app, as a guess |
| **quality** — accept this recording | 2 | 890 | 0.339 | the KTH research group, by listening |

The second label is not shipped as a label: it is recovered by matching filenames against
the cleaned subset the researchers published (`scripts/02b_kth_label.py`, decision D20).

Four models and two reference rows on both labels:

| row | role |
|---|---|
| majority class | the score to beat |
| MFCC statistics → logistic regression | baseline — no deep learning in it |
| model A: small CNN on log-mel, from scratch | own design, 61,432 parameters |
| model B: frozen AST encoder + trained head | pretrained, 86,187,264 frozen |
| grouped split vs random split | the leakage control — **the gap is the measurement** |

The split unit is the app instance, never the clip: the same baby on the same phone must
not sit on both sides. The folds are a committed file (`results/03b_folds.csv`), not a
function call, because `StratifiedGroupKFold` gave different splits on two machines (D18).

Every design decision and the question an examiner would ask about it:
[DECISIONS.md](DECISIONS.md). Requirement checklist: [PLAN.md](PLAN.md).
Every number in the report: [results/09_results_table.md](results/09_results_table.md).

## Data

[donateacry corpus](https://github.com/gveres/donateacry-corpus) — infant cries uploaded
through the Donate-a-cry mobile apps and tagged by the contributors themselves. Published
under the [Open Database License (ODbL) 1.0](http://opendatacommons.org/licenses/odbl/1.0/);
contents under the [Database Contents License (DbCL) 1.0](http://opendatacommons.org/licenses/dbcl/1.0/).
The audio is not redistributed here.

## Reproduce

```bash
pip install torch torchaudio numpy pandas scikit-learn soundfile av matplotlib transformers

git clone https://github.com/gveres/donateacry-corpus.git
mkdir -p data
cp -r donateacry-corpus/donateacry-*-upload-bucket donateacry-corpus/donateacry_corpus_cleaned_and_updated_data data/
```

Steps run in order; every one writes into `results/` and nothing is typed by hand.

```bash
# 0-2  corpus facts, conversion to 16 kHz mono WAV (PyAV, no system ffmpeg), EDA
python -I scripts/00_inspect_corpus.py data
python -I scripts/01_convert_audio.py data data/wav16k results/01_manifest.csv
python -I scripts/02_eda.py results/01_manifest.csv results results/figures
python -I scripts/02b_kth_label.py results/01_manifest_kept.csv data/donateacry_corpus_cleaned_and_updated_data results

# 3    log-mel + MFCC statistics cache; verify the committed folds
python -I scripts/03_features.py results/01_manifest_kept.csv cache/features.npz
python -I scripts/check_splits.py results/01_manifest_kept.csv     results/03b_folds.csv         reason
python -I scripts/check_splits.py results/02b_manifest_quality.csv results/03b_folds_quality.csv quality

# 4    baselines, both labels
python -I scripts/04_baseline.py results/01_manifest_kept.csv     cache/features.npz results/03b_folds.csv         results reason  04_baseline
python -I scripts/04_baseline.py results/02b_manifest_quality.csv cache/features.npz results/03b_folds_quality.csv results quality 04_baseline_quality

# 5    model A, both labels, 3 seeds, both splits
python -I scripts/05_model_a.py results/01_manifest_kept.csv     cache/features.npz results/03b_folds.csv         results --tasks reason  --tag 05_model_a_final   --splits grouped random --seeds 0 1 2 --epochs 40
python -I scripts/05_model_a.py results/02b_manifest_quality.csv cache/features.npz results/03b_folds_quality.csv results --tasks quality --tag 05_model_a_quality --splits grouped random --seeds 0 1 2 --epochs 40

# 6    model B: run the frozen encoder once, then train heads on the cached vectors
python -I scripts/06a_embed_ast.py results/01_manifest_kept.csv cache/ast_pad.npz --fill pad
python -I scripts/06_model_b.py results/01_manifest_kept.csv     cache/ast_pad.npz results/03b_folds.csv         results --task reason  --splits grouped random --seeds 0 1 2
python -I scripts/06_model_b.py results/02b_manifest_quality.csv cache/ast_pad.npz results/03b_folds_quality.csv results --task quality --splits grouped random --seeds 0 1 2

# 7    the hyperparameter search: 54 configurations, chosen on validation only
python -I scripts/07_search.py cache/features.npz cache/ast_pad.npz results

# 8    the four winners, re-run with three seeds (the settings come from step 7)
python -I scripts/05_model_a.py results/01_manifest_kept.csv     cache/features.npz results/03b_folds.csv         results --tasks reason  --tag 08_tuned_model_a_reason  --splits grouped random --seeds 0 1 2 --epochs 40 --lr 1e-4 --dropout 0.5 --channels 16 32 64 64
python -I scripts/05_model_a.py results/02b_manifest_quality.csv cache/features.npz results/03b_folds_quality.csv results --tasks quality --tag 08_tuned_model_a_quality --splits grouped random --seeds 0 1 2 --epochs 40 --lr 1e-3 --dropout 0.3 --channels 32 64 128 128
python -I scripts/06_model_b.py results/01_manifest_kept.csv     cache/ast_pad.npz results/03b_folds.csv         results --task reason  --tag 08_tuned_model_b_reason  --splits grouped random --seeds 0 1 2 --head mlp --lr 1e-3 --weight-decay 1e-2
python -I scripts/06_model_b.py results/02b_manifest_quality.csv cache/ast_pad.npz results/03b_folds_quality.csv results --task quality --tag 08_tuned_model_b_quality --splits grouped random --seeds 0 1 2 --head mlp --lr 3e-4 --weight-decay 1e-2

# 9-10 the one results table and the figures, assembled from the committed CSVs
python -I scripts/09_table.py results
python -I scripts/10_figures.py results results/figures
```

`scripts/03b_make_folds.py` is **not** in that list on purpose: it rewrites the committed
folds, and re-running it would make every earlier number incomparable (D18). Run
`check_splits.py`, which reads the committed file instead of rebuilding it.

`notebooks/colab_runner.ipynb` runs the same scripts on a Colab GPU; it clones this
repository and changes nothing about them.

## What it costs

Measured in `results/09_results_table.md`. Model A trains 5 folds in 67–274 s. Model B's
head trains in 8–26 s, but the frozen AST encoder has to see every clip once first:
**1.7 clips/s** on an NVIDIA T550, **26.5 clips/s** on an L4. That encoder pass, not the
head, is model B's real inference cost.

## Start here

**[`defence.ipynb`](defence.ipynb) is the whole project in one file.** It loads the cached
spectrograms, defines the CNN, trains it on the parent's label, trains the identical model
on the expert's label, and plots the two scores side by side. Two minutes on a laptop GPU,
nothing imported from the rest of the repository.

The files below are that same code with the loops put back in: 5 folds, 3 seeds, 2 splits,
4 models, and the leakage control.

## Where the code is

All of it is in `scripts/` --- 15 files, 3,410 lines, numbered in the order they run.
There is no hidden framework and no notebook holding project logic.

| file | lines | what it does |
|---|---:|---|
| `common.py` | 229 | the shared parts: task definitions, fold loading, metrics |
| `00_inspect_corpus.py` | 272 | corpus facts before anything is decoded |
| `01_convert_audio.py` | 318 | PyAV decode, 4 kHz band limit, 16 kHz mono WAV |
| `02_eda.py` | 261 | exclusion rule, class balance, the platform confound |
| `02b_kth_label.py` | 121 | recovers the expert's accept/reject label by filename match |
| `03_features.py` | 144 | log-mel + MFCC statistics cache |
| `03b_make_folds.py` | 141 | builds the committed fold files — **run once, never again** |
| `check_splits.py` | 122 | proves the committed folds leak nothing |
| `04_baseline.py` | 219 | majority class and MFCC → logistic regression |
| `05_model_a.py` | 416 | **model A**: the CNN, trained from scratch |
| `06a_embed_ast.py` | 182 | runs the frozen AST encoder once, caches the vectors |
| `06_model_b.py` | 271 | **model B**: the head trained on those vectors |
| `07_search.py` | 327 | the 54-configuration search, selection on validation only |
| `09_table.py` | 244 | assembles the one results table from the committed CSVs |
| `10_figures.py` | 143 | the report's figures, from the same CSVs |

`notebooks/colab_runner.ipynb` contains **no project logic on purpose**: it clones this
repository into Colab and calls the scripts above unchanged, so there is exactly one
version of the code and *"it only runs in my Colab"* is never the answer (D12).

## Layout

```
scripts/         the whole pipeline, numbered, run in order
results/         every number the report cites, written by a script
results/figures/ every figure the report shows
report/          LaTeX source for the report and the slides
docs/            defence cheat sheet
notebooks/       thin Colab runner around the same scripts
data/            not tracked — see Reproduce
```

## AI use

Written with AI assistance (Claude Code) in a pair-programming loop: the design decisions,
the dataset choice, the exclusion rules and the interpretation of every result are the
author's, recorded with their reasoning in [DECISIONS.md](DECISIONS.md) as they were made.
Claude wrote most of the script code to those decisions, and is credited by a
`Co-Authored-By` trailer on the commits it contributed to. No number in this repository is
written by hand: each one is produced by a script here and can be recomputed from the
public corpus.
