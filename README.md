# Why is the baby crying? Infant cry audio, labels and leakage

Semester project for the Deep Learning course (7DEEP, 2026). **Work in progress** — defence 14 December 2026.

**Question.** Can the reason an infant is crying be predicted from the audio alone — and if not, is the limit in the model or in the labels?

**One task: why the baby is crying** (8 classes, 1,122 clips). Nothing else is predicted
— a parent already knows their baby's age and sex, so those are not problems worth
solving.

Three models on identical audio, folds and metric, plus two controls that say what a
score means:

| row | role |
|---|---|
| majority class | the score to beat: predict "hungry" always |
| MFCC statistics → logistic regression | baseline — a model with no deep learning in it |
| model A: small CNN on log-mel, trained from scratch | own design, 61,432 parameters |
| model B: frozen AST encoder + linear probe | pretrained, 86.2 M frozen / 6,152 trained |
| grouped split vs random split | the leakage control — the gap between the columns is the measurement |

The split unit is the app instance, not the clip: the same baby on the same phone must
never sit on both sides. The folds are a committed file, `results/03b_folds.csv`, not a
function call.

Every design decision and its reason: [DECISIONS.md](DECISIONS.md). Schedule and requirement checklist: [PLAN.md](PLAN.md).

## Data

[donateacry corpus](https://github.com/gveres/donateacry-corpus) — infant cries uploaded through the Donate-a-cry mobile apps and tagged by the contributors themselves. Made available under the [Open Database License (ODbL) 1.0](http://opendatacommons.org/licenses/odbl/1.0/); individual contents under the [Database Contents License (DbCL) 1.0](http://opendatacommons.org/licenses/dbcl/1.0/). The audio is not redistributed in this repository.

## Reproduce

```bash
pip install torch torchaudio numpy pandas scikit-learn soundfile av matplotlib transformers

git clone https://github.com/gveres/donateacry-corpus.git
mkdir -p data
cp -r donateacry-corpus/donateacry-*-upload-bucket donateacry-corpus/donateacry_corpus_cleaned_and_updated_data data/

python -I scripts/00_inspect_corpus.py data                                     # corpus facts
python -I scripts/01_convert_audio.py data data/wav16k results/01_manifest.csv  # PyAV, no ffmpeg needed
python -I scripts/02_eda.py results/01_manifest.csv results figures            # drops, confounds, figures
python -I scripts/03_features.py results/01_manifest_kept.csv cache/features.npz
python -I scripts/check_splits.py results/01_manifest_kept.csv results/03b_folds.csv
python -I scripts/04_baseline.py  results/01_manifest_kept.csv cache/features.npz results/03b_folds.csv results
python -I scripts/05_model_a.py   results/01_manifest_kept.csv cache/features.npz results/03b_folds.csv results     --splits grouped random --seeds 0 1 2 --epochs 40 --lr 3e-4
python -I scripts/06a_embed_ast.py results/01_manifest_kept.csv cache/ast_pad.npz --fill pad
python -I scripts/06_model_b.py   results/01_manifest_kept.csv cache/ast_pad.npz results/03b_folds.csv results     --splits grouped random --seeds 0 1 2
```

`scripts/03b_make_folds.py` is **not** in that list on purpose: it rewrites the committed
folds, and re-running it would make earlier numbers incomparable (see D18). Run
`check_splits.py` instead, which verifies the committed file.

## Layout

```
scripts/   numbered pipeline steps, run in order
src/       shared code: data loading, models, metrics
results/   every number the report cites, written by a script
figures/   every figure the report shows
report/    LaTeX source
data/      not tracked — see Reproduce
```

## AI use

Written with AI assistance (Claude); those commits carry a `Co-Authored-By` trailer. Every number is produced by a script in this repository and can be recomputed from the public corpus.
