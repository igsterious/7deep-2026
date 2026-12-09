# Why is the baby crying? Infant cry audio, labels and leakage

Semester project for the Deep Learning course (7DEEP, 2026). **Work in progress** — defence 14 December 2026.

**Question.** Can the reason an infant is crying be predicted from the audio alone — and if not, is the limit in the model or in the labels?

Three classification tasks on identical audio, model and data split:

| task | role |
|---|---|
| cry reason (8 classes) | headline |
| age band (5 classes) | contrast — same audio, a more reliable label |
| gender (2 classes) | control — should be unlearnable from infant cries; a high score signals leakage |

Every design decision and its reason: [DECISIONS.md](DECISIONS.md). Schedule and requirement checklist: [PLAN.md](PLAN.md).

## Data

[donateacry corpus](https://github.com/gveres/donateacry-corpus) — infant cries uploaded through the Donate-a-cry mobile apps and tagged by the contributors themselves. Made available under the [Open Database License (ODbL) 1.0](http://opendatacommons.org/licenses/odbl/1.0/); individual contents under the [Database Contents License (DbCL) 1.0](http://opendatacommons.org/licenses/dbcl/1.0/). The audio is not redistributed in this repository.

## Reproduce

So far:

```bash
git clone https://github.com/gveres/donateacry-corpus.git
mkdir -p data
cp -r donateacry-corpus/donateacry-*-upload-bucket donateacry-corpus/donateacry_corpus_cleaned_and_updated_data data/

python -I scripts/00_inspect_corpus.py data                                    # corpus facts
python -I scripts/01_convert_audio.py data data/wav16k results/01_manifest.csv  # needs ffmpeg (Colab)
```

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
