# Defence cheat sheet — 14 Dec 2026

One page. Everything here comes from `results/09_results_table.md`.

## The opening 45 seconds (slide 1)

**Frame it as a choice, not an apology: the brief asked for data with real problems, and
this corpus has five of them at once.**

| class | clips |
|---|---:|
| `hu` hungry | **742** |
| `ti` tired | 54 |
| `dc` discomfort | 38 |
| `bp` belly pain | 27 |
| `lo` lonely | 23 |
| `bu` needs burping | 17 |
| `sc` scared | 15 |
| `ch` cold or hot | 12 |

1. **Massive class imbalance** — 80 % is one class, five classes have under 30 examples.
   Always answering "hungry" scores **79.6 % accuracy**.
2. **Self-reported labels** — the corpus README itself calls it the *suspected* reason.
3. **A grouping unit that leaks** — 86.9 % of clips share a phone with another clip.
4. **Device heterogeneity** — Android 8 kHz, iOS 16 kHz, and the platform predicts the label.
5. **Very little data** — 52 minutes of audio in total.

**The line that ties it together:** *"Each of those forced a design decision — macro-F1
instead of accuracy, class weights in the loss, a grouped split, a 4 kHz band limit, and a
deliberately small network."*

That sentence is the whole project in one breath, and it tells them every later choice has
a reason behind it. The imbalance also sets up the result: `hu` is the only class that ever
works, and the table shows why.

## Walking them through `defence.ipynb` (10 minutes)

One sentence per section: what the code does, and why it is that way.

| § | what the code does | why — the sentence to say |
|---|---|---|
| 1 | loads cached log-mel spectrograms and the committed fold file | "A sound becomes a 64 × 501 image, so from here it is an ordinary image CNN. The split is a file, not a function call, because the same seed gave different splits on my laptop and in Colab." |
| 1 | prints class counts | "`hungry` is 742 of 928 clips. That is why accuracy is useless here." |
| 2 | `conv_block` and `class CryCNN` | "Four blocks of conv → BatchNorm → ReLU → max-pool. 61,432 parameters, small on purpose: 604 training clips." |
| 2 | the head: `cat([mean, peak])` | "Mean **and** max pooling. A cry is a short event inside a longer recording, so the loudest moment carries what the average throws away. This is the one choice that is mine rather than standard." |
| 3 | `CryClips.__getitem__` | "Random 5 s window while training — that is the augmentation; centre window when testing, so the score does not wobble. Short clips are tiled, not zero-padded: on a dB scale 0 is the loudest value, not silence." |
| 4 | `train_one_epoch` | "`zero_grad`, `backward`, `step` — the three lines from the course. The only addition is inverse-frequency class weights, or the network just answers `hungry` every time." |
| 5 | `evaluate` | "`model.eval()` and `no_grad()`. The metric is macro-F1: every class counts the same. Always saying `hungry` gives 0.796 accuracy and 0.111 macro-F1." |
| 6 | the training run | "40 epochs, fixed. I never pick the best validation epoch — I measured it, and validation correlates −0.45 with test inside a run. The test set is touched once." |
| 7 | confusion matrix | "The weights stop it answering `hu` every time, but the guesses are not right. No sensible confusions, the way a digit classifier confuses 4 and 9." |
| 8 | the same call, the other fold file | "Same spectrograms, same class, same loop. One word changes. 0.86 instead of 0.11 — so the network is fine and the label is the problem." |
| 9.1 | no class weights | "Nearly balanced labels, so it barely matters here. On the parent's label it is what stops the collapse to `hungry`." |
| 9.2 | wider network | "Four times the parameters. If capacity were the limit, this is where it would show." |
| 9.3 | random split | "The split most papers on this corpus use. The same phone lands on both sides and the score goes up — the network recognises the baby, not the cry." |

**If you are asked to change something live:** `EPOCHS`, `LR` and `channels` are arguments
of `train_model(...)` at the top of section 6. `train_model("results/03b_folds.csv", "test",
epochs=5)` runs in well under a minute.

**The numbers the notebook prints live** (one fold, one seed, L4, ~2 minutes) and how they
relate to the committed study (5 folds × 3 seeds):

| run | notebook, fold 0 | committed study | say |
|---|---:|---:|---|
| parent's label | 0.086 | 0.108 ± 0.011 | "one fold; fold sd is 0.028, so this is the same result" |
| expert's label | 0.853 | 0.863 ± 0.002 | "same" |
| expert, no class weights | 0.842 | — | "nearly balanced labels, so weights barely matter here" |
| expert, 4× wider net | 0.854 | — | "capacity is not the limit" |
| parent, random split | 0.157 vs 0.086 | +0.054 in the full study | "+0.071 from 87 shared phones — the leak, live" |

An untrained network scores 0.025, and the majority baseline is 0.111 — both worth pointing at.

## Tensor shapes — know these cold

**What the Dataset returns vs what the model gets.** `__getitem__` returns **3 axes** per
clip; the DataLoader adds the 4th when it stacks a batch. Nobody writes the batch axis by
hand.

```python
return torch.from_numpy(crop).unsqueeze(0), int(self.y[i])   # (1, 64, 501) per clip
#                             ^^^^^^^^^^^^ adds the CHANNEL axis, not the batch axis
```

```
one batch: torch.Size([32, 1, 64, 501])     <- the DataLoader stacked 32 of them
```

`Conv2d` wants `(batch, channels, height, width)`. The trap: `unsqueeze(0)` here adds
**channels**; the identical-looking `model(x.unsqueeze(0))` elsewhere adds **batch**. Same
call, different axis, different place.

**The input axes:**

| axis | value | meaning |
|---|---|---|
| 0 | 32 | batch — 32 clips at once |
| 1 | 1 | channels — one, like a greyscale image |
| 2 | 64 | **frequency** — 64 mel bands |
| 3 | 501 | **time** — 501 frames at 10 ms = 5.0 s |

**Through the network** (`padding=1` keeps the size, `MaxPool2d(2)` halves both axes):

```
input          (32,  1, 64, 501)
block 1 ->     (32, 16, 32, 250)
block 2 ->     (32, 32, 16, 125)
block 3 ->     (32, 64,  8,  62)
block 4 ->     (32, 64,  4,  31)
mean  ->       (32, 64)        average over the whole 4x31 map
amax  ->       (32, 64)        the single strongest response
cat   ->       (32, 128)
head  ->       (32, 8)         one score per class
```

**Where 61,432 parameters come from:**

```
conv1   1x16x3x3 =    144      BatchNorms  2x(16+32+64+64) =   352
conv2  16x32x3x3 =  4,608      head        128x8 + 8       = 1,032
conv3  32x64x3x3 = 18,432
conv4  64x64x3x3 = 36,864      total                        61,432
```

No bias in the convolutions (`bias=False`): the BatchNorm straight after has its own shift,
so a bias there would be redundant.

**And the preprocessing is not the network's job.** Sound becomes a log-mel spectrogram in
`scripts/03_features.py`, cached once. The CNN only ever sees the finished tensor. Say
*spectrogram*, never *audiogram* (that is a hearing test).

### If a live run prints something above 0.111 on the parent's label

It can. The identical notebook, same seed, same fold gave **0.086 on a Colab L4 and 0.170
on the laptop** — GPU-level numerical differences compound over 40 epochs, and on a task
with no signal the endpoint wanders. The expert's label was stable: 0.853 and 0.860.

**That is the answer, not an excuse:** a single fold on a single seed means nothing here,
which is exactly why the study reports **5 folds × 3 seeds with the standard deviations
separated** (0.108 ± 0.011 seed, fold sd 0.028). If a live number looks high, point at the
per-class F1 underneath it — one class works, seven are at zero — and at balanced accuracy
against chance.

Run the demo from the **executed Colab notebook**. The laptop took 103 minutes for the first
run; the L4 takes 20 seconds.

## What F1 is made of

**Precision** — of the clips the model *called* `tired`, how many really were tired?
**Recall** — of the clips that really *were* tired, how many did it find?
**F1** = the harmonic mean of the two: `2PR / (P+R)`.

Harmonic, not ordinary, because it punishes a lopsided model: call everything "tired" and
recall is 1.0 while precision is near 0 — an ordinary average says 0.5, F1 says almost 0.

**macro-F1** — F1 per class, then a plain average; eight classes, each worth 1/8.
**weighted F1** — the same per-class F1s averaged by class size.

`hungry` is 742 of 928 clips and its F1 is 0.871, so weighted F1 would be mostly that one
number: a healthy-looking score for a model that fails on seven classes out of eight.
**Weighted F1 is accuracy wearing a disguise.**

> "Macro-F1 asks whether the model works for every class; weighted F1 asks whether it works
> for most clips — and in this dataset most clips are one class."

**Balanced accuracy**, printed beside it, is the mean per-class recall: chance is 1/8 = 0.125
for the parent's label, 0.5 for the expert's.

## The story in five sentences

1. Parents tag their own recording with **why** they think the baby is crying — a guess,
   made before they find out.
2. On an honest split, no model gets near that label: best **0.151** macro-F1 against a
   majority baseline of **0.111**, and that 0.151 is one class out of eight working.
3. The same clips carry a second label I recovered — **did an expert accept this
   recording** — and the same code on the same folds reaches **0.895**.
4. So the pipeline works and the encoder is fine: **the ceiling is the parent's label**.
5. A careless clip-level split would have inflated the hopeless task by up to **+0.084**
   and the learnable one by at most **+0.018** — leakage fills the vacuum where there is
   no real signal.

## The numbers (macro-F1, grouped 5-fold, 3 seeds)

| model | trained params | parent's label | expert's label |
|---|---:|---:|---:|
| majority class | — | 0.111 | 0.339 |
| MFCC stats → logistic regression | — | 0.093 | 0.818 |
| A: CNN from scratch, default | 61,432 | 0.108 ± 0.011 | 0.863 ± 0.002 |
| A: CNN from scratch, tuned | 61,432 / 241,122 | 0.110 ± 0.009 | 0.858 ± 0.005 |
| B: frozen AST + linear probe | 6,152 / 1,538 | 0.093 ± 0.001 | 0.889 ± 0.002 |
| **B: frozen AST + MLP head, tuned** | 99,464 / 98,690 | **0.151 ± 0.014** | **0.895 ± 0.002** |

AST itself: **86,187,264 parameters, frozen**. Chance level: 0.125 (8 classes) / 0.500 (2).

**Leak** = what a random clip-level split would have added:

| | MFCC | A default | A tuned | B probe | B MLP tuned |
|---|---:|---:|---:|---:|---:|
| parent's label | +0.045 | +0.054 | +0.011 | +0.031 | **+0.084** |
| expert's label | +0.011 | +0.001 | +0.013 | +0.018 | +0.017 |

**Per class, best model, parent's label** (why 0.151 is nothing):
hu 0.871 (n=742) · dc 0.194 (38) · ch 0.118 (12) · bp 0.098 (27) · ti 0.092 (54) ·
bu / lo / sc 0.000 (17 / 23 / 15). Balanced accuracy 0.154 against chance 0.125.

## Corpus facts worth knowing by heart

- 1,128 uploads → 1,126 well formed (2 malformed names, reported) → 1,122 kept
  (4 clips under 1 s dropped, all from one contributor, all tagged `tired`).
- **411 app instances**; 86.9 % of clips come from an instance that uploaded more than one.
- Reason task: **928 clips, 8 classes** (194 `don't know` excluded). `hungry` = 742.
- Expert task: **890 clips**, 457 accept / 433 reject, 374 instances.
- Android = 8 kHz AMR (712 clips), iOS = 16 kHz (414). Platform predicts the label,
  χ² = 46.6, p = 1.8e-07 → everything band limited to 4 kHz.
- Random-split control: **87–107 of ~379 app instances** on both sides.
- Search: **54 configurations**, chosen on validation only; choosing honestly cost at most
  **0.014** macro-F1.

## The eight questions, with answers

**1. 0.151 beats the 0.111 baseline. Why call it negative?**
Three reasons. Per class it is 0.871 on `hungry` and 0.00–0.19 on the other seven — the
model says "hungry" well and nothing else. Balanced accuracy is 0.154 against 0.125
chance. And fold sd is 0.036, so the gap is about 2.5 standard errors; I ran no
significance test and would not trust one over 5 correlated folds. The same model gains
+0.084 from leakage — four times what it gains honestly.

**2. You band limited to 4 kHz, then used a full-band pretrained encoder. Crippled it?**
Yes, deliberately, and I say so. Native sample rate identifies the platform perfectly and
platform predicts the label (p = 1.8e-07), so a 16 kHz model could score above chance on
the empty upper band alone. I kept the leakage control and lost some bandwidth. Model B's
numbers are therefore a **lower bound** on what AST could do.

**3. How do I know you didn't tune on test?**
`07_search.py` prints the validation and test score of all 54 configurations and marks the
one it chose. It is chosen on validation and it is **not** the best test score in the grid.
The cost of that discipline is printed too: at most 0.014.

**4. Isn't the expert label just recording quality?**
Partly, and I state it as a threat to validity — the group did not record *why* they
dropped a clip. But the comparison only needs a **reliable label on the same audio**, and
acceptance is a property of the audio. It is not a cry-classification result and I do not
present it as one.

**5. Why is a frozen encoder a deep learning project?**
Model A is a CNN of my own design, trained from random init, and it is in every table.
Model B's freezing is the experiment: a linear probe measures what the pretrained
representation *already contains*, which is the standard transfer protocol. Fine-tuning
86 M parameters on 740 clips would measure memorisation.

**6. Why is your accuracy below published work?**
Published accuracy on this corpus is mostly a majority-class artefact under a clip-level
split. Saying "hungry" every time gives 79.6 % accuracy and macro-F1 0.111. My random-split
control measures exactly what that split is worth: up to +0.084.

**7. Did you clean the data until it worked?**
Four clips removed, every filename printed, the affected class named, and the threshold
sensitivity at 0.5/1/2/3/5 s published. `don't know` is excluded because it is the absence
of a label; that it is 17.2 % of the corpus is itself a finding.

**8. Why didn't you fine-tune AST?**
86 M parameters against ~740 training clips. And the prediction is in the report: it would
raise the expert label a little and move the parent label not at all, while the
random-split inflation grows — because capacity exploits leakage faster than it learns.

## If you blank

Point at the first figure and say: *"Same audio, same folds, same metric, same code. Left
panel 0.15, right panel 0.90. The only thing that changed is who wrote the label."*
