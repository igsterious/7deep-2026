# Defence cheat sheet — 14 Dec 2026

One page. Everything here comes from `results/09_results_table.md`.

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
