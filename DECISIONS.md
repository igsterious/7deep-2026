# Decision log

One entry per design decision: what, why, and the question an examiner would ask.
Append-only — when a decision changes, add an entry that supersedes it.

Before the defence: answer each **Defence** line out loud without looking.
Anything you can't answer is a gap worth closing.

**DECIDED** · **PROVISIONAL** (revisit) · **OPEN** (not yet decided)

---

## D0 — Nothing goes in that can't be defended
**DECIDED** · 2026-12-09 · Igor

Code written to be read: explicit names, comments saying *why*, tensor shapes next
to the operations that change them. One idea per commit.

**Why.** The binding constraint is not compute or typing speed but how long it takes
to own the work. Fewer things built, each understood — that's the intended trade.

---

## D1 — Dataset: donateacry corpus
**DECIDED** · 2026-12-09 · Igor

<https://github.com/gveres/donateacry-corpus> — 1,126 well-formed clips, 411 app
instances, ODbL.

**Why.** Five of the practical data problems the assignment names, in 164 MB: class
imbalance, self-reported labels, a grouping unit that leaks, device heterogeneity,
very little data. Audio is also a modality nobody else in the room is using.

**Rejected.** WMT24 translation quality (Igor: no translation topics). KonIQ-10k
(images again, no grouping unit). DCASE (300-400 MB/machine, harder framing).
Open Power System Data (last release 2020).

**Defence.** *Why not a standard benchmark?* A clean benchmark makes the leakage
experiment — the central result — impossible.

**Evidence.** `python -I scripts/00_inspect_corpus.py data`

---

## D2 — Start from the raw buckets, not the "cleaned" subset
**DECIDED** · 2026-12-09

Source of truth is the two upload buckets (1,126 clips). The KTH cleaned subset
(457 WAVs) is kept only for comparison with published work.

**Why.** The cleaned subset embeds three decisions we'd have to defend as ours:
it dropped four of nine reason classes, merged cold/hot into discomfort, resampled
to 8 kHz — and reorganising into class folders discards the age and gender
metadata the study depends on. Raw is 2.5x the data and every choice stays ours.

**Cost.** We inherit the junk KTH removed by hand: white noise, chatter, adults
imitating cries. Documented, not hidden.

---

## D3 — Primary task: age band, not cry reason
**SUPERSEDED by D13** · 2026-12-09

5 classes: 0-4 wk 37.0 % · 2-6 mo 30.1 % · 7 mo-2 yr 19.4 % · 4-8 wk 9.6 % · 2 yr+ 3.8 %.

**Why.** The parent *knows* the age; the reason is their guess (the README calls it
the "suspected reason"). The vocal tract grows over the first two years, so there is
a real acoustic mechanism to learn. Majority baseline 37.0 % on age vs 65.9 % on reason.

**Rejected.** 5-way reason on the cleaned subset — the Kaggle version. 457 clips,
8 examples in one class, 83.6 % majority baseline, nothing moves all week.

**Defence.** *Isn't age odd to predict from a cry?* It's the one variable here with
a known physical mechanism and a reliable label.

**Risk.** If age also fails to clear the grouped baseline, the project is all
negative results — still complete, but weaker. Checked first, cheaply.

---

## D4 — Second task: cry reason, as the honest negative
**SUPERSEDED by D13** · 2026-12-09

Same architecture, same audio, same split, 9-class reason label.

**Why.** Two tasks over identical audio differing only in *label reliability*
isolates label quality from model capacity.

**Hypothesis.** Age clears its grouped baseline by a margin reason does not.

**Defence.** *Isn't that a failed experiment?* It's the measurement the second task
exists to make, predicted in advance.

---

## D5 — Control task: gender, as a leakage detector
**DECIDED** · 2026-12-09

Train the same pipeline on gender; treat a good score as a **bug report**.

**Why.** Infants have no pre-pubertal vocal dimorphism, so a correct pipeline should
sit near the majority baseline. If it doesn't, something is leaking — most likely the
model recognising individual babies rather than cries.

**Defence.** *How do you know your pipeline isn't leaking?* The task that should be
unlearnable is unlearnable under the grouped split, and becomes learnable under the
random split.

**Caveat.** Gender is self-reported and the corpus is 61 % male — a smoke alarm,
not a proof.

---

## D6 — Split on app-instance UUID, grouped k-fold
**DECIDED** · 2026-12-09

No contributor on both sides. Grouped k-fold on the dev data, not one split.
Random clip-level split reported alongside as a control.

**Why.** Measured: 411 instances for 1,126 clips, 263 contributed more than one,
one contributed 25 — **86.9 % of clips come from an instance that uploaded others**.
A random split puts the same baby, same phone, minutes apart, on both sides. The
assignment names this failure mode and recommends grouped k-fold for small data.

**Expected.** The random split inflates everything, and inflates gender most, because
gender has no real signal to find.

**Defence.** *Why k-fold?* 52 minutes of audio means one test fold concludes nothing;
fold variability and seed variability must be reported separately.

---

## D7 — Macro-F1 and balanced accuracy, never plain accuracy
**DECIDED** · 2026-12-09

Accuracy appears only beside the majority baseline, to show why it's useless.

**Why.** "Hungry" every time scores 65.9 %; "0-4 weeks" every time scores 37.0 %.
Accuracy rewards a model that has learned nothing.

**Defence.** *Why is your accuracy below published work?* Published accuracy here is
largely a majority-class artefact under a random split — which D6 measures.

---

## D8 — Malformed data documented, never silently dropped
**DECIDED** · 2026-12-09

Two malformed iOS names (double UUID, `.caf.caf`) are reported and named in the
report. Any later exclusion is counted and published.

**Why.** "n = 1,126 of 1,128, here's why" is evidence of care. A silent drop is what
an examiner finds when they recompute your numbers.

---

## D9 — Sample rate and conversion
**OPEN** · needs deciding before any model runs

Raw is AMR (`.3gp`) and Core Audio (`.caf`); the cleaned subset is 8 kHz WAV.
Pretrained encoders expect 16 kHz, and upsampling doesn't restore the missing band.
Resample for compatibility, or stay at 8 kHz and give up most pretrained encoders?

**Blocked on** `ffmpeg` — absent locally, present in Colab. Native rates unknown
until decoded.

---

## D10 — Model A and Model B
**OPEN**

Deliberately not decided before the data is converted and a baseline exists.
Leaning: A = small CNN over log-mel from random init; B = pretrained audio encoder
with a trained head, frozen vs fine-tuned as the comparison. Not committed.

---

## D11 — Where the compute runs
**SUPERSEDED by D12** · 2026-12-09

Must run end to end on the local T550. Colab Pro (A100) for conversion (needs
`ffmpeg`) and fine-tuning. Code lives here and is cloned into Colab; notebooks stay thin.

**Why.** A dead Colab session must never take the project with it.

---

## D13 — Cry reason is the headline task; age is the contrast (supersedes D3, D4)
**DECIDED** · 2026-12-09 · Igor

Three tasks over identical audio, identical model, identical split:

| task | classes | n | majority baseline | role |
|---|---|---|---|---|
| **cry reason** | 8 (9 minus `dk`) | 932 | 79.6 % | headline |
| age band | 5 | 1,126 | 37.0 % | contrast |
| gender | 2 | 1,126 | 61.1 % | leakage control |

**Why reason leads.** It is what the corpus was built for and what an audience
actually wants to know. Igor is right that messy is welcome — the assignment says so
in as many words. My earlier ordering put age first to guarantee something worked;
that is a safer project but a duller one, and it buries the interesting question.

**Why age stays.** It is what turns a weak result into a measurement. Identical
audio and architecture, two labels of different reliability: if age is predictable
and reason is not, the ceiling is **label quality, not model capacity**. Without
the contrast, a poor reason score is just a poor score.

**Thesis.** You mostly cannot tell why a baby is crying from the sound — and the
contrast with age shows the limit is in the labels, not the model.

**One precision on "messy is fine".** Messy is fine; *underpowered* is a different
problem. Five reason classes have under 30 examples spread over 411 contributors,
so under grouped k-fold a fold may hold two or three of them. The fix is honest
reporting — per-class support beside every per-class F1, and no claim a class with
12 examples cannot support — not cleaning the data.

**`dk` excluded from the headline task.** "Don't know" is the absence of a label,
not a cry type; training a classifier to predict it models parent behaviour, not
acoustics. The 9-class number is reported as a secondary row, and the fact that
**17.2 % of labels are explicit non-answers** is itself a finding about label
quality. Overrule this if you want 9 classes as the headline — both numbers cost
the same.

**Defence.** *Why not just use the cleaned 5-class version?* It merges cold/hot
into discomfort and drops lonely and scared without measuring the effect, and it
discards the age and gender metadata the contrast and the control depend on.

---

## D12 — Colab is the primary environment (supersedes D11)
**DECIDED** · 2026-12-09 · Igor

The pipeline runs in Colab Pro on the A100. No requirement that it run on the
local T550.

**Why.**  is already there, the A100 removes every compute question, and
96 MB of audio is trivial to fetch into a session. The T550 floor was buying
insurance against a risk that is better handled directly (below).

**What actually protects us from a lost session.** Not local execution — code lives
in git, and every artifact that costs more than a minute to recreate (converted
audio, cached features, result CSVs, checkpoints) is written to Drive, never to the
session disk. A dead session then costs minutes, not work.

**What is kept from D11.** The repo stays plain runnable scripts, cloned into Colab
by a thin notebook. Not because of the T550, but because requirement 10 asks for a
reproducible repo with reproduction steps, and *"it only runs in my Colab"* is a bad
answer at a defence.

**Reported hardware** (requirement 9) is therefore the Colab A100.

---

## D14 — One decoder (PyAV), and a 4 kHz band limit for every clip (resolves D9)
**DECIDED** · 2026-12-10

Measured first, over all 1,126 well-formed uploads, decoding nothing:

| platform | codec | native rate | clips |
|---|---|---|---|
| android | amrnb | **8 000 Hz** | 712 |
| ios | adpcm_ima_qt | **16 000 Hz** | 414 |

Native rate is a *perfect* proxy for platform. Output format: mono 16-bit WAV,
band limited to 4 kHz, then resampled to 16 kHz.

**Why band limit.** An 8 kHz recording carries nothing above 4 kHz. Hand a model
16 kHz audio and it can separate Android from iOS by the empty upper band alone —
and platform predicts the label (D16). Forcing every clip down through 8 kHz and
back removes that channel: iOS loses the band it had, Android is unchanged, and
both then look the same to the model.

**Why 16 kHz output anyway.** Every pretrained encoder considered for model B
(AST, wav2vec2, BEATs) expects 16 kHz. The rate makes the tensor the right shape;
after the band limit it adds no information, and the report says so.

**Why PyAV instead of the ffmpeg binary.** PyAV *is* ffmpeg — the same libraries
through a Python API — so one code path produces identical audio on Windows,
where no system ffmpeg exists, and in Colab. Two backends would have meant two
sets of numbers to defend. Conversion of all 1,126 clips takes 35 s locally.

**Defence.** *Why throw away half your bandwidth?* Because 63 % of it existed on
only 37 % of the clips, and that 37 % is not a random sample of the labels.

**Evidence.** `results/01_measure.txt`, `results/01_conversion_report.txt`

---

## D15 — Clips shorter than 1 s are dropped, named, and counted
**DECIDED** · 2026-12-10

Four clips of 1,126 are under 1 s against a median of 6.96 s — two of them
**4 milliseconds** long. All four come from **one** app instance, and all four
carry the label `ti` (tired). Class `ti`: 58 → 54 clips. Kept: 1,122.

**Why.** Models take a fixed input window, so a 4 ms clip would be padded to
seconds of silence labelled "tired" — label noise we would be manufacturing
ourselves. The threshold sensitivity (0.5/1/2/3/5 s) is printed in the report so
the choice can be checked rather than taken on trust.

**Defence.** *Did you clean the data until it worked?* The rule removes four
clips, is published with every filename, and the affected class is named.

**Evidence.** `results/02_eda.txt` Q1

---

## D16 — Platform is a second leakage channel; age is free of it
**DECIDED** · 2026-12-10

Chi-square of platform against each label, on the 1,122 kept clips:

| label | chi² | dof | p | verdict |
|---|---|---|---|---|
| reason | 46.6 | 8 | 1.8e-07 | **not independent** |
| gender | 6.2 | 1 | 0.013 | not independent |
| age | 5.5 | 4 | 0.24 | independent |

iOS is 36.5 % of the corpus but 65 % of `ti` and 63 % of `bp`; Android is 87 % of
`sc` and 83 % of `ch`.

**Why it matters.** Baby identity (D6) was the leak we expected. This is a second,
independent one: a model that can hear *which phone* recorded a clip can beat
chance on the reason label without hearing the cry. D14 closes it at the signal
level; the random-split control measures what it was worth.

**Why it strengthens D13.** The contrast task is the one label platform does *not*
predict (p = 0.24). So "age is learnable, reason is not" cannot be explained away
as a platform artefact — if anything the confound favours reason.

**Evidence.** `results/02_eda.txt` Q2, `results/figures/02_platform_confound.png`

---

## D17 — The thesis is measurable before any network is trained
**DECIDED** · 2026-12-10

Grouped 5-fold, MFCC statistics → logistic regression, macro-F1 (mean ± sd over
folds), against the majority-class baseline:

| task | split | macro-F1 | majority | balanced acc | chance |
|---|---|---|---|---|---|
| **reason** (headline) | grouped | **0.093 ± 0.019** | 0.111 | **0.112** | 0.125 |
| reason | random | 0.138 ± 0.028 | 0.111 | 0.211 | 0.125 |
| **age** (contrast) | grouped | **0.246 ± 0.038** | 0.108 | **0.274** | 0.200 |
| age | random | 0.275 ± 0.021 | 0.108 | 0.308 | 0.200 |
| **gender** (control) | grouped | 0.454 ± 0.027 | 0.379 | **0.455** | 0.500 |
| gender | random | 0.524 ± 0.023 | 0.379 | **0.529** | 0.500 |

Three readings, none of which needed a neural network:

1. **Reason sits at chance** under an honest split — 0.112 balanced accuracy
   against 0.125 chance. Per-class F1 is 0.00–0.08 for every class but `hungry`.
2. **Age clears chance on identical audio, identical features, identical folds**
   (0.274 vs 0.200; macro-F1 2.3× its majority baseline). The difference between
   the two tasks is the label, not the model.
3. **The leakage control fires exactly as D5 predicted.** Gender is at chance
   grouped (0.455) and above chance random (0.529). The thing that should be
   unlearnable is unlearnable — until the split lets contributor identity in.

**What this changes for models A and B.** Their job is no longer "get a good
score". It is to answer whether capacity changes any of these three readings. A
network that also sits at chance on reason while clearing it on age makes the
label-quality conclusion much stronger than a single model could.

**Risk acknowledged.** If A and B both land at chance on reason, the headline
result is negative. That was predicted in D13 and D4 before it was measured, and
the contrast and the control are what turn it into a measurement.

**Evidence.** `results/04_baseline.txt`, `results/04_baseline.csv`

---

## D18 — The splits are a committed file, not a function call
**DECIDED** · 2026-12-10 · Igor

`scripts/03b_make_folds.py` builds the folds once and writes `results/03b_folds.csv`
(9,280 rows: one per split mode × fold × clip, with the clip's role). It is committed.
Every other script reads it, and none may build a split of its own.

**Why.** `StratifiedGroupKFold` with a fixed seed is reproducible on one machine but
not across scikit-learn versions. The same data and the same seed gave **laptop fold 0
= 604/140/184** and **Colab fold 0 = 658/91/179**. Numbers from the two machines were
not comparable and nothing in the code said so. Found on 10 Dec by Igor asking whether
the split had been done, four days before the defence.

**What it also buys.** The seed passed to model A now varies only weight initialisation
and the random crops — never the data. Fold variability and seed variability are
therefore separable, which is what requirement 8 asks for.

**Verified.** `scripts/check_splits.py` reads the committed file (not a rebuilt one)
and checks four things: the fold file and the manifest name the same clips; no app
instance sits on two sides under the grouped split; every clip is test exactly once;
every test fold contains all 8 classes. It passes, and it is the first thing to re-run
before the defence.

**A number worth a slide.** The same check on the random-split control: **87–107 of 379
app instances appear in both training and test**. That is the leak, counted.

**Defence.** *How do I know your test data was never trained on?* The split is a file
in the repository with a commit hash, written before any model ran, and a checker that
reads that file rather than rebuilding it.

**Evidence.** `results/03b_folds.csv`, `scripts/check_splits.py` output

---

## D19 — Model B is a frozen AST encoder with a linear probe on top
**DECIDED** · 2026-12-11 · Igor

Model B is `MIT/ast-finetuned-audioset-10-10-0.4593` — the Audio Spectrogram
Transformer, **86,187,264 parameters**, pretrained on AudioSet (~2 M ten-second
YouTube clips, 527 sound-event classes). The encoder is **frozen**. The only trained
part is a single linear layer, 768 → 8, **6,152 parameters**.

**Why AST and not a speech encoder.** The alternative was wav2vec2-base (960 h of adult
read speech). Its representation is tuned to phonetics, and an infant cry has no
phonemes. AST was trained to answer *what event is making this sound*, and one of its
527 labels is "Baby cry, infant cry" — so the encoder provably saw infant crying during
pretraining. If the reason for a cry is recoverable from sound at all, features good
enough to find crying in a YouTube soundtrack are the reasonable place to look. A
negative result from AST therefore says more than a negative result from an encoder that
had never heard a baby. YAMNet (3.7 M, also AudioSet) was the lighter fallback and was
not needed.

**Why frozen.** Fine-tuning 86 M parameters on ~740 training clips would memorise them.
The honest question is what the pretrained representation *already* contains, and a
linear probe on frozen features is the standard protocol for asking it — which also
makes the number comparable to how other people report transfer results.

**Why `pooler_output` and not our own pooling.** That vector — the mean of the CLS and
distillation tokens after the final layer norm — is exactly what AST's own AudioSet
classifier reads. Taking it reads the representation at the point the pretrained task
read it, instead of inventing a pooling over the 1,214 patch tokens.

**Two mismatches, stated before they are discovered.**
1. *Band.* Every clip is forced through a 4 kHz band limit (D14), because native sample
   rate identifies the platform and platform predicts the label (p = 1.8e-07). AST was
   pretrained on full-band 16 kHz audio, so its mel bins above 4 kHz now carry only the
   resampler's floor. We kept the leakage control and accepted the mismatch; the other
   way round, model B could score on a platform fingerprint.
2. *Length.* AST expects 10.24 s; our clips are ~7 s. Default `--fill pad` lets AST's own
   feature extractor pad, which is what it saw on short AudioSet clips. `--fill tile`
   repeats the clip, which is what model A does. Both are implemented, so the difference
   is measurable rather than assumed.

**What is shared with the other models on purpose.** The committed folds (D18), the
metric (D7), inverse-frequency class weighting, no epoch selection, and a scaler fitted
inside each training fold. **What necessarily differs:** model A sees a fresh random 5 s
crop every epoch, model B sees one fixed vector per clip, because the encoder ran once.
That asymmetry favours B on cost and A on augmentation; it belongs in the report, not
hidden.

**Cost, honestly.** The head trains in seconds, but the encoder forward pass is the real
inference cost of model B and is reported as such.

**Defence.** *Why this pretrained model?* Because its training labels include infant
crying, which is the one thing a cry classifier needs its features to be sensitive to.
*Why didn't you fine-tune it?* 86 M parameters against 740 clips; the probe measures the
representation, fine-tuning would measure memorisation.

**Evidence.** `scripts/06a_embed_ast.py`, `scripts/06_model_b.py`,
`results/06a_embed_ast_pad.txt`, `results/06_model_b.csv`

---

## D20 — A second label layer: the expert's verdict, recovered by filename matching
**DECIDED** · 2026-12-11 · Igor

The corpus ships twice. The two upload buckets hold all 1,128 clips as the parents
tagged them; `donateacry_corpus_cleaned_and_updated_data` holds the 457 the KTH research
group kept after listening. The cleaned files kept their original filenames, so matching
stems recovers a label nobody published as a label: **did an expert accept this
recording?**

**Why this exists.** The reason task came out at chance (D17, model A 0.108 against a
0.111 majority baseline, model B 0.093). A negative result is only a measurement if the
same pipeline can be shown to work on the same audio. This is that demonstration, and it
costs no new data: identical clips, identical features, identical split unit, identical
metric — one different label.

**The task.** 890 clips, 457 accept / 433 reject, 374 app instances. Majority share
0.513, so unlike the reason task (80 % `hu`) the classes are nearly balanced and
balanced accuracy is readable directly.

**What the label is not.** KTH did not record *why* each clip was dropped: it may be
silence, room noise, distortion, a non-cry vocalisation, or a cry whose tag they
disbelieved. So the label means "would an expert accept this recording into a cry
corpus", not "is this a cry". That has to be said on the slide; the task is still well
posed, because acceptance is a property of the audio.

**The confound, and how it is removed.** KTH abandoned three parent classes wholesale —
`dk` (194 clips), `lo` (23), `sc` (15) all kept 0 % — so corpus-wide, "rejected" would
partly mean "belongs to a class KTH gave up on", a property of the tag rather than of the
sound. Those three classes are excluded. Within the six KTH retained, acceptance runs
41 %–59 %, so the parent's tag does not predict the verdict.

**Its own fold file.** `results/03b_folds_quality.csv` (8,900 rows), built by the same
`03b_make_folds.py` and committed, because the two tasks do not cover the same clips and
reusing the reason folds would score on clips that were never in them. `check_splits.py`
passes on it: zero instance overlap under the grouped split, every clip tested once.
Found while adding it: the checker had the task hardcoded to `reason`, so it was
validating the new folds against the wrong label column — fixed, and the task is now an
argument.

**Result.** Grouped split, macro-F1: majority 0.339, MFCC+logreg **0.818 ± 0.025**,
frozen AST probe **0.889 ± 0.002**. The random-split control adds only +0.011 and +0.019
here, against +0.045 and +0.031 on the reason task.

**Why that last number matters most.** A careless split inflates a task the model cannot
learn and barely touches one it can. The leak was filling a vacuum. That is the cleanest
evidence that the grouped split is doing real work and that the reason result is a
property of the labels, not a broken pipeline.

**And the pretrained encoder finally earns its keep.** AST beats MFCC statistics by
+0.071 here after matching them exactly (0.093) on the reason task. Pretraining helps
when there is something in the audio to find.

**Defence.** *Isn't your model just broken?* Same code, same clips, same folds, same
metric: 0.889 on the expert label, 0.108 on the parent label. The pipeline works; the
parent's label does not carry the information.

**Evidence.** `scripts/02b_kth_label.py`, `results/02b_kth_label.txt`,
`results/04_baseline_quality.txt`, `results/06_model_b_quality.csv`,
`results/05_model_a_quality.csv`

---

## D21 — The search tunes on validation only, in two slices, and prices the discipline
**DECIDED** · 2026-12-12 · Igor

`scripts/07_search.py` runs 54 configurations — model A over lr x dropout and
lr x width (15 after de-duplicating the shared centre cell), model B over
lr x head x weight decay (12) — on **both labels**, grouped split only, seed 0.
The winner is the **best mean validation macro-F1**. Its test score is then the
reported one, and the best test score in the grid is printed next to it purely to
show what the discipline cost.

**Why slices and not a cube.** A full lr x dropout x width cube is 27 runs per label
for model A alone, and at ~70 s a run on an L4 that is an hour spent to move a number
by less than its own seed noise. Two slices through a common centre answer the two
questions that matter — *is the learning rate wrong?* and *is the model too small?* —
and the width slice spans 15,354 to 241,122 parameters, a 16x range, so
"your model was too small" is testable rather than arguable.

**Why validation only, and why that is not obvious.** The epoch-level finding from
model A was that validation score is *negatively* correlated with test score within a
run (r = -0.45), which is why no model anywhere in this project selects an epoch. At
the **configuration** level the opposite holds: rank correlation between validation and
test across the grid is **+0.47 to +0.78**. So validation is noise for picking a moment
and informative for picking a setting, and the search uses it only for the second.

**Cost of honesty**, chosen test minus best test in the grid: +0.000 (quality/A),
-0.003 (quality/B), -0.014 (reason/A), +0.000 (reason/B). Picking on validation cost
at most 0.014 macro-F1 — less than the seed spread — which is the number to quote if
anyone suggests the honest protocol is expensive.

**Why tuning on the grouped split only.** The random split is the leakage control, not
a condition to optimise. Tuning there would be tuning on the leak.

**The four winners**, re-run with three seeds as `08_tuned_*`:
A/reason lr 1e-4, dropout 0.5, width 16-32-64-64 · A/quality lr 1e-3, dropout 0.3,
width 32-64-128-128 · B/reason lr 1e-3, MLP head, wd 0.01 · B/quality lr 3e-4, MLP head,
wd 0.01.

**Defence.** *How do you know you didn't tune on the test set?* The script prints the
test score of every configuration and the one it chose; the chosen one is not the best.

**Evidence.** `results/07_search.txt`, `results/07_search.csv`, `results/08_tuned_*`

---

## D22 — The tuned model clears the baseline on the parent's label, and that changes the wording, not the thesis
**DECIDED** · 2026-12-12 · Igor

The best configuration found by the search — frozen AST + a 99,464-parameter MLP head —
scores **0.151 ± 0.014 macro-F1** on the parent's reason label against a majority
baseline of 0.111. Every earlier model sat on the baseline (A 0.108, probe 0.093). The
claim "the reason task is at chance" is therefore too strong and has been changed
everywhere to **"barely above the baseline, and only on one class"**.

**Why it is not a result worth celebrating.** Three readings of the same run:

1. **Per class.** F1 is 0.871 on `hu` (n=742) and 0.00-0.19 on the other seven.
   Balanced accuracy is 0.154 against a chance level of 0.125. The model has learned
   to say "hungry" well and nothing else.
2. **Against its own noise.** Fold sd is 0.036, so the standard error over 5 folds is
   about 0.016 and the gap to the baseline is 0.040 — roughly 2.5 standard errors, with
   **no significance test run**. It is a trace, reported as a trace.
3. **Against the leak.** This row has the **largest random-split inflation in the whole
   project, +0.084**. The same capacity that found a little signal found a lot more
   contributor identity. Capacity exploits leakage faster than it learns the task.

**What it does not change.** On identical audio, identical folds, identical metric and
identical code, the same model scores **0.895 on the expert's label and 0.151 on the
parent's**. The pipeline is not broken, the encoder is not inadequate, and more capacity
is not the missing ingredient. The limit is the label.

**Defence.** *Isn't 0.151 above 0.111 a positive result?* It is above the baseline by
about two and a half standard errors on one of eight classes, and the same change in
capacity bought +0.084 of pure leakage under a careless split. I report it as the
ceiling of what the parent's tag supports, not as a working classifier.

**Evidence.** `results/09_results_table.md`,
`results/08_tuned_model_b_reason_per_class_seed0.csv`,
`results/figures/10_per_class.png`

---

## Licence
ODbL: attribution in README and report. The corpus README asks users to notify
`hello@newparentsapps.com` — drafted, not sent. Sending is Igor's call.
