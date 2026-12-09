# Decision log

Every design decision in this project, with the reason, the alternatives that were
rejected, and the form of the defence. Append-only: when a decision changes, add a
new entry that supersedes the old one rather than editing history.

**Why this file exists.** The assignment makes the student responsible for the
correctness of the solution and requires that they can defend the design and the
implementation. Decisions made in conversation evaporate; decisions written down
with their reasons survive to the 14th. This file is also the raw material for the
report's justification sections and for the defence questions — it is not overhead,
it is the first draft of two deliverables.

**How to use it before the defence.** Read the *Defence* line of each entry out
loud and answer it without looking. Anything you cannot answer is a gap to close
while there is still time.

Status key: **DECIDED** · **PROVISIONAL** (working assumption, revisit) · **OPEN** (not yet decided)

---

## D0 — Working method: nothing goes in that cannot be defended
**Status:** DECIDED · 2026-12-09 · Igor

**Decision.** Every step is documented with its reason as it is taken. Code is
written to be read: explicit names, no dense idioms, comments that say *why* rather
than *what*, tensor shapes written next to the operations that change them. One
idea per commit, with the reason in the commit message.

**Why.** The binding constraint on this project is not compute and not typing
speed — it is how long it takes to own the work well enough to defend it. The
assignment says so explicitly, and the defence is where a project assembled quickly
comes apart: not in the repository, which will look fine, but in the first question
about why the split is grouped or what the loss is comparing.

**Consequence accepted.** Fewer things get built, and each one is understood. That
is the intended trade, not a compromise.

---

## D1 — Dataset: the donateacry corpus
**Status:** DECIDED · 2026-12-09 · Igor

**Decision.** Infant cry audio from the Donate-a-cry campaign,
<https://github.com/gveres/donateacry-corpus>. 1,126 well-formed clips from 411 app
instances, ODbL licence.

**Why.** It carries five of the practical data problems the assignment names, in a
164 MB repository: severe class imbalance, self-reported and therefore noisy labels,
a grouping unit that creates real leakage, device heterogeneity across two upload
platforms, and very little data. Audio is also a modality nobody else in the room is
using — the two peer projects presented so far were both downloaded-image
classification, which the assignment names as not sufficient on its own.

**Rejected.** WMT24 en->cs translation quality (dropped on Igor's instruction: he does
not want to present translation work). KonIQ-10k image quality (good, but images
again, and no grouping unit). DCASE machine sound (strong, but 300-400 MB per machine
type and a harder unsupervised framing). Open Power System Data (last release 2020 —
a weak answer to "why this dataset").

**Defence.** *Why this dataset rather than a standard benchmark?* Because the
assignment asks for data with problems from practice and names exactly the five this
corpus has, and because a clean benchmark would have made the leakage experiment —
the central result — impossible.

**Evidence.** `python -I scripts/00_inspect_corpus.py data`

---

## D2 — Start from the raw upload buckets, not the "cleaned" subset
**Status:** DECIDED · 2026-12-09

**Decision.** Use `donateacry-android-upload-bucket` and
`donateacry-ios-upload-bucket` (1,126 clips) as the source of truth. The KTH
`donateacry_corpus_cleaned_and_updated_data` subset (457 WAVs) is kept for reference
and for comparison with published work, but is not the basis of the study.

**Why.** The cleaned subset embeds three decisions that someone else made and that
we would then have to defend as if they were ours: it dropped four of the nine reason
classes, merged cold/hot into discomfort, and resampled everything to 8 kHz. It also
discards the age and gender metadata by reorganising files into class folders. Taking
the raw buckets keeps every decision ours, and it is 2.5x more data.

**Cost accepted.** The raw buckets contain material the KTH group removed by hand —
white noise, babies chattering, adults imitating cries. We inherit that noise. It is
documented rather than hidden, and it is part of why the task is hard.

**Defence.** *Why not use the cleaned version everyone else uses?* Because its
cleaning decisions are undocumented in effect size, and because it throws away the
two label sets the study depends on.

---

## D3 — Primary task: infant age band, not cry reason
**Status:** DECIDED · 2026-12-09

**Decision.** The main supervised task is 5-class age band
(0-4 weeks 37.0 % · 2-6 months 30.1 % · 7 months-2 years 19.4 % · 4-8 weeks 9.6 % ·
over 2 years 3.8 %).

**Why.** Three reasons, in order of weight:
1. **The label is a fact the parent knows**, not a guess. Cry reason is the parent's
   *suspicion* about why the baby cried — the corpus README calls it the "suspected
   reason" — and there is no ground truth behind it.
2. **There is a physical mechanism to learn.** The vocal tract and larynx grow
   substantially over the first two years, so fundamental frequency and formant
   structure genuinely change with age. A model has something real to find.
3. **The class balance is survivable.** A majority-class baseline scores 37.0 % on
   age against 65.9 % on reason.

**Rejected.** 5-way cry-reason classification on the cleaned subset — the version
that exists on Kaggle in dozens of copies. 457 clips, one class with 8 examples, and
a majority baseline of 83.6 %. Nothing beats that meaningfully and the week produces
no movement.

**Defence.** *Isn't age a strange thing to predict from a cry?* It is the variable
in this corpus with a known physical mechanism and a reliable label, and the study is
about what this data can and cannot support — which is why reason is still in it, as
D4.

**Risk, stated in advance.** If age does not clear a baby-grouped baseline either,
the project becomes entirely negative results. That is still a complete project under
this assignment ("Neúspěšný experiment není neúspěšný projekt"), but it is a weaker
one. The check is cheap and comes first.

---

## D4 — Second task: cry reason, as the honest negative result
**Status:** DECIDED · 2026-12-09

**Decision.** Train the identical architecture, on the identical audio, with the
identical split, on the 9-class reason label. Report it as a result, not as a
failure.

**Why.** It converts the dataset's biggest weakness into the study's argument. Two
tasks over the same audio differ only in the *reliability of the label*; comparing
them isolates label quality from model capacity. This is a hypothesis with fair
conditions, which is exactly what the assignment asks a targeted experiment to be.

**Hypothesis.** Age will clear its grouped majority baseline by a margin that reason
does not, because the reason label carries no ground truth.

**Defence.** *Your reason model barely beats the baseline — isn't that a failed
experiment?* No: it is the measurement the second task exists to make, and it was
predicted in advance.

---

## D5 — Control task: gender, as a built-in leakage detector
**Status:** DECIDED · 2026-12-09

**Decision.** Train the same pipeline to predict the infant's gender, and treat a
good score as a **bug report**, not a result.

**Why.** Infants have no pre-pubertal vocal dimorphism, so cry acoustics should carry
essentially no gender information. A correctly grouped pipeline should therefore sit
near the majority baseline. If it does not, the pipeline is leaking — almost
certainly by letting a model recognise individual babies or recording conditions
rather than anything about the cry.

This gives the project a falsifiable check on its own correctness, which is rarer in
student work than a good accuracy number and much harder to argue with.

**Defence.** *How do you know your pipeline isn't leaking?* Because the control task
that should be unlearnable is unlearnable under the grouped split — and becomes
learnable under the random split, which is the measurement in D7.

**Caveat to state honestly.** Gender is self-reported and the corpus is 61 % male, so
the control is suggestive rather than conclusive; it is a smoke alarm, not a proof.

---

## D6 — Split unit: the app-instance UUID, with grouped k-fold
**Status:** DECIDED · 2026-12-09

**Decision.** Split on the app-instance UUID so that no contributor appears on both
sides. Because the dataset is small, use **grouped k-fold cross-validation** on the
development data rather than one fixed split. Report the random-clip-level split
alongside, as a control.

**Why.** Measured, not assumed: 411 instances for 1,126 clips; 263 instances
contributed more than one clip; one contributed 25; **86.9 % of all clips come from
an instance that also uploaded at least one other.** A random split therefore puts
clips of the same baby, on the same phone, recorded minutes apart, on both sides. A
model can score well by recognising the baby and the room.

The assignment names this failure mode directly — *"opakovaná měření téhož subjektu
nebo zařízení nesmějí nepozorovaně skončit ve všech množinách"* — and recommends
grouped k-fold for small datasets.

**Expected result.** The random split inflates every score, and inflates the gender
control most of all, because gender is the task with no real signal to find.

**Defence.** *Why k-fold instead of a single split?* 52 minutes of audio and 411
groups means one test fold is too small to conclude anything; the variability across
folds has to be reported separately from the variability across seeds.

**Evidence.** Q3 block of `scripts/00_inspect_corpus.py`.

---

## D7 — Metric: macro-F1 and balanced accuracy, never plain accuracy
**Status:** DECIDED · 2026-12-09

**Decision.** Headline metric macro-F1, with balanced accuracy and the per-class
confusion matrix. Plain accuracy is reported only next to the majority baseline, to
show why it is useless here.

**Why.** Predicting "hungry" every time scores 65.9 % on reason; predicting "0-4
weeks" every time scores 37.0 % on age. Accuracy rewards a model that has learned
nothing. Macro-F1 weights every class equally, which is what we actually care about.

**Defence.** *Why is your accuracy lower than published work on this corpus?*
Because published accuracy on this corpus is, in the main, a majority-class artefact
measured under a random split — which is the comparison D6 makes explicit.

---

## D8 — Malformed and junk data is documented, never silently dropped
**Status:** DECIDED · 2026-12-09

**Decision.** The two malformed iOS filenames (double UUID, doubled `.caf.caf`
extension) are reported in the inspection output and named in the report. Any clip
excluded later is counted and the count published.

**Why.** "n = 1,126 of 1,128" with a reason is evidence of care. A silent drop is
the thing an examiner finds by recomputing your numbers.

---

## D9 — Sample rate and audio conversion
**Status:** OPEN · needs deciding before any model runs

**The question.** The raw buckets are AMR (`.3gp`, Android) and Core Audio
(`.caf`, iOS); the cleaned subset is 8 kHz WAV. Pretrained audio encoders expect
16 kHz. Upsampling 8 kHz audio does not restore the missing band, so the choice is
between resampling everything to 16 kHz for compatibility and accepting that the
upper band is empty, or working at 8 kHz and giving up most pretrained encoders.

**Blocked on.** `ffmpeg`, which is not installed locally but is present in Colab.
The native sample rates of the raw files are unknown until they are decoded.

---

## D10 — Model A and Model B
**Status:** OPEN

Not yet decided, and deliberately not decided before the data is converted and the
first baseline exists. Current leaning: Model A a small CNN over log-mel
spectrograms from random initialisation; Model B a pretrained audio encoder with a
trained head, frozen versus fine-tuned as the comparison. Neither is committed.

---

## D11 — Where the compute runs
**Status:** PROVISIONAL · 2026-12-09

**Decision.** The pipeline must run end to end on the local machine (NVIDIA T550).
Colab Pro (A100) is used for audio conversion, which needs `ffmpeg`, and for
fine-tuning runs. Code lives in this repository and is cloned into Colab; notebooks
stay thin.

**Why.** A Colab session that dies must never be able to take the project with it.
Local is the floor, Colab is the ceiling.

---

## Obligations arising from the licence
The corpus is ODbL. Attribution is required in the README and the report, and the
corpus README asks users to notify `hello@newparentsapps.com`. That notification is
drafted but not sent — sending is Igor's decision.
