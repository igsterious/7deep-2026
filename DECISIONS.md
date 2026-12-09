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

## Licence
ODbL: attribution in README and report. The corpus README asks users to notify
`hello@newparentsapps.com` — drafted, not sent. Sending is Igor's call.
