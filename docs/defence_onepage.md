# Defence — one page · 14 Dec 2026 · 10 minutes

## Open (45 s)
**"I chose this dataset for its problems — the brief asked for them, and it has five at once."**
`hu` 742 · `ti` 54 · `dc` 38 · `bp` 27 · `lo` 23 · `bu` 17 · `sc` 15 · `ch` 12 — **80 % is one class.**
Imbalance · self-reported labels · a grouping unit that leaks (86.9 %) · 8 kHz vs 16 kHz devices · 52 minutes of audio.
**"Each one forced a decision: macro-F1 instead of accuracy, class weights, a grouped split, a 4 kHz band limit, a small network."**

## Route — scroll the executed notebook, no live run
| min | where | the line |
|---|---|---|
| 0:45 | §2 network | 4 conv blocks, mean+max pooling, **61,432 params**, `(32,1,64,501) → (32,8)` |
| 2:30 | §4–5 | `zero_grad/backward/step`; class weights; **macro-F1, never accuracy** |
| 3:30 | §6–7 | loss falls, test **0.086**; confusion matrix — no sensible confusions |
| 4:30 | §8 | **same code, one word changed → 0.853.** The bar chart. *This is the project.* |
| 6:00 | §9.3 + slide 7 | random split **+0.07**, 87 shared phones; then the full study table |

## Six numbers
| | parent's label | expert's label |
|---|---:|---:|
| majority class | **0.111** | 0.339 |
| this CNN, 5 folds × 3 seeds | **0.108 ± 0.011** | **0.863 ± 0.002** |
| frozen AST + head (86 M frozen) | 0.151 ± 0.014 | 0.895 ± 0.002 |

Leak (random split adds): parent **up to +0.084** · expert **at most +0.018**.

> *“Macro-F1 asks whether the model works for every class; weighted F1 asks whether it
> works for most clips — and in this dataset most clips are one class.”*

## The three questions
**"0.151 beats 0.111 — isn't that a result?"**
Per class: 0.871 on `hu`, 0.00–0.19 on the other seven. Balanced accuracy 0.154 vs 0.125 chance. Gap ≈ 2.5 standard errors, no significance test run. The same model gains +0.084 from leakage — four times what it gains honestly.

**"How do I know you didn't tune on the test set?"**
`07_search.py` prints validation *and* test for all 54 configurations and marks the one it chose. It is chosen on validation, and it is **not** the best test score. Cost of that discipline: at most 0.014.

**"Isn't your model just broken?"**
Same code, same clips, same folds, same metric: **0.86 on the expert's label, 0.11 on the parent's.** The pipeline works; the parent's label does not carry the information.

## If you blank
Point at the bar chart: *"Same audio, same folds, same metric, same code. Left 0.11, right 0.86. The only thing that changed is who wrote the label."*

## Do not
Open `scripts/` · read from the report · run anything live · apologise for the negative result — it is the finding.
