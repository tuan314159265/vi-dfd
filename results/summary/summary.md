# E2 and E3 results

Word accuracy is in %, on `test`, subset `all`, FP32; ± is the sample SD over seeds (n − 1). d_s = DFD − other per seed, in percentage points.

## E2: students (test, all)

| Model | Seeds | s42 | s43 | s44 | mean ± SD |
|---|---|---|---|---|---|
| ti_ce | 3 | 82.13 | 83.07 | 82.77 | 82.66 ± 0.48 |
| ti_factorized | 3 | 82.61 | 82.53 | 82.74 | 82.63 ± 0.10 |
| ti_kd | 3 | 82.28 | 83.24 | 82.70 | 82.74 ± 0.48 |
| ti_dfd | 3 | 82.89 | 82.68 | 82.67 | 82.75 ± 0.12 |

## E2: paired differences, decision 3

| Pair | d_42 | d_43 | d_44 | mean(d) ± SD(d) | Verdict |
|---|---|---|---|---|---|
| ti_dfd vs ti_kd | +0.61 | -0.56 | -0.03 | +0.01 ± 0.58 | inconclusive |
| ti_dfd vs ti_factorized | +0.28 | +0.15 | -0.07 | +0.12 ± 0.18 | inconclusive |
| ti_dfd vs ti_ce | +0.76 | -0.39 | -0.10 | +0.09 ± 0.60 | inconclusive |

Verdict rule: mean(d) > SD(d) and all three d_s > 0. Heuristic, not a significance test. `ti_dfd vs ti_kd` answers RQ2.

## E2: other metrics (descriptive only, %)

| Model | diacritic_heavy word acc | unseen_test word acc | test tone ER | test base ER |
|---|---|---|---|---|
| ti_ce | 83.48 ± 0.95 | 85.63 ± 0.26 | 2.40 ± 0.07 | 4.39 ± 0.12 |
| ti_factorized | 83.53 ± 0.77 | 85.72 ± 0.13 | 2.29 ± 0.04 | 4.42 ± 0.09 |
| ti_kd | 84.10 ± 1.04 | 85.47 ± 0.34 | 2.43 ± 0.21 | 4.40 ± 0.06 |
| ti_dfd | 83.76 ± 0.35 | 86.06 ± 0.14 | 2.26 ± 0.05 | 4.39 ± 0.02 |

Per-seed differences DFD − other (s42 / s43 / s44, percentage points; for ER, negative means DFD errs less):

| Pair | diacritic_heavy word acc | unseen_test word acc | test tone ER | test base ER |
|---|---|---|---|---|
| ti_dfd − ti_kd | +0.51 / -0.85 / -0.68 | +0.56 / +0.41 / +0.80 | -0.20 / +0.05 / -0.37 | -0.07 / +0.03 / +0.01 |
| ti_dfd − ti_factorized | +0.00 / -0.17 / +0.85 | +0.29 / +0.63 / +0.10 | +0.01 / -0.01 / -0.10 | -0.07 / -0.12 / +0.10 |
| ti_dfd − ti_ce | +0.85 / -0.34 / +0.34 | +0.52 / +0.28 / +0.49 | -0.17 / -0.09 / -0.16 | -0.08 / -0.07 / +0.17 |

## E3: ablations (test, all; difference = Full DFD − variant)

| Variant | Seeds | Word acc all | Word acc heavy | Tone ER | Base ER | d (per seed) | Verdict | Note |
|---|---|---|---|---|---|---|---|---|
| Full DFD | 3 | 82.75 ± 0.12 | 83.76 ± 0.35 | 2.26 ± 0.05 | 4.39 ± 0.02 | — | — | reference |
| − tone weighting | 3 | 82.83 ± 0.15 | 83.19 ± 0.35 | 2.26 ± 0.02 | 4.38 ± 0.08 | -0.10 / -0.01 / -0.14 | inconclusive |  |
| Joint KD on factorized head | 3 | 83.10 ± 0.29 | 84.04 ± 1.08 | 2.26 ± 0.05 | 4.35 ± 0.02 | -0.03 / -0.75 / -0.29 | inconclusive |  |
| − validity mask | 1 | 82.79 | 83.48 | 2.35 | 4.43 | +0.10 | indicative only | invalid triples 19/34251 (0.06% of positions) |
| Marginal + joint KD | 1 | 82.77 | 84.33 | 2.40 | 4.42 | +0.12 | indicative only |  |
| Tone-only KD | 1 | 82.79 | 83.65 | 2.16 | 4.33 | +0.10 | indicative only |  |
| Temperature sweep τ=1 | 1 | 82.89 | 83.48 | 2.31 | 4.39 | +0.00 | indicative only |  |
| Temperature sweep τ=2 | 1 | 82.34 | — | 2.34 | 4.52 | +0.56 | indicative only |  |
| Temperature sweep τ=4 | 1 | 79.67 | — | 2.61 | 4.56 | +3.22 | indicative only |  |

One-seed rows compare with Full DFD seed 42 only and are indicative. The sweep reuses the DFD tuning trials (locked λ and tone weight), so its τ=1 row is the selected DFD run.

## Notes

- Tone ER and base ER come from `dfd/metrics.py` at the commit that scored each run. If `metrics.py` changed after some runs were scored (decision 4), rerun `eval.py --replace` on those runs before comparing them.
- `rare_combinations` has only 6 / 24 / 33 samples (val / test / unseen); do not conclude from it.
- The near-duplicate pair `im0894` (train) and `im1670` (unseen test) belongs in the limitations.

## Warnings

- not counted: 20261122T204437Z_crnn_s42_63f7bc06: diagnostic run (fast_dev_run), e.g. --smoke-test
- not counted: 20261122T204454Z_vietocr_s42_a85a07d7: diagnostic run (fast_dev_run), e.g. --smoke-test
- not counted: 20261122T204539Z_crnn_s42_8e1b05d5: status is 'running', not 'completed' (crashed, interrupted or still running)

