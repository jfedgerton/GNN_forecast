# Indirect-effects gate, amendment 2: re-specification on fresh seeds (2026-11-28)

Jared chose "re-specify on fresh seeds" after the two audits. Context for
the changes below:

- seeds 123-134 were used to inspect the layer-0 worlds (amendment 1);
- Auditor B ran 21 replicates on seeds 1023-1043 and found median rho near 0
  (0.005 at h = 1, 0.024 at h = 5) and I3 p of about 0.3.

The original specification (commit 0dbaa93) and amendment 1 stay in the
repo. Auditor B's numbers are reported next to the new result.

## What is unchanged

- Worlds (closure vs null dynamics of amendment 1).
- Focal states (top-3 layer-0 degree at t).
- Truth (one-step change in the focal state's mean retention of its
  untouched t-1 layer-0 partners).
- Candidate set (all layer-0 ties at t not touching the focal state).
- Gate horizons h = 1 and 5 at window i = 0, and 30 replicates.

## Changes and why

| # | Change | Audit issue it fixes |
|---|---|---|
| 1 | Seeds 2123-2152 (rep r -> 2123 + r). No model has been run on these. Smoke tests use `--seed-base` far from this range (9000). | Seeds 123-134 had been inspected |
| 2 | Primary statistic `d_p_layer_L0`, the change in calibrated P(tie) on layer 0 with the focal state's t-1 layer-0 partners. The union `d_p_partners` is reported only. | The union statistic averaged noise layers against a layer-0 truth |
| 3 | The replicate is the unit. A focal cell is usable if it has >= 5 truth<0 candidates, and a rep is usable if >= 2 of its 3 planted cells are usable. Rep values are means over the usable cells. | Pseudo-replication: 90 cells but only 30 models |
| 4 | Null placebo: in the null world, the Spearman correlation of the statistic with the planted rule's truth, computed on the null graph. I2 tests planted rho against it, paired by rep. | No placebo; the null world never entered I2 |
| 5 | I3 is a paired Wilcoxon on 30 rep-level closure contrasts, planted minus null. | I3 was imbalanced (unequal usable cells, unpaired) |
| 6 | Calibration is the pipeline default (walk-forward per horizon), so the gate tests the estimator used in the paper. | Calibration drift; the gate tested year-t calibration while the paper uses another |
| 7 | Any NaN test statistic counts as FAIL. | NaN could pass silently |

## Revision after the GPT audit (spec "a2.1", approved by Jared 2026-11-28)

Still no model run on seeds 2123-2152 (smoke tests used seed base 9000).

| # | Change | GPT finding |
|---|---|---|
| 8 | Truth comes from the complete planted transition law. Each t-1 partner gets P(tie at t+h) whatever its status at t: retention if tied, formation if not. The density controller p0 is recomputed from the edited graph, so an intervention moves p0 too (Jared's choice). | Dissolution was applied to partners already untied, and p0 was ignored |
| 9 | Truth is horizon matched. h = 1 is exact. For h > 1, h-1 steps are simulated with common random numbers in both arms (200 paths), then the exact last-step probabilities are applied. | One-step truth was reused at h = 5 |
| 10 | Because p0 reacts, nearly every candidate has nonzero truth. I1 therefore compares the bottom and top terciles of truth, instead of truth < 0 vs truth = 0. A cell is usable if it has >= 15 candidates, truth varies, and its metrics are finite. | (follows from 8) |
| 11 | Calibration is out of sample. Encoder and GRU are refit at origins t-10 and t-5 on years <= b only (t-15 leaves too few years for the GRU in a 20-year world). | Calibration reused the final models |
| 12 | Untrained-encoder control: the planted graph with the same pipeline but an untrained encoder (and untrained origin encoders). I2 must beat it. | Frozen or untrained message-passing control |
| 13 | A rep is usable only if its planted, null and control metrics are finite. Every test needs >= 24 informative reps, or it FAILs. Denominators are always printed. | False PASS with 20 of 30 reps NaN |
| 14 | I3 is reported only, using contrasts standardised by the SD of d within each world. | I3 compared different worlds |
| 15 | Run manifest. Every rep must have seed == 2123 + rep, spec a2.1, one epoch setting, and the full cell set. Otherwise aggregation stops. | Mixed or stale outputs |

## Revision after the GPT re-audit (spec "a2.2", approved by Jared 2026-11-28)

Still no model run on seeds 2123-2152.

| # | Change | GPT re-audit finding |
|---|---|---|
| 16 | The temporal holdout gates validity. The calibration at a horizon is INVALID if it has fewer than 2 origins, the holdout fit fails, the holdout AUC is <= 0.5 or the holdout calibration slope is <= 0. A layer head (including L0) failing the same check on its own target is dropped at that horizon, so its cells become unusable. With origins t-10 and t-5, h = 10 has one origin and is therefore always invalid in the gate (it was reported only already). | Failed holdout stayed `valid` |
| 17 | The layer columns come from the layer universe, not from the year-t calibration. A layer missing at one horizon is NaN there only, and the primary column always exists. | An h = 0 layer failure erased later valid layers |
| 18 | The manifest checks the exact cell grid: unique (rep, world, focal, horizon, i) keys, all three worlds, 3 distinct focal states per world, each with every horizon x window once. | Count-only manifest |

Smoke check (seed base 9000): at 10 epochs the L0 head fails the holdout at h = 5, so those cells are unusable. At 60 epochs it passes (holdout AUC 0.81 at h = 1, 0.69 at h = 5). This is the intended conservative behaviour: an undertrained model FAILs D0 rather than producing numbers.

## Rules (all must pass at both h = 1 and h = 5)

- **D0:** at least 24 of 30 reps are usable. A rep is usable when >= 2 of
  its 3 planted cells are usable and its null and control values are finite.
- **I1 (direction):** among usable reps (n >= 24), the share where the mean
  d over the bottom truth tercile is below the mean d over the top tercile
  has a Wilson 95% lower bound >= 0.5.
- **I2 (ranking beyond placebo and beyond an untrained encoder):** all of
  the following, with n >= 24:
  - the median rep rho is >= 0.2;
  - a one-sided paired Wilcoxon of (planted rho - null placebo rho) > 0 gives p < 0.01;
  - a one-sided paired Wilcoxon of (planted rho - untrained-control rho) > 0 gives p < 0.01.

**Reported only:**

- I3, the closure contrast (standardised and raw, planted vs null);
- the union statistic and its excess over the heuristic;
- the number of reps with an invalid calibration;
- i = 4 and h = 10.

## Decision rule for the paper

- **PASS:** indirect (bystander) effects can be reported as model-recovered
  structure, with this document cited.
- **FAIL:** the paper reports only direct spillover effects. Bystander
  rankings go in the appendix as model output whose indirect structure did
  not validate in simulation.

Either way, Auditor B's earlier FAIL is reported.

## Expectation

Hypothesis, not a result: given Auditor B's near-zero rho, the most likely
outcome is still FAIL. The re-specification removes measurement and
inference problems, but it cannot create signal the model does not
recover.
