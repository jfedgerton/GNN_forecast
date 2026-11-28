# Indirect-effects gate, amendment 2: re-specification on fresh seeds (2026-11-28)

Jared chose "re-specify on fresh seeds" after the two audits. This is a
**pre-specified check, not a pre-registration**. The audits had already
looked at results:

- seeds 123-134 were used to inspect the layer-0 worlds (amendment 1);
- Auditor B ran 21 replicates on seeds 1023-1043 and found median rho near 0
  (0.005 at h = 1, 0.024 at h = 5) and I3 p of about 0.3.

So the changes below were made knowing that the original specification
probably fails. The original prereg (commit 0dbaa93) and amendment 1 stay
unchanged for the record. Report both, plus Auditor B's numbers.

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
| 1 | Seeds 2123-2152 (rep r -> 2123 + r). No model has been run on these. Smoke tests use `--seed-base` far from this range (9000). | Seeds 123-134 were inspected |
| 2 | Primary statistic `d_p_layer_L0`, the change in calibrated P(tie) on layer 0 with the focal state's t-1 layer-0 partners. The union `d_p_partners` is reported only. | The union statistic averaged noise layers against a layer-0 truth |
| 3 | The replicate is the unit. A focal cell is usable if it has >= 5 truth<0 candidates, and a rep is usable if >= 2 of its 3 planted cells are usable. Rep values are means over the usable cells. | Pseudo-replication: 90 cells but only 30 models |
| 4 | Null placebo: in the null world, the Spearman correlation of the statistic with the planted rule's truth, computed on the null graph. I2 tests planted rho against it, paired by rep. | No placebo; the null world never entered I2 |
| 5 | I3 is a paired Wilcoxon on 30 rep-level closure contrasts, planted minus null. | I3 was imbalanced (unequal usable cells, unpaired) |
| 6 | Calibration is the pipeline default (walk-forward per horizon), so the gate tests the estimator used in the paper. | Calibration drift; the gate tested year-t calibration while the paper uses another |
| 7 | Any NaN test statistic counts as FAIL. | NaN could pass silently |

## Rules (all must pass at both h = 1 and h = 5)

- **D0:** >= 80% of reps are usable.
- **I1 (direction):** among usable reps, the share with rep mean (d on
  truth<0 candidates minus d on truth = 0 candidates) < 0 has a Wilson 95%
  lower bound >= 0.5.
- **I2 (ranking beyond placebo):** the median rep rho is >= 0.2, AND a
  one-sided paired Wilcoxon of (planted rho - null placebo rho) > 0 gives
  p < 0.01.
- **I3 (closure specificity):** a one-sided paired Wilcoxon of (planted
  closure contrast - null closure contrast) < 0 gives p < 0.01.

**Reported only:**

- the union statistic and its excess over the heuristic;
- the cell-level median rho, for comparison with the original;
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
