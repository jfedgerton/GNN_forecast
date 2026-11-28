# Audit fixes to the redesign (parts 2-3, gate, conflict forecast), 2026-11-28

There were two independent Fable audits (A and B) of commits aa1e59c..c4b8681. This
document lists each finding, what changed, and what is still open. All
changes are local on `fix/edge-direction-and-targets`. Nothing has been
pushed and nothing has run on Roar.

## Summary

| # | Finding (auditor) | Severity | Fix | Where |
|---|---|---|---|---|
| 1 | Calibration drift. The year-t logistic was applied to h-step forecasts whose score scale drifts with h (A, B) | High | Walk-forward calibration per horizon: rollouts from windows ending at y, scored against realised ties at y+h, pooled over y = t-15..t-h. Year-t calibration is used only at h = 0, or when `calibration="year_t"` is set. A slope <= 0 raises a warning | `tie_outcomes.fit_horizon_calibrations`, `isolation_ranking.SweepConfig.calibration` |
| 2 | "Excess over mechanical" was ill-defined. The mechanical arm mixed toggled-dyad changes with partner exclusion (A) | High | Replaced by **spillover only**. Toggled dyads are dropped from both arms: excluded from the partner and major means (`exclude`) and zeroed in P for degree, percentile and eigenvector (`drop`). The `d_*_mech` columns are removed, and `mechanical_P` is kept as a diagnostic only | `outcomes_from_P(drop=)`, `toggled_dyad_mask`, sweep, pilot |
| 3 | The heuristic baseline used a different scale and window than the GNN. Layers ending early looked like mass dissolution (B) | Medium | The heuristic uses only layers observed in every year of [t-15, t]. Its spillover is computed with the same drop and exclude masks. `xheur` is reported at i = 0 only, because the heuristic sees the graph at t only | `heuristic_baseline.py`, script 19 |
| 4 | The pilot's primary outcome was NaN on remove_all, so `expected_sign` read False (A) | Medium | NaN is now intended (no partner is left). `expected_sign_*` gives NaN rather than False. A remove_half check (q = 0.5, mean over draws) and `n_partners_left` are added | pilot, script 21 |
| 5 | Bystander closure used every partner-partner tie in one scenario (pool size confounded) and could touch other focal states (A) | Medium | Closure is sampled like the other pools: up to 50 ties per draw, with n_draws draws, never touching any focal state | `build_pilot_scenarios` |
| 6 | The gate was pseudo-replicated. Its 90 cells came from only 30 models (A, B) | High | Amendment 2 makes the replicate the unit | `docs/INDIRECT_GATE_AMENDMENT2.md`, script 23 |
| 7 | The gate statistic averaged union partners, including noise layers, against a layer-0 truth (B) | High | The primary statistic is now `d_p_layer_L0`. The union statistic is reported only | `simulation_indirect.py` |
| 8 | I3 was imbalanced, and there was no null placebo (A, B) | Medium | I3 is now a paired Wilcoxon on 30 rep-level contrasts. A null-world placebo rho (statistic vs. the planted rule) enters I2 as a paired comparison | script 23 |
| 9 | Amendment 1 used inspected seeds 123-134. Auditor B's fresh-seed run on 1023-1043 suggests a FAIL (median rho 0.005 / 0.024, I3 p of about 0.3) (A, B) | High | Jared chose to re-specify on fresh seeds 2123-2152. The re-specification is labelled a pre-specified check, not a pre-registration, and Auditor B's numbers must be reported | amendment 2 |
| 10 | NaN gate statistics could pass (A) | Low | NaN now counts as FAIL, with a test | script 23 |
| 11 | Conflict M0 lacked the node features the encoder sees (B) | High | M0 adds min and max log GDP, min and max log population, min polity2 and the polity gap | script 26 |
| 12 | Conflict M1 vs M2 window mismatch: a 1-year observed value against an h-year forecast mean (B) | Medium | M1 uses the mean of the observed embeddings over y-h+1..y | scripts 25, 26 |
| 13 | GRU forecasts were in-sample for training rows (A, B) | High | Expanding-window GRUs, refit every 5 years. A training row y uses a GRU trained on years <= y only. The encoder is still trained once on years <= split (a disclosed mild leak). Node features are standardised on years <= split | script 25 |
| 14 | Exit censoring. Missing window years were read as "no onset" (B) | Medium | The outcome is NA unless the dyad is observed in all h window years | script 26 |
| 15 | No declared primary conflict comparison (A) | Medium | Primary: ROC-AUC, M2 - M1, h = 5, all dyads, per split. It is flagged in the output (`primary` column) | script 26 |
| 16 | `add_gml_mids(keep = NULL)`, no duplicate-dyad check, header years wrong (GML ends before 2016), no peaceyrs caveat (B) | Low | Fixed: an assert checks that the MID columns exist, duplicate asserts are added in scripts 24, 26 and 25, and the header and peaceyrs caveat are written | scripts 24, 25, 26 |
| 17 | The bootstrap is narrow because the models are held fixed (A) | Low | Disclosed in the header as test-set sampling only | script 26 |
| 18 | Memory at scale (B) | Medium | Script 19 reads only the needed columns, with tie deltas as float32. HPC memory is raised: 12 from 24 to 48 GB, 12b from 48 to 96 GB | script 19, `hpc/v4/12*.sh` |
| 19 | Script 22 validates P on removed partners, not the paper's spillover outcome (A) | Note | Documented in the script header | script 22 |

## Tests

The full suite passes: 70 passed and 3 skipped (`PYTHONPATH=src pytest
tests/`). New or changed tests:

- spillover columns, and no `_mech` columns;
- the batched sweep matches a direct recomputation with drop and exclude masks;
- per-horizon calibration (the slope sign agrees with the walk-forward AUC, and a warning is raised when the slope is <= 0);
- `drop` zeroes only the toggled dyads;
- the pilot gives NaN on remove_all and finite values on single removals, and bystander draws are <= 50 and never touch a focal state;
- `xheur` is NaN for i != 0;
- the gate verdict is computed at rep level and fails when a statistic is NaN.

Other checks:

- **Gate.** A smoke test ran on seed 9009 with 10 epochs (outside every registered range). It runs end to end, and its numbers are not meaningful.
- **Script 21.** The tie-summary block was checked on the synthetic world: it produces NaN signs on remove_all and remove_half values as expected.

## Not verified here

- **R scripts 24 and 26.** R is not installed in this container, so they have not been run or parse-checked. They need a first run on Roar (module r/4.2.1). Watch for these points:
  - the `add_gml_mids()` column names;
  - the `node_features.csv` column names `lp_gdp`, `lp_pop` and `polity2`;
  - `all_of()` inside `drop_na`.
- **Real data.** No run on real data since these fixes. The per-horizon calibration AUCs on real data are unknown. If any slope is <= 0 at some h, the warning will show it, and tie outcomes at that h should not be reported.

## Open (needs Jared)

- GPT audit of this package.
- OK to push and run on Roar. The run order would be:
  - re-pilot (script 21);
  - gate amendment 2 (`hpc/v4/15`);
  - conflict scripts 24, then 14, then 14b;
  - ranking sweep (`hpc/v4/12`, then 12b).
