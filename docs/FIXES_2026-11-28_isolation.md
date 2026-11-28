# Isolation ranking build (2026-11-28)

Approved by Jared 2026-11-28: build the ranking of tie additions/deletions
that most isolate (or integrate) the USA, Russia, China and India; horizons
5 and 10; windows i = 0, 2, 4; two blind audits; pilot before the full run.

## Decisions applied (Jared, 2026-11-28, all recommended options)
- (a) Script-09 G2 FAIL stays on record; new pre-registered gate
  (docs/ISOLATION_GATE_PREREG.md, committed before its first run).
- (b) Node index = all COW members in the year range, including never-tied
  states (`build_sparse_dataset(include_all_members=True)`; script 17
  `--legacy-graph` keeps the old ever-tied universe for May encoders).
- (c) 08b formation: `common` primary, `first_ever` as a check (already
  the hpc/v4 default).

## New code
| File | Role |
|---|---|
| src/gnn_forecast/isolation_ranking.py | candidates, windowed toggles, batched GRU rollout, deltas |
| src/gnn_forecast/isolation_pilot.py | pilot edits and six embeddedness measures |
| src/gnn_forecast/simulation_isolation.py | planted/null worlds for the gate |
| scripts/18_run_isolation_ranking.py | sweep for one encoder (member) |
| scripts/19_aggregate_isolation_ranking.py | ensemble summary, FDR, ranks, figures |
| scripts/20_run_isolation_gate.py | pre-registered gate |
| scripts/21_pilot_isolation_sanity.py | pilot (unique-node artifact checks) |
| hpc/v4/11, 12, 12b, 13, submit_pilot.sh, submit_stage3.sh | Roar jobs |
| tests/test_isolation_ranking.py | 12 tests |

## Roar order
1. stage 1 (submit_stage1.sh) + submit_pilot.sh <02 job id>.
2. Jared reviews stage-1 gates, the pilot and the isolation gate.
3. stage 2, then submit_stage3.sh <08 ensemble job id>.

## Known limits
- Model-based scenario projection, not a causal estimate.
- Non-focal additions are a seeded sample (frames shared / random).
- Years-bootstrap members: GRU trained on the full contiguous history.
- Long-horizon deltas shrink if the GRU contracts toward a fixed point;
  the pilot reports h = 0, 1, 5, 10 so this is visible.

## Audit round (two blind Fable audits, 2026-11-28)
Both audits: no blockers; sweep arithmetic independently recomputed (max error
7e-8); aggregation, candidate determinism, SLURM file names and the gate code
vs the pre-registration all check out. Fixed:

| Finding | Fix |
|---|---|
| delta_cd_z hides GRU contraction (denominator shrinks with it) | ranking statistic is now delta_cd_z0 (SD at encoded year t); cd_sd_base by horizon written; isolation_contraction.csv |
| non-focal effects may be pure centroid shift | delta_cd_fixed_centroid, focal_move, centroid_shift columns; centroid_share in summary |
| seed-mode FDR flags tiny deterministic effects | `notable` = BH and |mean z0| >= 0.1 (reporting floor) |
| pilot artifact_flag could not fire in the likely case | replaced by direct test: cd falls after removing every own tie; single own-tie wrong-sign shares; norm and norm-free measures; fixed-centroid cd |
| pilot never tested the single-tie unit | remove_single (every own tie) and add_single (50 sampled) scenarios; windows 0 and 4 |
| inverted-U dose response missed | peak_before_max_* and Spearman on dose means |
| pilot remove_all used ties at t only | removes own ties present in any of t-4..t; applied counts per year recorded |
| layers without data at t silently absent (DCA ends ~2010, UNVERIFIED on real data) | layer_coverage.csv; NOTE printed |
| no thread control on Roar | OMP/MKL_NUM_THREADS = SLURM_CPUS_PER_TASK in 11-13; --threads in 20, 21 |
| integrating lists could include positive effects | top table and figures filter by sign |
| tie age mixed in i = 4 rankings | labels show years toggled; rank_*_fullwindow |
| top-k share saturates in small families | n_family column |
| encoder index check only by node count | ccode_to_idx compared in 18 and 21 |
| gate: n dropped silently, stale rep files | n reported; exact file-set check |
| pre-registration provenance | docs/ISOLATION_GATE_PREREG_ADDENDUM.md |

Not changed (documented): years-mode SD mixes encoder seed and year
resampling and the GRU uses the full data; H2 can pass by base rate; the gate
uses a peripheral focal node, not a hub; additions vs deletions magnitudes are
not comparable.
