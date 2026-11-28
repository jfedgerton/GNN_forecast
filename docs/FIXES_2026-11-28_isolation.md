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
