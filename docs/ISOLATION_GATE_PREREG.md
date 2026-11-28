# Pre-registration: isolation-ranking simulation gate

Written 2026-11-28, committed BEFORE the gate was first run. Thresholds and
rules below are fixed. If the gate fails, the failure stays on record and
is reported; it is not rerun with changed thresholds, worlds or seeds.
The earlier planted-bridge G2 FAIL (script 09: 5/30, Wilson UB 0.336 >
0.25) also stays on record. This gate tests a different estimand (the
signed isolation ranking of scripts 18/19) and does not replace it.

## What is being tested

Whether the full ranking pipeline (encoder trained on a synthetic temporal
multiplex, GRU trained on its embeddings, `isolation_ranking.run_isolation_sweep`)
puts a tie whose deletion structurally isolates a focal state at the top of
the deletion ranking with the right sign, and identifies a tie to the core
as the most integrating addition, while matched ties in a world where the
focal state is NOT dependent on one tie show smaller effects.

## Worlds (`gnn_forecast.simulation_isolation`)

- 40 nodes: core C = nodes 0-29, periphery P = nodes 30-39. Focal A = node 30.
  H = node 0. All nodes are members in every year.
- 3 layers (L0, L1, L2), 20 years (1997-2016). GRU window 5 years.
- Each layer: within-C Erdős–Rényi p = 0.25, within-P p = 0.35. Year 1 is
  drawn fresh; each later year every within-block dyad is redrawn with
  probability 0.05 (persistence).
- Node features: 4 standard-normal columns, independent of blocks, fixed
  over years.
- **Planted world:** the only cross-block tie in any layer and year is A-H
  in L0. Deleting it disconnects P from C.
- **Null world:** as planted, plus every periphery node has 3 ties to
  random core nodes in every layer (drawn once, kept every year), so A-H
  in L0 is redundant.

## Pipeline per replicate

- Encoder: `simulation_v3.train_sbm_encoder` settings (hidden 32, emb 16,
  identity 8, InfoNCE), 60 epochs. GRU: `forecast_v3.train_gru`, 100 epochs.
- Sweep: focal = A; windows i = 0, 2, 4; horizons 5 and 10; candidates =
  all deletions at t, all A-X additions, 100 shared-partner and 100
  random additions per layer.
- 30 replicates per world, seeds 123..152 (world r uses seed 123 + r for
  the graph, encoder and GRU).

## Gates (primary window i = 4; each gate must pass at BOTH h = 5 and h = 10)

| Gate | Rule | Pass if |
|---|---|---|
| D0 | Design check: in the planted world, A-H is in L0 only, and removing it disconnects P from C in the union graph at t. In the null world, A stays connected to C without it. | all replicates |
| H1 | Planted world: deletion A-H (L0) ranks 1-3 among all deletions by delta_cd_z for A, with delta_cd_z > 0 | Wilson 95% lower bound of the pass rate >= 0.5 |
| H2 | Planted world: the most integrating addition for A (minimum delta_cd_z) is an A-core tie, with delta_cd_z < 0 | Wilson 95% lower bound >= 0.5 |
| N1 | delta_cd_z of deleting A-H (L0): planted world > null world | one-sided Mann-Whitney p < 0.01 |
| N2 | The minimum delta_cd_z over A-core additions: planted world < null world | one-sided Mann-Whitney p < 0.01 |

OVERALL = PASS only if D0, H1, H2, N1 and N2 all pass at both horizons.

Reported, not gated: the null-world top-3 rate of the A-H deletion (Wilson
CI); H1 and H2 at i = 0 and 2; median delta_cd_z by world.

Why the null is an effect-size comparison and not a top-3 rate: in the null
world A-H is still one of A's own ties, so it can rank highly among
deletions even when its effect is small (the problem behind the script-09
G2 failure). The question the null answers here is whether the pipeline
distinguishes a structurally critical tie from a redundant one by the size
of the effect.
