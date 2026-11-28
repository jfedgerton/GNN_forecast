# Amendment to the indirect-effects gate pre-registration (2026-11-28)

Made BEFORE any run on the pre-registered seeds (123-152). The original
(docs/INDIRECT_GATE_PREREG.md, commit 0dbaa93) is kept unchanged for the
record.

## Why

A code smoke test (seed 1023 = rep 900, outside the pre-registered seeds,
5 epochs) showed the planted world is degenerate: the closure dynamics as
written collapse layer 0 from about 104 ties to about 12 by 2016, so the
median-degree focal nodes have 0-1 partners and no candidate has a nonzero
true effect. The gate could not have passed D0 for reasons unrelated to the
model.

To choose replacement parameters I simulated layer-0 graphs only (no
encoder, GRU or sweep; no model output was looked at) for seeds 123-134 and
1023, checking tie density over time and the number of candidates with a
nonzero true effect per focal node.

## Changes

1. **Dynamics.** Dissolution q(CN) = 0.30 - 0.04 * min(CN, 6); formation
   p(CN) = p0_y + 0.02 * min(CN, 6), where p0_y is set each year so the
   expected number of layer-0 ties stays at 12% of dyads. The cap and the
   density control stop the closure feedback from collapsing or exploding.
   The null world uses, each year, the planted world's mean CN among tied
   and untied dyads and the planted p0_y.
2. **Focal states.** The 3 highest-degree layer-0 nodes at t (ties broken by
   lowest index), instead of the 3 median-degree nodes. Under these dynamics
   only ties among the focal state's partners have a nonzero true effect,
   and median-degree nodes have too few partners. Hubs also match the
   empirical focal states (USA, Russia, China, India).
3. **D0.** Focal x rep cells with fewer than 5 candidates with truth < 0
   are excluded from I1 and I2. D0 passes if at least 80% of cells are
   usable. (With the new dynamics, 31 of 36 cells in seeds 123-134 had at
   least 5.) I3 uses all cells in both worlds.

Everything else (truth definition, statistic d_p_partners, I1-I3 rules and
thresholds, horizons 1 and 5 at i = 0, 30 reps, seeds 123-152, reported-only
quantities) is unchanged.
