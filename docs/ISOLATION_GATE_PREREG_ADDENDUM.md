# Addendum to the isolation-gate pre-registration (2026-11-28)

The pre-registration (docs/ISOLATION_GATE_PREREG.md, commit ca3a292) is
unchanged. This addendum records provenance facts raised in the audits so
the record is complete. Nothing here changes a gate, threshold, world or
seed.

1. **Estimator commit order.** The gate rules (ca3a292) and the gate code
   (729d5d0) were committed before the first run. The estimator the gate
   exercises, `src/gnn_forecast/isolation_ranking.py`, was written before
   the run but first committed in 36bf52c, after the run had started. The
   run imported the module at start; the module was not edited between the
   run's start and 36bf52c, so the run used the 36bf52c version. Later
   edits (delta_cd_z0, decomposition columns) add output columns only and
   do not change delta_cd_z, which the gate uses.

2. **First run.** The first and pre-registered run is the local 30-rep run
   (seeds 123-152) started 2026-11-28 ~02:13 UTC. A code smoke test before
   it used rep 900 (seed 1023), outside the pre-registered seeds, with 5
   epochs. The Roar run of script 20 (hpc/v4/11_isolation_gate.sh) is a
   replication on the same seeds, not a new test.

3. **Diagnostics added after pre-registration** (reported, never gated):
   median A-core vs A-periphery addition effects (GateRow fields
   median_a_core_add_z, median_a_peri_add_z, n_a_core_adds, n_a_peri_adds),
   n reported for the Mann-Whitney tests, and a check that the rep files
   match --n-reps. Added because H2 can pass by base rate: A has about 89
   A-core non-ties against about 17 A-periphery non-ties, so "the best
   addition is an A-core tie" is weak evidence by itself (audit B).

4. **Statistic used by the empirical ranking.** The empirical ranking
   (scripts 18-19) ranks on delta_cd_z0 (SD at the encoded year t); the
   gate uses delta_cd_z (SD at t+h). Within one model and horizon the two
   differ by a constant factor, so ranks and signs are identical; the gate
   result transfers to single-model ranks. The gate does not validate the
   10-member ensemble mean or its FDR flags.

5. **Scope.** The gate's focal node is a peripheral minority-block node. It
   does not test the hub-uniqueness artifact Jared raised; that is the job
   of the pilot (script 21).
