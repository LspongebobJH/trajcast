# Deprecated / out-of-scope artifacts (not deleted)

Per user email 2026-12-23 14-00 HKT, experiments were reduced to molecules
`aspirin` and `salicylic` with `v_scale` only `0.1`, and 10 GPUs working
(chem4b left free). The following files/runs are no longer part of the
experiment but were left on disk (no deletions):

- `logs/trajcast_exp1/queues/pretrain/cancelled/` — 98 pending job JSONs moved
  here (out-of-scope molecules and v_scale=0.5 arms), plus 4 stale chem4b
  running queue entries moved here after killing their processes.
- `logs/trajcast_pretrain/PT_cos_aspirin_*_vs0p5/` — 7 completed aspirin
  v_scale=0.5 arms (X100 tau0/1/2, X60 tau0/1/2, X20 tau0), excluded from
  results.
- `logs/trajcast_pretrain/PT_cos_benzene_*`, `PT_cos_ethanol_*`,
  `PT_cos_malonaldehyde_*`, `PT_cos_naphthalene_*`, `PT_cos_toluene_*` —
  partially written/killed directories from canceled runs (if any), excluded.
- `logs/trajcast_exp1/probe/bench_*.json` and
  `logs/trajcast_exp1/probe/probe_summary.json` probes for molecules other
  than aspirin/salicylic remain as history, out of current scope.
- `logs/trajcast_exp1/queues/pretrain/cancelled/failed_out_of_scope/` —
  killed out-of-scope job entries with `.error.txt` moved here from `failed/`
  (8 jobs: v_scale=0.5 aspirin arms and benzene arms).
- Prior probe/pre-training jobs for other molecules were already run before the
  scope reduction; their outputs are left untouched and excluded from report
  results.
