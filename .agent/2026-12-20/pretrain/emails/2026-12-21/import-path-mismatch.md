Linked progress entry: [progress/2026-12-21.md](../../progress/2026-12-21.md#18-43---smoke-finetune-import-path-failure-fixed)

# Agent Message 18-45 HKT - unread

One smoke finetuning attempt failed because the shared `.venv` editable `trajcast`
package points to the `../trajcast` checkout instead of this worktree
(`trajcast-geom`), so the script imported the old `training.py` without
`pretrained_ckpt` support. Fixed by exporting `PYTHONPATH=$ROOT` in
`scripts/md17_uracil/run_exp.sh` and `run_pretrain.sh`. Rerun of the smoke passed.

## Details

<details>
<summary>Technical details</summary>

- Failure: `scripts/md17_uracil/run_exp.sh smoke_ft_Y20_s100 ... --pretrained-ckpt ...`
  -> `ValueError: Key 'pretrained_ckpt' is not allowed.` in
  `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast/trajcast/model/training.py:73`.
- Cause: `.venv -> ../trajcast/.venv`; editable install points at
  `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast`; wrapper did not set
  `PYTHONPATH` to the current worktree root.
- Fix: added `export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"` to
  `scripts/md17_uracil/run_exp.sh` and `scripts/md17_uracil/run_pretrain.sh`.
- Verified: `smoke_ft_Y20_s100_v2` status `START train 18:43 -> START eval 18:44 ->
  DONE`, `Loaded pretrained backbone ... (206 tensors; skipped 12 recomputed
  buffers)`, training log `Using 1028 configurations for training.`, eval
  `ADE=0.21008 FDE=0.25242 nan=0/1000 exploded=0`.
- The failed directory `logs/trajcast_md17/smoke_ft_Y20_s100/` is left in place
  (no deletion).

</details>
