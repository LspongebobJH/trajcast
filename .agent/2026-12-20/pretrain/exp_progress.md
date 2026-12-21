# Experiment progress log

- **2026-12-21 17-40 HKT**: Clarification email sent with five design questions.
- **2026-12-21 17-46 / 18-16 HKT**: User replies: first Y% clips in time order;
  fixed 100 epochs, 3 seeds; two outputs enough; tau sweep {0,1,2}; v_scale
  {0.1,0.5}; no implicit tau/v_scale defaults; revised pretraining strategy.
- **2026-12-21 18-20 HKT**: Final 18-config grid confirmed in email.
- **2026-12-21 18-30 HKT**: Built and verified 8026-frame pretraining dataset and
  graph cache; dataset subset support, pretrained checkpoint loader and trainer
  validation/step-budget extensions implemented with unit tests.
- **2026-12-21 18-43 HKT**: Smoke E2E: 20-step pretraining (X=20, tau=1,
  v_scale=0.1) -> 1-epoch Y=20 finetuning with pretrained load -> 1000-window
  evaluation (ADE 0.210, FDE 0.252).
- **2026-12-21 18-44 HKT**: Fixed runner `PYTHONPATH` (editable install pointed at
  `../trajcast`; see `emails/2026-12-21/import-path-mismatch.md`).
- **2026-12-21 18-46 HKT**: Focused/regression unit tests launched in background.
- **2026-12-21 18-50 HKT**: Phase A utilization benchmark v1 ran; bs128 result
  was contaminated (2 warmup steps), bs512/1024 median GPU utilization 82%/100%.
  Will rerun clean benchmark and lr pilots before the 18-run grid.
- **2026-12-21 20-21 HKT**: Focused/regression tests completed: 89 tests, 88 OK,
  1 known baseline error (`test_models` missing optional `cuequivariance_torch`);
  no new failures. Runtime was slow because default thread count thrashing.
- **2026-12-21 20-24 HKT**: Clean Phase A benchmark: bs512 with 8 DataLoader
  workers + pin_memory reached 96.2% mean / 100% median GPU utilization
  (0.332 s/step, 20.0 GB, 1541 samples/s); bs1024 same throughput at 2x step
  time. Added `num_workers`/`pin_memory` config to pretraining trainer.
- **2026-12-21 20-25 to 20-31 HKT**: LR pilots at bs512 (300/600 steps) ran;
  lr 3e-3 and 1e-2 candidates; 1200-step stability pilot launched in background.
- **2026-12-21 20-32 HKT**: Full unit test suite launched in background with
  OMP/MKL/OpenBLAS threads limited to 4.
- **2026-12-21 20-36 HKT**: Full unit test suite completed: `Ran 298 tests in
  210.794s`, only the 3 known baseline errors (2 ASE `type` in `test_dataset`, 1
  missing optional `cuequivariance_torch` in `test_models`); all new/changed tests
  pass. 1200-step lr pilots at 600 steps: lr 3e-3 val 5.981, lr 1e-2 val 5.989.
- **2026-12-21 20-39 HKT**: 1200-step lr pilots done: lr 1e-2 val MSE 1.4365 at
  step 1200 vs 5.8579 for lr 3e-3; selected pretraining batch 512, lr 1e-2,
  workers 8, pin_memory, 4000 steps. Launching the 18-config pretraining sweep.
