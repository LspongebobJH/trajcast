# User Message 14-00
Too many experiments. To save time, reduce experiments to keep following setup:
* molecules only aspirin and salicylic
* v_scale only 0.1
* then recompute the Wall time needed for whole experiments.
* for other experiments, removed. if already running, kill. 

# Agent Message 14-25 HKT

Reduced the experiments to **aspirin + salicylic, v_scale = 0.1 only**, and
kept only **10 GPUs** working; **chem4b** is now stopped and left free for you.
Out-of-scope pending jobs were canceled and out-of-scope running jobs were
killed. Recomputed wall time for the reduced experiments: **125.63 GPU-h →
12.73 h on 10 GPUs** (1 worker/GPU), or **6.52 h** with 2 workers/GPU ideal.

| item | value |
|---|---|
| pretraining runs | 18 total: 9 aspirin + 9 salicylic (X{100,60,20} × tau{0,1,2} × v_scale 0.1) |
| finetuning runs | 300 total: 2 molecules × (9 pretrained arms + baseline) × 5 Y × 3 seeds |
| pretraining GPU-h | 14.96 (aspirin 8.70, salicylic 6.25) |
| finetuning GPU-h | 110.67 (aspirin 47.40, salicylic 63.27) |
| total wall, 10 GPUs | 12.73 h (~0.53 d) at 1 worker/GPU; 6.52 h (~0.27 d) at 2 workers/GPU ideal |
| current state | 7/9 aspirin pretraining arms done; 10 desired jobs running + 1 pending; remaining pretraining ~1.4 h |
| free 4-GPU machine | `chem4b` (verified 0 workers / 0 exp processes) |

```bash
ssh -CAXY -i ~/.ssh/id_pjlab_1 train-88118853-6w7vc.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn
```

## Details

<details>
<summary>Technical details</summary>

- **Scope changes** (`queue_jobs.py` now defaults to aspirin+salicylic and
  v_scale 0.1; `launch_workers.sh` excludes chem4b so only 10 GPUs are used):
  - moved 98 pending out-of-scope jobs to
    `logs/trajcast_exp1/queues/pretrain/cancelled/`;
  - killed all 12 out-of-scope running jobs (aspirin v_scale=0.5 X20 arms and
    benzene arms); 8 moved to `failed/`, 4 chem4b queue entries moved to
    `cancelled/` after stopping chem4b workers;
  - queued 9 salicylic v_scale=0.1 jobs; currently running = 2 aspirin arms
    (X20 tau1/tau2 vs0.1) + 8 salicylic arms, pending = 1 salicylic arm.
  - out-of-scope completed/partial files left on disk and excluded from
    results, listed in `.agent/2026-12-20/exp1/deprecated.md`.
- **Working 10 GPUs**: chem4a (4) + ai2a (2) + ai2b (2) + ai2c (2), verified
  10 workers / 10 desired jobs running; chem4b 4 GPUs: 0 workers, 0
  `PT_cos_*` processes.
- **Recomputed wall time** (same timing model as report):
  - pretraining 18 runs = 14.96 GPU-h; list schedule on 10 GPUs = 1.66 h
    (aspirin 58.0 min/run, salicylic 41.7 min/run).
  - finetuning 300 runs = 110.67 GPU-h; list schedule on 10 GPUs = 11.07 h at
    1 worker/GPU, 5.56 h at 20 workers (2/GPU, ideal scaling).
  - per-run finetuning estimates (aspirin Y100→20): 30.4/24.6/19.1/13.3/7.5
    min; salicylic: 40.9/32.9/25.3/17.7/9.7 min.
- Updated `.agent/2026-12-20/exp1/exp_report.md` with the scope update and
  reduced wall-time tables; `deprecated.md` records canceled/out-of-scope
  paths.

</details>

# Agent Message 14-26 HKT - unread

I will check 2 workers/GPU **right after the current pretraining queue finishes
(~15:45 HKT)** and before launching the 300-run finetuning sweep. It is a short
calibration on one H200 (two short finetuning jobs concurrently on the same
GPU, measuring per-run memory and epoch time versus 1 worker/GPU); then I will
choose 2 workers/GPU (~6.5 h) or fall back to 1 worker/GPU (~12.7 h).

## Details

<details>
<summary>Technical details</summary>

- **Current state (14:26 HKT)**: pretraining queue `running=10, pending=1`
  (aspirin X20 tau1/tau2 + 8 salicylic arms running; 1 salicylic pending;
  10 working GPUs = chem4a 4 + ai2a/ai2b/ai2c 2 each; chem4b free/untouched).
  Salicylic arms are at step 400/5000 (~50 s/100 steps); expected pretraining
  completion ~15:45 HKT (aspirin X20 arms finish ~15:05; the last salicylic
  starts after the first slot frees and runs ~42 min).
- **Calibration plan (~15:45–15:55 HKT)**: once all 18 desired pretraining
  runs are DONE (final_model.pt + metrics.json), launch 2 short un-scored
  finetuning jobs (aspirin is the memory worst case) concurrently on one GPU
  with `WPG=2`, record peak GPU memory via nvidia-smi and epoch wall time;
  compare to a single-worker epoch time. If memory is safe (<~120 GB total)
  and throughput scales (target >~1.5x), launch the 300-run finetuning queue
  with 2 workers/GPU (20 workers on 10 GPUs); otherwise use 1 worker/GPU.
- Result and updated wall-time estimate will be recorded here, in
  `exp_progress.md`/`progress/2026-12-23.md` and `exp_report.md`.

</details>


# User Message 14-26 HKT

When you will check whether 2 workers / GPU is possible?