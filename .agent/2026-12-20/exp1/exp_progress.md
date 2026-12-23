# Experiment progress log

- **2026-12-23**: Task scoped after reading reference pretrain experiment and
  inspecting repo/data/remote machines. User clarified: all 7 non-uracil MD17
  molecules; one figure per molecule; tau/v_scale sweep selected per
  (X,Y,molecule) by final-epoch pretraining training loss (shared pretraining
  across Y); per-molecule GPU probe reusing reference cosine recipe. Finalized
  task document written at `task_finalized/2026-12-23.md`.
- **2026-12-23 13:16 HKT**: Per-molecule probes/lr pilots completed (selected
  batch 512, 8 workers, pinned, lr 1e-3); pretraining sweep launched (126 runs).
- **2026-12-23 14:25 HKT**: Per user email 14-00 HKT scope reduced to aspirin
  + salicylic with v_scale=0.1 only and 10 working GPUs (chem4b 4-GPU machine
  left free: `train-88118853-6w7vc.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn`).
  98 pending out-of-scope jobs canceled, 12 running out-of-scope jobs killed;
  reduced package = 18 pretraining + 300 finetuning runs = 125.63 GPU-h
  (~12.73 h on 10 GPUs at 1/GPU, ~6.52 h at 2/GPU ideal). 7/9 aspirin arms
  done, 10 desired jobs running + 1 pending. Details in `emails/2026-12-23/task.md`.
