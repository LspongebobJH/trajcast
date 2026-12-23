# Geometry-Dynamics-Coupling Pretraining with little X and 100 Y

Reference: `.agent/2026-12-20/pretrain/task.md` and `.agent/2026-12-20/exp1/task.md`

This task aims to run pretraining on only the starting frame of geometry, to test whether pretraining on only static molecule structure without MD trajectories can boost MD prediction performance. And we also slightly increase X, to test whether the static molecule structure plus few MD frames can better boost. To test this hypothesis, based on reference experiments, we do this:

* Experiments on uracil, aspirin and salicylic
* v_scale fixed to 0.1
* tau over 0, 1, 2
* X in 1%, 5% and 10%, and another option which cannot be set by X -- only the FIRST frame. Y only 100%
* other experiment design, procedure, protocal follow the reference experiments.
* you have one machine with 4 GPU. Check reference experiments of how to use.
  * `ssh -CAXY -i ~/.ssh/id_pjlab_1 train-88118853-6w7vc.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn` access through `~/.ssh/id_pjlab_1`
* output:
  * 3 tables for each molecule, rows are X option, that is, FIRST, 1%, 5% or 10%; columns are best valid loss, ADE and FDR
  

Notes:
* similar to reference experiments, launch a 5-minute-report deamon to prompt you (LLM agent)
* raise me emails if you find any confusions and uncertainties from the following task description ahead of real task execution.