# Geometry-Dynamics-Coupling Pretraining

reference:
geometry pretraining: `.agent/2026-12-18/add-geom`
TrajCast reproduction: `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast/.agent/2026-12-18/train-md17`

This task aims to pretrain TrajCast to learn geometry-dynamcis-coupling capability. This TrajCast is then finetuned using original training setting.

1. pretraining strategy 
   1. strategy 1: taking starting frames from all training clips. starting frames mean $t=0$. we only use starting frames to generate and predict pseudo steps (pseudo trajectories).
   2. strategy 2: taking first X% out of 30 frames from all training clips. then use each frame to generate and predict pseudo steps.
   3. strategy 3: no pretraining (baseline)
2. finetuning strategy: Using Y% of training clips. Y in [100, 80, 60, 40, 20]

Pretraining strategy needs hyperparameter sweep over 3 strategies, and X, and other hyperparameters. The first set of hyperparameter tuning focus on exhausting GPU utilization. Pretaining hyperparam sweep focus on not only pretrain metrics (MSE, etc), but also finetuning metrics since best pretraining not necessarily indicates fastest finetuning convergence and best finetuning metrics. So each pretrain hyperparam sweep requires its finetuning. Can reference to TrajCast reproduction for more information. Finetuning strategy follow `R2_bs128_lr3e-3` (best hyperparam) from TrajCast reproduction, no finetuning hyperparam tune needed for now beside Y sweep. 

The objective is to check whether self-supervised pretraining (w/o actual labels, that is, MD trajectories) can help model converge faster (w/ less finetuning steps and data). Here are some required outputs. You can provide additional outputs not listed below if they are informative to our research. Be noted that all outputs explanations should be also provided.

outputs:
1. For the same Y, compare finetuning loss curve under different pretraining setting (both hyperparam sweep and strategy sweep).
2. X-axis is Y, Y-axis is finetuning metric under different pretraining setting. 

Notes:
* You have 4 GPU, occupied by a watchdog which automatically occupy GPU when it's idle and quit when it's occupied by you. so leave watchdog behind.
* experiments should finish sweep within one Y first then go to sweep within next Y.