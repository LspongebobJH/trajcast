# Experiments on other molecules from MD17 
reference: `.agent/2026-12-20/pretrain`
This task aims to run similar experiments to reference on other molecules apart from uracil from MD17. The target is to output the figure `.agent/2026-12-20/pretrain/figs/finetune_metrics_vs_Y_cosine_with_baseline_log_selected_tau_vscale.png`. You should run and ONLY run the experiments required by this figure. Here are some notes to help you understand which experiments you need to run:
1. some probe experiments to find which hyperparameters setting can exhaust GPU utilization.
2. baselines under different Y
2. pretraining of different X, tau and v_scale, finetuning under different Y. only cosine pretraining, tau and v_scale are seen as hyperparameters. 
3. one specific difference: pretraining needs to validation set this time. Each pretraining setting pick up the model from the final epoch and measured by the final pretraining training loss. For hyperparameter sweep of tau and v_scale, the "best pretraining setting" is measured by the final pretraining training loss.

Be noted that you have following machines with GPU to run experiments:
```text
# 4 gpu

ssh -CAXY train-89433358-gmgj2.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn
ssh -CAXY train-88118853-6w7vc.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn

# 2 gpu

ssh -CAXY train-26850687-7d9k6.lijiahang.ailab-ai4chem.pod@h.pjlab.org.cn
ssh -CAXY train-20432845-nfg85.lijiahang.ailab-ai4chem.pod@h.pjlab.org.cn
ssh -CAXY train-95682593-l8zm2.lijiahang.ailab-ai4chem.pod@h.pjlab.org.cn
```
The identity key to access is ~/.ssh/id_pjlab_1

You can learn from `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast/.agent/2026-12-21/remote-exp` how to launch experiments in remote machines with GPU.

Notes:
* Run on remote machines with GPU, rather than on current machine which has no GPU.
* You can simply send commands to run through SSH to these machines which consume input from, generate output to, and use codes from `/mnt/shared-storage-gpfs2/lijiahang1/` and `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast-geom`. Remote machines are ONLY allowed to be sent commands for execution on GPU. If commands use environment and codes from `trajcast-geom/`, commands should explicitly use `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast-geom`rather than sending a copy of `trajcast-geom/` to remote machine. Other work, such as code change, wandb upload, should be all conducted in the current machine. 
* Be noted that there is a GPU occupation watchdog on each machine which free its occupation once you launch experiments on GPU and occupy them once they are free. Not considering watchdog. 
* For experiments not requiring GPU please run on this machine; sending commands to remote GPU machine only when GPU is necessary. Python environment is in `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast-geom/.venv`.
* Separate remote machines have no interconnection maybe. so if using DDP, only intra-machine DDP. But you can parallel execute independent experiments on them.
* Remote machines may have no network access. So maybe offline wandb needs to be used. And the current machine has network access, which will upload wandb time to time.
* All GPU the same type GPU.