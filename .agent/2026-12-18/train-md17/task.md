# Training Trajcast on MD17 dataset

MD17: `data/`
reference codebase: GeoTDM using MD17 data, providing reference codes for data loading and usage: `/mnt/shared-storage-gpfs2/lijiahang1/jobs/GeoTDM`

This task aims to train TrajCast on uracil from MD17. 

1. Deploy the TrajCast env into the local `.venv`. if using uv, cache to `/mnt/shared-storage-gpfs2/lijiahang1` rather than the home directory.
2. Train TrajCast on uracil from MD17. Conditional Generation.
3. Evaluation with metrics Average Discrepancy Error (ADE) and Final Discrepancy Error (FDE).

Check reference codebase for data split and usage, metrics codes, evaluation protocal, etc. The evaluation protocal follows reference codebase.

Notes:
* The objective is not to find the best checkpoint, but to find a rough range of TrajCast performance. So conduct some light hyperparameter sweep, and every setting takes 3 different seeds for average would be enough.
* The hyperparameter sweep real objective is to find settings that can exhaust GPU computing resource with faster training and convergence and less time to finish experiments, by such as calibrating batch size and learning rate, etc.
* Follow `/mnt/shared-storage-gpfs2/lijiahang1/jobs/GeoTDM/.agent/reproduction_2026-12-15` to see what files need to be maintained, especially exp_report.md containing experiment setting and results, exp_progress.md containing incremental experimental logs. 
* You have 4 GPU. There is a watch dog occupying GPU resource. Don't consider the watch dog since it will release resource once you launch tasks on GPU. And the dog will occupy GPU again once they are idle.