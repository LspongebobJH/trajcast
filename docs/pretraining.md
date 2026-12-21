# Geometry pretraining for TrajCast

TrajCast's geometry pretraining is self-supervised: it needs only atomic positions
and velocities, not displacement or velocity targets. For each graph it samples a
pseudo velocity, moves atoms along that constant velocity through `tau + 1` pseudo
steps, and asks the model to predict the resulting edge vectors, edge lengths, and
undirected three-body angles from the TrajCast backbone's final node embedding and
final edge message.

<details>
<summary>Usage</summary>

### Quick start

```python
from trajcast.model.pretraining import GeometryPretrainingTrainer

trainer = GeometryPretrainingTrainer.build_from_yaml(
    "examples/pretraining/config.yaml"
)
history = trainer.train()  # list of epoch losses
```

`examples/pretraining/config.yaml` is a small smoke config on the repository's
aspirin test data. Replace its `data` section with your own extxyz trajectory whose
graphs carry a `velocities` field. Training writes a timestamped log file under
`training.log_dir` (or a `logs/` folder derived from `wandb_settings.dir`) and logs
epoch metrics to W&B when `wandb_settings` is configured; TensorBoard is not used.

### Model-only usage

```python
from trajcast.model.pretraining import (
    GeometryPretrainingLoss,
    GeometryPretrainingModel,
)

model = GeometryPretrainingModel(config=model_config)
loss_fn = GeometryPretrainingLoss(
    signals=model.signals,
    weights=model_config["pretraining"].get("signal_weights"),
)

graph = model(graph)        # adds targets and predictions to the graph
loss = loss_fn(graph)       # scalar pretraining loss
```

### Transfer to fine-tuning

```python
from trajcast.model.models import EfficientTrajCastModel

backbone = EfficientTrajCastModel(config=model_config)
backbone.load_state_dict(model.backbone_state_dict())
```

For the finetuning `Trainer`, add `pretrained_ckpt: path/to/best_backbone.pt`
under the `training` config. `load_pretrained_backbone`
(`trajcast/model/checkpoint.py`) accepts a stripped backbone state dict or a full
`GeometryPretrainingModel` state dict (head keys ignored) and keeps the
finetuning model's recomputed `rms_targets`, `mean_targets`, `avg_num_neighbors`
and `_conservation.*` buffers.

`AtomicGraphDataset(..., subset_size=N)` keeps only the first `N` graphs of a
processed dataset (used for X% pretraining trajectory and Y% finetuning subsets).

</details>

<details>
<summary>Details</summary>

### Pseudo trajectory and targets

For atom `i` at frame `t`:

- Pseudo velocity: `v'^t_i = v^t_i + sigma_i * eps_i`, `eps_i ~ N(0, I_3)`,
  `sigma_i = ||v^t_i||_2 * v_scale`.
- Pseudo positions: `r'^{t+s}_i = r^t_i + s * pseudo_timestep * v'^t_i` for
  `s = 0, ..., tau`; `v'^t_i` is constant over pseudo steps.
- Fixed initial graph edges `(i, j)` with `r'_ij = r'_j - r'_i + shifts`
  (periodic shifts included; zero for non-periodic graphs).
- Targets:
  - `pseudo_edge_vectors`: `S_ev` shape `[M, 3, tau + 1]`.
  - `pseudo_edge_lengths`: `S_el = ||S_ev||_2` shape `[M, tau + 1]`.
  - `three_body_edge_index`: `[2, T]`, unordered neighbor pairs `{j, k}` per center
    `i` (each pair once).
  - `pseudo_three_body_angles`: `S_tba` shape `[T, tau + 1]`, with
    `theta_{jik} = arccos((r_ij . r_ik) / (||r_ij|| ||r_ik||))`.

### Geometry head

- `F_backbone` receives the sampled pseudo velocity `v'^t` as the graph velocity (the
  original `velocities` field is restored afterwards). The backbone is
  `EfficientTrajCastModel`'s encoding + message-passing stack; readout and momentum
  conservation are skipped.
- `h_i^t` is the final node embedding `node_features`; `m_ij^K` is the final
  message-passing layer's pre-pooling edge message stored as `edge_messages`.
- `MLP_n` and `MLP_e` are scalar MLPs (`GatedScalarMLP`: two `nn.Linear` layers with a
  gated activation in between) taking all `l=0` components (`0e + 0o`) of `h_i^t` and
  `m_ij^K`.
- `h_i'^t = MLP_n(h_i^t)`,
  `h_ij'^t = MLP_e(m_ij^K) + h_i'^t + h_j'^t`.
- Predictions:
  - `hat S_ev = Linear(h_ij'^t)` shape `[M, 3, tau + 1]`.
  - `hat S_el = ||hat S_ev||_2` shape `[M, tau + 1]`.
  - `hat S_tba = Linear(h_ij'^t + h_ik'^t)` shape `[T, tau + 1]`.

### Loss

- Edge vector: `MSE(hat S_ev, S_ev)`.
- Edge length: `MSE(hat S_el^2, S_el^2)` (squared values for stability).
- Three-body angle: `MSE(hat S_tba, S_tba)`.

`signal_weights` in the `pretraining` config scales each enabled term; `signals`
selects the subset.

### Configuration keys (under `model.pretraining`)

| Key | Default | Meaning |
|---|---|---|
| `max_pseudo_timestep` | `4` | `tau`, number of pseudo steps is `tau + 1` |
| `v_scale` | `0.1` | scales `sigma_i = ||v^t_i||_2 * v_scale` |
| `pseudo_timestep` | `1.0` | time per pseudo step (fs) |
| `signals` | all three | subset of `edge_vector`, `edge_length`, `three_body_angle` |
| `signal_weights` | `1.0` each | loss weights per signal |
| `head_channels` | backbone hidden channels | output width of `MLP_n`/`MLP_e` |
| `head_hidden_channels` | `head_channels` | hidden width of the scalar MLPs |
| `activation` | `silu` | gated activation name |

### Training configuration keys (under `training`)

| Key | Default | Meaning |
|---|---|---|
| `seed` | `42` | seeds torch, CUDA, and numpy for reproducibility |
| `device` | `cpu` | training device |
| `batch_size` | `2` | mini-batch size (matches the example config for now) |
| `num_epochs` | `1` | number of epochs |
| `optimizer` | `adam` | `sgd`, `adam`, or `adamw` |
| `optimizer_settings` | `{}` | passed to the optimizer (supports e.g. `lr`, `amsgrad`) |
| `max_grad_norm` | `inf` | gradient clipping norm |
| `scheduler` / `scheduler_settings` / `chained_scheduler_hp` | unset | same scheduler schema as `Trainer` (`LR_STRATEGIES` + `CustomChainedScheduler`); `per_epoch: true` steps once per epoch |
| `log_dir` | `./logs` or derived from `wandb_settings.dir` | file logger directory |
| `wandb_settings` | unset | passed to `wandb.init`; epoch loss/lr/time are logged |
| `model_save_path` | unset | optional path for final model state dict |
| `val_batch_size` | `batch_size` | validation loader batch size |
| `max_steps` | unset | if set, train for this many optimizer steps instead of epochs |
| `eval_every_steps` | `0` (one epoch) | validation interval in steps for `max_steps` mode |
| `log_every_steps` | `0` | logging/wandb interval in steps for `max_steps` mode |
| `best_backbone_save_path` | unset | save `backbone_state_dict()` on best val loss |
| `metrics_save_path` | unset | write eval history/metrics JSON at the end |
| `num_workers` | `0` | training DataLoader workers (`persistent_workers` when > 0) |
| `pin_memory` | `false` | pin DataLoader memory and use non-blocking device transfer |

A top-level `val_data` dict (same keys as `data`) builds the optional validation
dataset; per-signal train/val MSEs are logged alongside the weighted total loss.

If `avg_num_neighbors` is omitted from the model section, the trainer computes it
from the dataset as the mean of `num_edges / num_nodes` (same as finetuning).

### Graph fields added by the model

| Field | Shape |
|---|---|
| `pseudo_velocities` | `[N, 3]` |
| `pseudo_edge_vectors`, `pred_pseudo_edge_vectors` | `[M, 3, tau + 1]` |
| `pseudo_edge_lengths`, `pred_pseudo_edge_lengths` | `[M, tau + 1]` |
| `three_body_edge_index` | `[2, T]` |
| `pseudo_three_body_angles`, `pred_pseudo_three_body_angles` | `[T, tau + 1]` |
| `edge_messages` | `[M, D_edge_message]` |

### Implementation map

- `trajcast/data/pseudo_trajectory.py`: velocity sampling, pseudo positions, unordered
  triple construction, geometry targets.
- `trajcast/model/pretraining.py`: `GatedScalarMLP`, `GeometryPretrainingModel`,
  `GeometryPretrainingLoss`, `GeometryPretrainingTrainer`.
- `trajcast/nn/_message_passing.py`, `trajcast/model/models.py`: final edge-message
  storage and `EfficientTrajCastModel.forward_backbone`.
- `tests/unit/data/test_pseudo_trajectory.py`,
  `tests/unit/model/test_pretraining.py`: unit tests.

</details>
