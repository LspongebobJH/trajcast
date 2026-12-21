"""Geometry-dynamics-coupling aware self-supervised pretraining for TrajCast.

The pretraining model runs the TrajCast backbone with a sampled pseudo velocity and
predicts pseudo-trajectory edge vectors, edge lengths, and undirected three-body
angles from the final node embedding ``h_i^t`` and final edge message ``m_ij^K``.
"""

import copy
import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml
from e3nn.o3 import Irreps
from torch_geometric.loader import DataLoader

from trajcast.data._keys import (
    EDGE_MESSAGES_KEY,
    NODE_FEATURES_KEY,
    PRED_PSEUDO_EDGE_LENGTHS_KEY,
    PRED_PSEUDO_EDGE_VECTORS_KEY,
    PRED_PSEUDO_THREE_BODY_ANGLES_KEY,
    PSEUDO_EDGE_LENGTHS_KEY,
    PSEUDO_EDGE_VECTORS_KEY,
    PSEUDO_THREE_BODY_ANGLES_KEY,
    PSEUDO_VELOCITIES_KEY,
    THREE_BODY_EDGE_INDEX_KEY,
    VELOCITIES_KEY,
)
from trajcast.data.atomic_graph import AtomicGraph
from trajcast.data.dataset import AtomicGraphDataset
from trajcast.data.pseudo_trajectory import (
    compute_pseudo_geometry_targets_from_graph,
    sample_pseudo_velocities,
)
from trajcast.model.models import EfficientTrajCastModel
from trajcast.model.training import LR_STRATEGIES
from trajcast.model.utils import CustomChainedScheduler
from trajcast.utils.misc import ACTIVATION_FUNCTIONS

EDGE_VECTOR_SIGNAL = "edge_vector"
EDGE_LENGTH_SIGNAL = "edge_length"
THREE_BODY_ANGLE_SIGNAL = "three_body_angle"
DEFAULT_SIGNALS: Sequence[str] = (
    EDGE_VECTOR_SIGNAL,
    EDGE_LENGTH_SIGNAL,
    THREE_BODY_ANGLE_SIGNAL,
)


def normalize_signals(signals: Optional[Sequence[str]]) -> List[str]:
    """Validate and normalize the enabled pretraining signal names."""
    if signals is None:
        return list(DEFAULT_SIGNALS)
    if isinstance(signals, str):
        signals = [signals]
    normalized = list(dict.fromkeys(signals))
    if not normalized:
        raise ValueError("At least one pretraining signal must be enabled.")
    unknown = set(normalized) - set(DEFAULT_SIGNALS)
    if unknown:
        raise ValueError(
            f"Unknown pretraining signals: {sorted(unknown)}. "
            f"Allowed: {list(DEFAULT_SIGNALS)}."
        )
    return normalized


def scalar_component_indices(irreps: Irreps) -> torch.Tensor:
    """Flat indices of all l=0 components (both 0e and 0o) of an Irreps tensor."""
    indices: List[int] = []
    offset = 0
    for multiplicity, irrep in Irreps(irreps):
        block_size = multiplicity * irrep.dim
        if irrep.l == 0:
            indices.extend(range(offset, offset + block_size))
        offset += block_size
    return torch.tensor(indices, dtype=torch.long)


class GatedScalarMLP(torch.nn.Module):
    """Two-linear-layer scalar MLP with a gated activation in the middle."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: Optional[int] = None,
        activation: str = "silu",
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive.")
        if hidden_features is None:
            hidden_features = out_features
        if hidden_features <= 0:
            raise ValueError("hidden_features must be positive.")
        if activation not in ACTIVATION_FUNCTIONS:
            raise KeyError(f"Unknown activation '{activation}'.")

        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.linear_in = torch.nn.Linear(
            in_features, 2 * hidden_features, bias=bias
        )
        self.linear_out = torch.nn.Linear(
            hidden_features, out_features, bias=bias
        )
        self.activation = copy.deepcopy(ACTIVATION_FUNCTIONS[activation])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.linear_in(x).chunk(2, dim=-1)
        return self.linear_out(value * self.activation(gate))


class GeometryPretrainingModel(torch.nn.Module):
    """TrajCast backbone plus scalar geometry-prediction heads.

    ``config`` contains the ``EfficientTrajCastModel`` keys and an optional
    ``pretraining`` dict with: ``max_pseudo_timestep`` (tau, default 4), ``v_scale``
    (default 0.1), ``pseudo_timestep`` (default 1.0), ``signals`` (subset of
    ``edge_vector``, ``edge_length``, ``three_body_angle``), ``head_channels``,
    ``head_hidden_channels``, and ``activation`` (default ``silu``).
    """

    def __init__(
        self,
        config: Dict,
        backbone_config: Optional[Dict] = None,
    ) -> None:
        super().__init__()
        self.config = config
        pretraining_config = dict(config.get("pretraining", {}))

        if backbone_config is None:
            if "backbone" in config:
                backbone_config = dict(config["backbone"])
            else:
                backbone_config = {
                    key: value
                    for key, value in config.items()
                    if key != "pretraining"
                }
        else:
            backbone_config = dict(backbone_config)
        backbone_config["store_edge_messages"] = True

        self.backbone = EfficientTrajCastModel(
            config=backbone_config,
            rms_targets=1.0,
            mean_targets=0.0,
        )

        self.tau = int(pretraining_config.get("max_pseudo_timestep", 4))
        if self.tau < 0:
            raise ValueError("max_pseudo_timestep must be non-negative.")
        self.num_pseudo_steps = self.tau + 1
        self.v_scale = float(pretraining_config.get("v_scale", 0.1))
        if self.v_scale < 0:
            raise ValueError("v_scale must be non-negative.")
        self.pseudo_timestep = float(
            pretraining_config.get("pseudo_timestep", 1.0)
        )
        if self.pseudo_timestep <= 0:
            raise ValueError("pseudo_timestep must be positive.")

        self.signals = normalize_signals(pretraining_config.get("signals"))
        self.use_edge_vector = EDGE_VECTOR_SIGNAL in self.signals
        self.use_edge_length = EDGE_LENGTH_SIGNAL in self.signals
        self.use_three_body_angle = THREE_BODY_ANGLE_SIGNAL in self.signals

        default_head_channels = int(
            backbone_config.get("num_hidden_channels", 64)
        )
        self.head_channels = int(
            pretraining_config.get("head_channels", default_head_channels)
        )
        self.head_hidden_channels = int(
            pretraining_config.get(
                "head_hidden_channels", self.head_channels
            )
        )
        if self.head_channels <= 0 or self.head_hidden_channels <= 0:
            raise ValueError("head channel sizes must be positive.")
        self.activation = pretraining_config.get("activation", "silu")
        if self.activation not in ACTIVATION_FUNCTIONS:
            raise KeyError(f"Unknown activation '{self.activation}'.")

        node_scalar_indices = scalar_component_indices(
            self.backbone.final_node_features_irreps
        )
        edge_scalar_indices = scalar_component_indices(
            self.backbone.final_edge_message_irreps
        )
        if node_scalar_indices.numel() == 0 or edge_scalar_indices.numel() == 0:
            raise ValueError("Backbone embeddings have no l=0 scalar components.")
        self.register_buffer("node_scalar_indices", node_scalar_indices)
        self.register_buffer("edge_scalar_indices", edge_scalar_indices)

        self.node_mlp = GatedScalarMLP(
            in_features=node_scalar_indices.numel(),
            out_features=self.head_channels,
            hidden_features=self.head_hidden_channels,
            activation=self.activation,
        )
        self.edge_mlp = GatedScalarMLP(
            in_features=edge_scalar_indices.numel(),
            out_features=self.head_channels,
            hidden_features=self.head_hidden_channels,
            activation=self.activation,
        )

        if self.use_edge_vector or self.use_edge_length:
            self.edge_vector_head = torch.nn.Linear(
                self.head_channels, 3 * self.num_pseudo_steps
            )
        else:
            self.edge_vector_head = None

        if self.use_three_body_angle:
            self.three_body_angle_head = torch.nn.Linear(
                self.head_channels, self.num_pseudo_steps
            )
        else:
            self.three_body_angle_head = None

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return backbone weights with the ``backbone.`` prefix removed."""
        prefix = "backbone."
        return {
            key[len(prefix) :]: value
            for key, value in self.state_dict().items()
            if key.startswith(prefix)
        }

    def forward(self, data: AtomicGraph) -> AtomicGraph:
        original_velocities = data[VELOCITIES_KEY]
        pseudo_velocities = sample_pseudo_velocities(
            original_velocities, self.v_scale
        )
        data[PSEUDO_VELOCITIES_KEY] = pseudo_velocities

        targets = compute_pseudo_geometry_targets_from_graph(
            data=data,
            pseudo_velocities=pseudo_velocities,
            tau=self.tau,
            time_step=self.pseudo_timestep,
            include_three_body=self.use_three_body_angle,
        )
        for key, value in targets.items():
            data[key] = value

        data[VELOCITIES_KEY] = pseudo_velocities
        try:
            data = self.backbone.forward_backbone(data)
        finally:
            data[VELOCITIES_KEY] = original_velocities

        node_features = data[NODE_FEATURES_KEY]
        edge_messages = data[EDGE_MESSAGES_KEY]
        node_scalars = node_features[:, self.node_scalar_indices]
        edge_scalars = edge_messages[:, self.edge_scalar_indices]

        h_prime = self.node_mlp(node_scalars)
        m_prime = self.edge_mlp(edge_scalars)
        receiver = data.edge_index[0]
        sender = data.edge_index[1]
        h_ij_prime = m_prime + h_prime[receiver] + h_prime[sender]

        if self.edge_vector_head is not None:
            pred_edge_vectors = self.edge_vector_head(h_ij_prime).reshape(
                h_ij_prime.shape[0], 3, self.num_pseudo_steps
            )
            data[PRED_PSEUDO_EDGE_VECTORS_KEY] = pred_edge_vectors
            data[PRED_PSEUDO_EDGE_LENGTHS_KEY] = torch.linalg.norm(
                pred_edge_vectors, dim=1
            )

        if self.three_body_angle_head is not None:
            triple_edge_index = data[THREE_BODY_EDGE_INDEX_KEY]
            edge_ij = h_ij_prime[triple_edge_index[0]]
            edge_ik = h_ij_prime[triple_edge_index[1]]
            pred_angles = self.three_body_angle_head(edge_ij + edge_ik).reshape(
                triple_edge_index.shape[1], self.num_pseudo_steps
            )
            data[PRED_PSEUDO_THREE_BODY_ANGLES_KEY] = pred_angles

        return data


class GeometryPretrainingLoss(torch.nn.Module):
    """Weighted MSE loss for pseudo-trajectory geometry predictions.

    Edge vectors and three-body angles use ordinary MSE. Edge lengths use MSE on
    the squared lengths ``(pred^2 - target^2)^2`` to avoid unstable square roots.
    """

    def __init__(
        self,
        signals: Optional[Sequence[str]] = None,
        weights: Optional[Dict[str, float]] = None,
        return_individual_losses: bool = False,
    ) -> None:
        super().__init__()
        self.signals = normalize_signals(signals)
        weights = {} if weights is None else weights
        unknown_weights = set(weights) - set(DEFAULT_SIGNALS)
        if unknown_weights:
            raise ValueError(
                f"Unknown signal weights: {sorted(unknown_weights)}."
            )
        self.weights = {}
        for signal in self.signals:
            weight = float(weights.get(signal, 1.0))
            if weight < 0:
                raise ValueError("Signal weights must be non-negative.")
            self.weights[signal] = weight
        self.return_individual_losses = return_individual_losses

    @staticmethod
    def _mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if prediction.numel() == 0:
            return prediction.sum()
        return torch.mean((prediction - target).pow(2))

    def forward(self, data: AtomicGraph):
        losses = {}
        if EDGE_VECTOR_SIGNAL in self.signals:
            losses[EDGE_VECTOR_SIGNAL] = self._mse(
                data[PRED_PSEUDO_EDGE_VECTORS_KEY],
                data[PSEUDO_EDGE_VECTORS_KEY],
            )
        if EDGE_LENGTH_SIGNAL in self.signals:
            losses[EDGE_LENGTH_SIGNAL] = self._mse(
                data[PRED_PSEUDO_EDGE_LENGTHS_KEY].pow(2),
                data[PSEUDO_EDGE_LENGTHS_KEY].pow(2),
            )
        if THREE_BODY_ANGLE_SIGNAL in self.signals:
            losses[THREE_BODY_ANGLE_SIGNAL] = self._mse(
                data[PRED_PSEUDO_THREE_BODY_ANGLES_KEY],
                data[PSEUDO_THREE_BODY_ANGLES_KEY],
            )

        if self.return_individual_losses:
            return losses

        weighted_losses = [
            self.weights[signal] * loss for signal, loss in losses.items()
        ]
        return torch.stack(weighted_losses).sum()


class GeometryPretrainingTrainer:
    """Minimal trainer for ``GeometryPretrainingModel``.

    Config keys are ``model`` (backbone keys plus a ``pretraining`` dict), ``data``
    (``AtomicGraphDataset`` kwargs), and ``training`` with ``seed``, ``device``,
    ``batch_size``, ``num_epochs``, ``optimizer``, ``optimizer_settings``,
    ``max_grad_norm``, optional ``scheduler``/``scheduler_settings``/
    ``chained_scheduler_hp``, ``log_dir``, ``wandb_settings``, and
    ``model_save_path``.
    """

    _allowed_train_attrs = {
        "seed",
        "device",
        "batch_size",
        "num_epochs",
        "optimizer",
        "optimizer_settings",
        "max_grad_norm",
        "scheduler",
        "scheduler_settings",
        "chained_scheduler_hp",
        "log_dir",
        "wandb_settings",
        "model_save_path",
        "val_batch_size",
        "max_steps",
        "eval_every_steps",
        "log_every_steps",
        "best_backbone_save_path",
        "metrics_save_path",
        "num_workers",
        "pin_memory",
    }

    def __init__(self, config: Dict, dataset=None, val_dataset=None) -> None:
        self.config = config
        train_config = dict(config.get("training", {}))
        unknown_keys = set(train_config) - self._allowed_train_attrs
        if unknown_keys:
            raise ValueError(
                f"Training keys not allowed: {sorted(unknown_keys)}."
            )
        self.train_config = train_config

        model_config = self.config["model"]
        pretraining_config = dict(model_config.get("pretraining", {}))

        precision = model_config.get("precision", 32)
        if precision not in (32, 64):
            raise ValueError("precision must be 32 or 64.")
        torch.set_default_dtype(
            torch.float64 if precision == 64 else torch.float32
        )

        self.seed = int(train_config.get("seed", 42))
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.device = torch.device(train_config.get("device", "cpu"))
        self.batch_size = int(train_config.get("batch_size", 2))
        self.num_epochs = int(train_config.get("num_epochs", 1))
        if self.batch_size <= 0 or self.num_epochs < 0:
            raise ValueError("batch_size must be positive and num_epochs >= 0.")

        if dataset is None:
            self.dataset = AtomicGraphDataset(**config["data"])
        else:
            self.dataset = dataset
        if len(self.dataset) == 0:
            raise ValueError("The pretraining dataset is empty.")
        first_graph = self.dataset[0]
        if VELOCITIES_KEY not in first_graph.to_dict():
            raise KeyError(
                "Pretraining graphs must contain a 'velocities' field."
            )

        if val_dataset is None and config.get("val_data"):
            val_dataset = AtomicGraphDataset(**config["val_data"])
        self.val_dataset = val_dataset
        if self.val_dataset is not None:
            if len(self.val_dataset) == 0:
                raise ValueError("The pretraining validation dataset is empty.")
            first_val_graph = self.val_dataset[0]
            if VELOCITIES_KEY not in first_val_graph.to_dict():
                raise KeyError(
                    "Pretraining validation graphs must contain a 'velocities' "
                    "field."
                )

        if not model_config.get("avg_num_neighbors"):
            model_config["avg_num_neighbors"] = (
                torch.tensor(
                    [data.num_edges / data.num_nodes for data in self.dataset],
                    dtype=torch.float32,
                )
                .mean()
                .item()
            )

        self.model = GeometryPretrainingModel(config=model_config).to(
            self.device
        )
        self.loss_function = GeometryPretrainingLoss(
            signals=self.model.signals,
            weights=pretraining_config.get("signal_weights"),
        )
        self.signal_loss_function = GeometryPretrainingLoss(
            signals=self.model.signals,
            return_individual_losses=True,
        )

        optimizer_name = str(
            train_config.get("optimizer", "adam")
        ).lower()
        optimizer_map = {
            "sgd": torch.optim.SGD,
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
        }
        if optimizer_name not in optimizer_map:
            raise KeyError(f"Unknown optimizer '{optimizer_name}'.")
        self.optimizer = optimizer_map[optimizer_name](
            self.model.parameters(),
            **dict(train_config.get("optimizer_settings", {}) or {}),
        )
        self.max_grad_norm = float(
            train_config.get("max_grad_norm", float("inf"))
        )
        self.log_dir = train_config.get("log_dir")
        self.wandb_settings = train_config.get("wandb_settings")
        self.model_save_path = train_config.get("model_save_path")
        self.val_batch_size = int(
            train_config.get("val_batch_size", self.batch_size)
        )
        if self.val_batch_size <= 0:
            raise ValueError("val_batch_size must be positive.")
        max_steps = train_config.get("max_steps")
        self.max_steps = None if max_steps is None else int(max_steps)
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        self.eval_every_steps = int(
            train_config.get("eval_every_steps", 0) or 0
        )
        if self.eval_every_steps < 0:
            raise ValueError("eval_every_steps must be non-negative.")
        self.log_every_steps = int(
            train_config.get("log_every_steps", 0) or 0
        )
        if self.log_every_steps < 0:
            raise ValueError("log_every_steps must be non-negative.")
        self.best_backbone_save_path = train_config.get(
            "best_backbone_save_path"
        )
        self.metrics_save_path = train_config.get("metrics_save_path")
        self.num_workers = int(train_config.get("num_workers", 0))
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        self.pin_memory = bool(train_config.get("pin_memory", False))
        self.best_val_loss = float("inf")
        self.eval_history: List[Dict] = []
        self.wandb_run = None
        self.log_file_handler = None
        self.log_file_path = None
        self.history: List[float] = []

    @classmethod
    def build_from_yaml(cls, filename: str, *args, **kwargs):
        if not os.path.exists(filename):
            raise FileNotFoundError(
                f"Could not find the file under the path {filename}"
            )
        with open(filename, "r") as file:
            config = yaml.load(file, Loader=yaml.FullLoader)
        return cls(config=config, *args, **kwargs)

    def create_logger(self, directory: Optional[str] = None) -> str:
        """Attach a timestamped file handler to the root logger."""
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s.%(msecs)03d %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        directory = directory or os.path.join(os.getcwd(), "logs")
        os.makedirs(name=directory, exist_ok=True)
        path = os.path.join(
            directory, f"log_{str(int(datetime.timestamp(datetime.now())))}.txt"
        )
        file_handler = logging.FileHandler(path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        self.log_file_handler = file_handler
        self.log_file_path = path
        return path

    def _build_scheduler(self, data_loader: DataLoader):
        scheduler = self.train_config.get("scheduler")
        if not scheduler:
            return None, True
        scheduler_settings = self.train_config.get("scheduler_settings")
        chained_scheduler_hp = self.train_config.get("chained_scheduler_hp")
        scheduler_list = [scheduler] if isinstance(scheduler, str) else list(scheduler)
        if scheduler_settings:
            if not set(scheduler_list).issubset(set(scheduler_settings.keys())):
                raise KeyError(
                    "The keys in scheduler_settings should correspond to the declared schedulers."
                )
        else:
            raise TypeError(
                "Scheduler attribute is present but scheduler_settings is absent."
            )
        if not chained_scheduler_hp:
            raise KeyError(
                "chained_scheduler_hp is not specified. Please specify it."
            )
        milestones = list(chained_scheduler_hp["milestones"])
        per_epoch = chained_scheduler_hp.get("per_epoch", True)
        monitor_lr_scheduler = chained_scheduler_hp.get(
            "monitor_lr_scheduler", False
        )
        schedulers = [
            LR_STRATEGIES[sched](
                self.optimizer, **scheduler_settings.get(sched, {})
            )
            for sched in scheduler_list
        ]
        total_steps = 1 if per_epoch else len(data_loader)
        lr_scheduler = CustomChainedScheduler(
            per_epoch,
            schedulers,
            milestones,
            self.num_epochs,
            total_steps,
            monitor_lr_scheduler,
            scheduler_list,
        )
        return lr_scheduler, per_epoch

    def _train_epoch(
        self,
        data_loader: DataLoader,
        lr_scheduler=None,
        per_epoch: bool = True,
    ):
        self.model.train()
        running_loss = 0.0
        signal_sums = {signal: 0.0 for signal in self.model.signals}
        num_batches = 0
        for data_batch in data_loader:
            data_batch = data_batch.to(
                self.device, non_blocking=self.pin_memory
            )
            self.optimizer.zero_grad()
            data_batch = self.model(data_batch)
            loss = self.loss_function(data_batch)
            loss.backward()
            if self.max_grad_norm != float("inf"):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.max_grad_norm
                )
            self.optimizer.step()
            if lr_scheduler is not None and not per_epoch:
                lr_scheduler.step(float(loss.detach()))
            with torch.no_grad():
                individual = self.signal_loss_function(data_batch)
            for signal, value in individual.items():
                signal_sums[signal] += float(value)
            running_loss += float(loss.detach())
            num_batches += 1
        denom = max(num_batches, 1)
        return (
            running_loss / denom,
            {signal: value / denom for signal, value in signal_sums.items()},
        )

    def _validate(self, val_loader):
        if val_loader is None:
            return None, {}
        self.model.eval()
        total_loss = 0.0
        total_weight = 0
        signal_sums = {signal: 0.0 for signal in self.model.signals}
        with torch.no_grad():
            for data_batch in val_loader:
                data_batch = data_batch.to(
                    self.device, non_blocking=self.pin_memory
                )
                data_batch = self.model(data_batch)
                loss = self.loss_function(data_batch)
                weight = int(data_batch.num_graphs)
                total_loss += float(loss.detach()) * weight
                total_weight += weight
                individual = self.signal_loss_function(data_batch)
                for signal, value in individual.items():
                    signal_sums[signal] += float(value) * weight
        self.model.train()
        if total_weight == 0:
            return None, {}
        return (
            total_loss / total_weight,
            {
                signal: value / total_weight
                for signal, value in signal_sums.items()
            },
        )

    def _save_best_backbone(self, val_loss, step: int) -> None:
        if self.best_backbone_save_path is None or val_loss is None:
            return
        if val_loss >= self.best_val_loss:
            return
        self.best_val_loss = float(val_loss)
        directory = os.path.dirname(self.best_backbone_save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(
            self.model.backbone_state_dict(), self.best_backbone_save_path
        )
        logging.info(
            "Saved new best backbone (val_loss=%.6f, step=%d) to %s.",
            val_loss,
            step,
            self.best_backbone_save_path,
        )

    def _current_lr(self, lr_scheduler) -> float:
        if lr_scheduler is not None:
            return float(lr_scheduler.return_lr(self.optimizer))
        return float(self.optimizer.param_groups[0]["lr"])

    def _train_epochs(
        self,
        data_loader: DataLoader,
        val_loader: Optional[DataLoader],
        lr_scheduler,
        per_epoch: bool,
    ) -> None:
        for epoch in range(self.num_epochs):
            epoch_start = time.time()
            epoch_loss, train_signals = self._train_epoch(
                data_loader, lr_scheduler=lr_scheduler, per_epoch=per_epoch
            )
            lr_rate = self._current_lr(lr_scheduler)
            if lr_scheduler is not None and per_epoch:
                lr_scheduler.step(epoch_loss)
            epoch_time = time.time() - epoch_start
            val_loss, val_signals = self._validate(val_loader)
            if val_loss is not None:
                self._save_best_backbone(val_loss, epoch)
            self.history.append(epoch_loss)

            record = {
                "epoch": epoch,
                "step": (epoch + 1) * len(data_loader),
                "train_loss": float(epoch_loss),
                "val_loss": None if val_loss is None else float(val_loss),
                "lr": float(lr_rate),
                "epoch_time_s": float(epoch_time),
            }
            for signal, value in train_signals.items():
                record[f"train_{signal}"] = float(value)
            for signal, value in val_signals.items():
                record[f"val_{signal}"] = float(value)
            self.eval_history.append(record)

            if val_loss is None:
                logging.info(
                    "Epoch %d: train_loss=%.6f; lr=%.6g; time=%.2fs.",
                    epoch,
                    epoch_loss,
                    lr_rate,
                    epoch_time,
                )
            else:
                logging.info(
                    "Epoch %d: train_loss=%.6f; val_loss=%.6f; lr=%.6g; "
                    "time=%.2fs.",
                    epoch,
                    epoch_loss,
                    val_loss,
                    lr_rate,
                    epoch_time,
                )
            if train_signals or val_signals:
                logging.info(
                    "Epoch %d signals: %s.",
                    epoch,
                    ", ".join(
                        f"{name}={value:.6f}"
                        for name, value in sorted(
                            {
                                **{f"train_{k}": v for k, v in train_signals.items()},
                                **{f"val_{k}": v for k, v in val_signals.items()},
                            }.items()
                        )
                    ),
                )
            if self.wandb_run is not None:
                import wandb

                log_dict = {
                    "train/loss": float(epoch_loss),
                    "lr": float(lr_rate),
                    "epoch_time_s": epoch_time,
                    "epoch": epoch,
                }
                if val_loss is not None:
                    log_dict["val/loss"] = float(val_loss)
                for signal, value in train_signals.items():
                    log_dict[f"train/{signal}"] = float(value)
                for signal, value in val_signals.items():
                    log_dict[f"val/{signal}"] = float(value)
                wandb.log(log_dict, step=epoch)

    def _train_max_steps(
        self,
        data_loader: DataLoader,
        val_loader: Optional[DataLoader],
        lr_scheduler,
        per_epoch: bool,
    ) -> None:
        eval_every = self.eval_every_steps or max(1, len(data_loader))
        log_every = self.log_every_steps
        steps_done = 0
        epoch_index = 0
        interval_loss_sum = 0.0
        interval_signal_sums = {signal: 0.0 for signal in self.model.signals}
        interval_batches = 0
        total_loss_sum = 0.0
        total_batches = 0
        last_event_time = time.time()
        self.model.train()
        while steps_done < self.max_steps:
            for data_batch in data_loader:
                data_batch = data_batch.to(
                    self.device, non_blocking=self.pin_memory
                )
                self.optimizer.zero_grad()
                data_batch = self.model(data_batch)
                loss = self.loss_function(data_batch)
                loss.backward()
                if self.max_grad_norm != float("inf"):
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.max_grad_norm
                    )
                self.optimizer.step()
                if lr_scheduler is not None and not per_epoch:
                    lr_scheduler.step(float(loss.detach()))
                with torch.no_grad():
                    individual = self.signal_loss_function(data_batch)
                loss_value = float(loss.detach())
                steps_done += 1
                interval_batches += 1
                interval_loss_sum += loss_value
                total_batches += 1
                total_loss_sum += loss_value
                for signal, value in individual.items():
                    interval_signal_sums[signal] += float(value)

                lr_rate = self._current_lr(lr_scheduler)
                is_eval_step = (
                    steps_done % eval_every == 0
                    or steps_done >= self.max_steps
                )
                if (
                    log_every
                    and steps_done % log_every == 0
                    and not is_eval_step
                ):
                    now = time.time()
                    avg_loss = total_loss_sum / max(total_batches, 1)
                    logging.info(
                        "Step %d: train_loss=%.6f; lr=%.6g; time=%.2fs.",
                        steps_done,
                        avg_loss,
                        lr_rate,
                        now - last_event_time,
                    )
                    if self.wandb_run is not None:
                        import wandb

                        wandb.log(
                            {
                                "train/loss": float(avg_loss),
                                "lr": float(lr_rate),
                                "epoch_time_s": now - last_event_time,
                                "epoch": epoch_index,
                                "step": steps_done,
                            },
                            step=steps_done,
                        )
                    last_event_time = now

                if is_eval_step:
                    val_loss, val_signals = self._validate(val_loader)
                    if val_loss is not None:
                        self._save_best_backbone(val_loss, steps_done)
                    lr_rate = self._current_lr(lr_scheduler)
                    now = time.time()
                    avg_train = interval_loss_sum / max(interval_batches, 1)
                    avg_train_signals = {
                        signal: value / max(interval_batches, 1)
                        for signal, value in interval_signal_sums.items()
                    }
                    record = {
                        "epoch": epoch_index,
                        "step": steps_done,
                        "train_loss": float(avg_train),
                        "val_loss": (
                            None if val_loss is None else float(val_loss)
                        ),
                        "lr": float(lr_rate),
                        "epoch_time_s": float(now - last_event_time),
                    }
                    for signal, value in avg_train_signals.items():
                        record[f"train_{signal}"] = float(value)
                    for signal, value in val_signals.items():
                        record[f"val_{signal}"] = float(value)
                    self.eval_history.append(record)
                    self.history.append(float(avg_train))

                    if val_loss is None:
                        logging.info(
                            "Step %d: train_loss=%.6f; lr=%.6g; time=%.2fs.",
                            steps_done,
                            avg_train,
                            lr_rate,
                            now - last_event_time,
                        )
                    else:
                        logging.info(
                            "Step %d: train_loss=%.6f; val_loss=%.6f; "
                            "lr=%.6g; time=%.2fs.",
                            steps_done,
                            avg_train,
                            val_loss,
                            lr_rate,
                            now - last_event_time,
                        )
                    logging.info(
                        "Step %d signals: %s.",
                        steps_done,
                        ", ".join(
                            f"{name}={value:.6f}"
                            for name, value in sorted(
                                {
                                    **{
                                        f"train_{k}": v
                                        for k, v in avg_train_signals.items()
                                    },
                                    **{
                                        f"val_{k}": v
                                        for k, v in val_signals.items()
                                    },
                                }.items()
                            )
                        ),
                    )
                    if self.wandb_run is not None:
                        import wandb

                        log_dict = {
                            "train/loss": float(avg_train),
                            "lr": float(lr_rate),
                            "epoch_time_s": now - last_event_time,
                            "epoch": epoch_index,
                            "step": steps_done,
                        }
                        if val_loss is not None:
                            log_dict["val/loss"] = float(val_loss)
                        for signal, value in avg_train_signals.items():
                            log_dict[f"train/{signal}"] = float(value)
                        for signal, value in val_signals.items():
                            log_dict[f"val/{signal}"] = float(value)
                        wandb.log(log_dict, step=steps_done)

                    last_event_time = now
                    interval_loss_sum = 0.0
                    interval_batches = 0
                    interval_signal_sums = {
                        signal: 0.0 for signal in self.model.signals
                    }
                if steps_done >= self.max_steps:
                    break
            if lr_scheduler is not None and per_epoch:
                loss_for_scheduler = (
                    self.eval_history[-1]["train_loss"]
                    if self.eval_history
                    else 0.0
                )
                lr_scheduler.step(loss_for_scheduler)
            epoch_index += 1

    def train(self) -> List[float]:
        data_loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )
        val_loader = None
        if self.val_dataset is not None:
            val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.val_batch_size,
                shuffle=False,
                pin_memory=self.pin_memory,
            )
        lr_scheduler, per_epoch = self._build_scheduler(data_loader)

        log_dir = self.log_dir
        if log_dir is None:
            wandb_dir = (self.wandb_settings or {}).get("dir")
            if wandb_dir:
                log_dir = os.path.join(os.path.dirname(wandb_dir), "logs")
            else:
                log_dir = os.path.join(os.getcwd(), "logs")
        self.create_logger(directory=log_dir)
        logging.info("You are using TrajCast geometry pretraining.")
        logging.info(f"Using {len(self.dataset)} configurations for training.")
        if self.val_dataset is not None:
            logging.info(
                f"Using {len(self.val_dataset)} configurations for validation."
            )
        data_config = self.config.get("data")
        if data_config:
            logging.info(
                f"Training files are stored under root: {data_config.get('root')} "
                f"with the filenames: {data_config.get('files')}."
            )
        logging.info(f"Model config: {self.model.config}")
        logging.info(f"Precision {torch.get_default_dtype()}")
        logging.info(f"Training parameters: {self.train_config}")
        n_params = int(
            sum(np.prod(param.shape) for param in self.model.parameters())
        )
        logging.info(f"Number of model parameters: {n_params}")

        self.wandb_run = None
        if self.wandb_settings:
            import wandb

            wandb_kwargs = dict(self.wandb_settings)
            wandb_kwargs.setdefault("config", self.config)
            self.wandb_run = wandb.init(**wandb_kwargs)

        train_start = time.time()
        self.history = []
        self.eval_history = []
        self.best_val_loss = float("inf")
        logging.info("Started training.")
        if self.max_steps is not None:
            self._train_max_steps(
                data_loader,
                val_loader,
                lr_scheduler=lr_scheduler,
                per_epoch=per_epoch,
            )
        else:
            self._train_epochs(
                data_loader,
                val_loader,
                lr_scheduler=lr_scheduler,
                per_epoch=per_epoch,
            )

        if self.model_save_path:
            directory = os.path.dirname(self.model_save_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            torch.save(self.model.state_dict(), self.model_save_path)
            logging.info("Final model saved to %s.", self.model_save_path)

        training_time = time.time() - train_start
        if self.metrics_save_path:
            directory = os.path.dirname(self.metrics_save_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            metrics = {
                "config": self.config,
                "eval_history": self.eval_history,
                "best_val_loss": (
                    None
                    if not np.isfinite(self.best_val_loss)
                    else float(self.best_val_loss)
                ),
                "dataset_size": len(self.dataset),
                "val_dataset_size": (
                    None
                    if self.val_dataset is None
                    else len(self.val_dataset)
                ),
                "num_parameters": n_params,
                "training_time_s": training_time,
            }
            with open(self.metrics_save_path, "w") as metrics_file:
                json.dump(metrics, metrics_file, indent=2)
            logging.info("Metrics saved to %s.", self.metrics_save_path)
        logging.info("Training done.")

        if self.wandb_run is not None:
            import wandb

            wandb.summary["num_parameters"] = n_params
            wandb.summary["training_time_s"] = training_time
            if self.model_save_path:
                wandb.summary["final_model_path"] = self.model_save_path
            if self.best_backbone_save_path:
                wandb.summary["best_backbone_save_path"] = (
                    self.best_backbone_save_path
                )
            if np.isfinite(self.best_val_loss):
                wandb.summary["best_val_loss"] = float(self.best_val_loss)
            wandb.finish()
            self.wandb_run = None
        if self.log_file_handler is not None:
            logging.getLogger().removeHandler(self.log_file_handler)
            self.log_file_handler.close()
            self.log_file_handler = None
        return self.history
