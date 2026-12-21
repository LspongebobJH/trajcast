import json
import math
import os
import shutil
import tempfile
import unittest
from unittest import mock

import ase.io
import torch
import yaml
from e3nn.o3 import Irreps
from torch_geometric.data import Batch

from trajcast.data._keys import (
    DISPLACEMENTS_KEY,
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
    UPDATE_VELOCITIES_KEY,
    VELOCITIES_KEY,
)
from trajcast.data.atomic_graph import AtomicGraph
from trajcast.data.pseudo_trajectory import build_three_body_triples
from trajcast.model.checkpoint import load_pretrained_backbone
from trajcast.model.models import EfficientTrajCastModel
from trajcast.model.pretraining import (
    GeometryPretrainingLoss,
    GeometryPretrainingModel,
    GeometryPretrainingTrainer,
    GatedScalarMLP,
    scalar_component_indices,
)
from trajcast.model.training import Trainer
from trajcast.utils.misc import (
    convert_ase_atoms_to_dictionary,
    format_values_in_dictionary,
)


def make_backbone_config(
    num_hidden_channels=8,
    num_mp_layers=2,
    max_rotation_order=2,
    num_chem_elements=2,
    store_edge_messages=False,
):
    return {
        "num_chem_elements": num_chem_elements,
        "edge_cutoff": 5.0,
        "num_edge_rbf": 8,
        "num_edge_poly_cutoff": 6,
        "num_vel_rbf": 8,
        "vel_max": 0.2,
        "max_rotation_order": max_rotation_order,
        "num_hidden_channels": num_hidden_channels,
        "num_mp_layers": num_mp_layers,
        "avg_num_neighbors": 10.0,
        "edge_mlp_kwargs": {"n_neurons": [8], "activation": "silu"},
        "vel_mlp_kwargs": {"n_neurons": [8], "activation": "silu"},
        "nl_gate_kwargs": {
            "irreps_gates": f"{2 * max_rotation_order * num_hidden_channels}x0e",
            "activation_scalars": {"o": "tanh", "e": "silu"},
            "activation_gates": {"e": "silu"},
        },
        "conserve_ang_mom": False,
        "store_edge_messages": store_edge_messages,
    }


def make_test_graph(num_nodes=4):
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.2],
            [1.1, 1.2, 0.5],
        ],
        dtype=torch.get_default_dtype(),
    )[:num_nodes]
    velocities = torch.tensor(
        [
            [0.1, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, -0.1],
            [0.05, 0.05, 0.0],
            [-0.05, 0.0, 0.1],
        ],
        dtype=torch.get_default_dtype(),
    )[:num_nodes]
    edge_index = torch.tensor(
        [[0, 0, 0, 1, 1, 2], [1, 2, 3, 0, 2, 3]], dtype=torch.long
    )
    valid_mask = (edge_index[0] < num_nodes) & (edge_index[1] < num_nodes)
    edge_index = edge_index[:, valid_mask]
    shifts = torch.zeros(edge_index.shape[1], 3, dtype=torch.get_default_dtype())
    atom_types = torch.tensor([[0], [1], [0], [1], [0]], dtype=torch.long)[
        :num_nodes
    ]
    masses = torch.ones(num_nodes, 1, dtype=torch.get_default_dtype())
    return AtomicGraph(
        pos=positions,
        velocities=velocities,
        atom_types=atom_types,
        edge_index=edge_index,
        shifts=shifts,
        atomic_masses=masses,
        total_mass=masses.sum(),
    )


class TestBackboneExtraction(unittest.TestCase):
    def test_forward_backbone_skips_readout_and_keeps_node_features(self):
        config = make_backbone_config()
        model = EfficientTrajCastModel(config=config)

        graph = make_test_graph()
        full_graph = model(graph.clone())
        backbone_graph = model.forward_backbone(graph.clone())

        self.assertIn("target", full_graph.to_dict())
        self.assertNotIn("target", backbone_graph.to_dict())
        torch.testing.assert_close(
            backbone_graph[NODE_FEATURES_KEY], full_graph[NODE_FEATURES_KEY]
        )

    def test_store_edge_messages_is_disabled_by_default(self):
        model = EfficientTrajCastModel(config=make_backbone_config())
        graph = model(make_test_graph())
        self.assertNotIn(EDGE_MESSAGES_KEY, graph.to_dict())

    def test_store_edge_messages_matches_final_dtp_edge_output(self):
        config = make_backbone_config(num_mp_layers=2, store_edge_messages=True)
        model = EfficientTrajCastModel(config=config)
        last_layer = model._int_out.mp_layer_1
        captured = {}

        def capture_messages(module, inputs, output):
            captured["messages"] = output.detach().clone()

        last_layer.dtp_edge.register_forward_hook(capture_messages)

        graph = model(make_test_graph())

        self.assertIn(EDGE_MESSAGES_KEY, graph.to_dict())
        messages = graph[EDGE_MESSAGES_KEY]
        self.assertEqual(messages.shape[0], graph.edge_index.shape[1])
        self.assertEqual(
            messages.shape[1], model.final_edge_message_irreps.dim
        )
        torch.testing.assert_close(messages, captured["messages"])

    def test_store_edge_messages_does_not_change_default_forward(self):
        config = make_backbone_config()
        torch.manual_seed(0)
        model = EfficientTrajCastModel(config=config)

        store_config = make_backbone_config(store_edge_messages=True)
        model_store = EfficientTrajCastModel(config=store_config)
        model_store.load_state_dict(model.state_dict())

        graph = make_test_graph()
        out_default = model(graph.clone())
        out_store = model_store(graph.clone())

        torch.testing.assert_close(out_store.target, out_default.target)
        self.assertNotIn(EDGE_MESSAGES_KEY, out_default.to_dict())
        self.assertIn(EDGE_MESSAGES_KEY, out_store.to_dict())

    def test_exposes_final_node_and_edge_message_irreps(self):
        config = make_backbone_config(
            num_hidden_channels=8,
            num_mp_layers=2,
            max_rotation_order=2,
        )
        model = EfficientTrajCastModel(config=config)

        expected_node_irreps = Irreps(
            "8x0o+8x0e+8x1o+8x1e+8x2o+8x2e"
        ).sort().irreps.simplify()
        self.assertEqual(
            model.final_node_features_irreps.sort().irreps.simplify(),
            expected_node_irreps,
        )
        self.assertGreater(model.final_edge_message_irreps.dim, 0)
        self.assertTrue(
            any(
                ir.l == 0 and ir.p == 1
                for _, ir in model.final_edge_message_irreps
            )
        )


class TestGatedScalarMLP(unittest.TestCase):
    def test_has_two_linear_layers_and_gated_nonlinearity(self):
        mlp = GatedScalarMLP(
            in_features=5,
            out_features=3,
            hidden_features=7,
            activation="silu",
        )
        linear_layers = [
            module
            for module in mlp.modules()
            if isinstance(module, torch.nn.Linear)
        ]
        self.assertEqual(len(linear_layers), 2)
        self.assertEqual(mlp.linear_in.out_features, 14)
        self.assertEqual(mlp.linear_out.in_features, 7)

        x = torch.randn(4, 5, requires_grad=True)
        y = mlp(x)
        self.assertEqual(y.shape, (4, 3))
        y.sum().backward()
        self.assertIsNotNone(x.grad)

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(KeyError):
            GatedScalarMLP(4, 3, activation="not-an-activation")
        with self.assertRaises(ValueError):
            GatedScalarMLP(0, 3)


def make_pretraining_model(
    signals=None,
    max_pseudo_timestep=2,
    v_scale=0.1,
    head_channels=8,
    head_hidden_channels=8,
    num_hidden_channels=8,
    num_mp_layers=2,
    activation="silu",
    extra_pretraining_config=None,
):
    config = make_backbone_config(
        num_hidden_channels=num_hidden_channels,
        num_mp_layers=num_mp_layers,
    )
    pretraining_config = {
        "max_pseudo_timestep": max_pseudo_timestep,
        "v_scale": v_scale,
        "pseudo_timestep": 1.0,
        "head_channels": head_channels,
        "head_hidden_channels": head_hidden_channels,
        "activation": activation,
    }
    if signals is not None:
        pretraining_config["signals"] = signals
    if extra_pretraining_config:
        pretraining_config.update(extra_pretraining_config)
    config["pretraining"] = pretraining_config
    return GeometryPretrainingModel(config=config)


class TestGeometryPretrainingModel(unittest.TestCase):
    def test_forward_shapes_and_derived_length(self):
        torch.manual_seed(0)
        model = make_pretraining_model(max_pseudo_timestep=2, head_channels=8)
        graph = make_test_graph()
        original_velocities = graph[VELOCITIES_KEY].clone()
        tau_plus_one = 3
        num_edges = graph.edge_index.shape[1]
        expected_triples = build_three_body_triples(
            graph.edge_index, graph.num_nodes
        ).shape[1]

        out = model(graph)

        self.assertNotIn("target", out.to_dict())
        self.assertTrue(
            torch.allclose(out[VELOCITIES_KEY], original_velocities)
        )
        self.assertEqual(out[PSEUDO_VELOCITIES_KEY].shape, (4, 3))
        self.assertEqual(
            out[PSEUDO_EDGE_VECTORS_KEY].shape,
            (num_edges, 3, tau_plus_one),
        )
        self.assertEqual(
            out[PSEUDO_EDGE_LENGTHS_KEY].shape,
            (num_edges, tau_plus_one),
        )
        self.assertEqual(
            out[PRED_PSEUDO_EDGE_VECTORS_KEY].shape,
            (num_edges, 3, tau_plus_one),
        )
        self.assertEqual(
            out[PRED_PSEUDO_EDGE_LENGTHS_KEY].shape,
            (num_edges, tau_plus_one),
        )
        self.assertEqual(
            out[THREE_BODY_EDGE_INDEX_KEY].shape, (2, expected_triples)
        )
        self.assertEqual(
            out[PSEUDO_THREE_BODY_ANGLES_KEY].shape,
            (expected_triples, tau_plus_one),
        )
        self.assertEqual(
            out[PRED_PSEUDO_THREE_BODY_ANGLES_KEY].shape,
            (expected_triples, tau_plus_one),
        )
        self.assertEqual(
            out[EDGE_MESSAGES_KEY].shape,
            (num_edges, model.backbone.final_edge_message_irreps.dim),
        )
        predicted_lengths = torch.linalg.norm(
            out[PRED_PSEUDO_EDGE_VECTORS_KEY], dim=1
        )
        torch.testing.assert_close(
            out[PRED_PSEUDO_EDGE_LENGTHS_KEY], predicted_lengths
        )
        for key in (
            PRED_PSEUDO_EDGE_VECTORS_KEY,
            PRED_PSEUDO_EDGE_LENGTHS_KEY,
            PRED_PSEUDO_THREE_BODY_ANGLES_KEY,
        ):
            self.assertTrue(torch.isfinite(out[key]).all())

    def test_backbone_receives_sampled_pseudo_velocity(self):
        torch.manual_seed(1)
        model = make_pretraining_model(max_pseudo_timestep=1)
        out = model(make_test_graph())

        sampled = out[PSEUDO_VELOCITIES_KEY].detach().clone()
        self.assertFalse(
            torch.allclose(sampled, make_test_graph()[VELOCITIES_KEY])
        )

        reference_backbone = EfficientTrajCastModel(
            config=model.backbone.config
        )
        reference_backbone.load_state_dict(model.backbone_state_dict())
        reference_graph = make_test_graph()
        reference_graph[VELOCITIES_KEY] = sampled
        reference_graph = reference_backbone.forward_backbone(reference_graph)

        torch.testing.assert_close(
            out[NODE_FEATURES_KEY], reference_graph[NODE_FEATURES_KEY]
        )
        torch.testing.assert_close(
            out[EDGE_MESSAGES_KEY], reference_graph[EDGE_MESSAGES_KEY]
        )

        original_graph = make_test_graph()
        original_graph = reference_backbone.forward_backbone(original_graph)
        self.assertFalse(
            torch.allclose(
                out[NODE_FEATURES_KEY], original_graph[NODE_FEATURES_KEY]
            )
        )

    def test_scalar_inputs_select_all_l0_components(self):
        num_channels = 8
        model = make_pretraining_model(
            num_hidden_channels=num_channels, max_pseudo_timestep=1
        )
        self.assertEqual(
            model.node_scalar_indices.numel(), 2 * num_channels
        )
        self.assertEqual(
            model.edge_scalar_indices.numel(), 6 * num_channels
        )

        captured = {}

        def capture_node_scalars(module, inputs, output):
            captured["node_scalars"] = inputs[0].detach().clone()

        def capture_edge_scalars(module, inputs, output):
            captured["edge_scalars"] = inputs[0].detach().clone()

        model.node_mlp.register_forward_hook(capture_node_scalars)
        model.edge_mlp.register_forward_hook(capture_edge_scalars)
        out = model(make_test_graph())
        torch.testing.assert_close(
            captured["node_scalars"],
            out[NODE_FEATURES_KEY][:, model.node_scalar_indices],
        )
        torch.testing.assert_close(
            captured["edge_scalars"],
            out[EDGE_MESSAGES_KEY][:, model.edge_scalar_indices],
        )
        scalar_indices = scalar_component_indices(
            Irreps("8x0o+8x0e+8x1o+8x1e+8x2o+8x2e")
        )
        self.assertEqual(scalar_indices.numel(), 16)
        self.assertEqual(
            scalar_indices.tolist(), list(range(16))
        )

    def test_edge_embedding_and_angle_head_use_task_formulas(self):
        model = make_pretraining_model(
            max_pseudo_timestep=2, head_channels=8
        )
        captured = {}

        def capture_h_prime(module, inputs, output):
            captured["h_prime"] = output.detach().clone()

        def capture_m_prime(module, inputs, output):
            captured["m_prime"] = output.detach().clone()

        def capture_edge_head_input(module, inputs):
            captured["edge_head_input"] = inputs[0].detach().clone()

        def capture_angle_head_input(module, inputs):
            captured["angle_head_input"] = inputs[0].detach().clone()

        model.node_mlp.register_forward_hook(capture_h_prime)
        model.edge_mlp.register_forward_hook(capture_m_prime)
        model.edge_vector_head.register_forward_pre_hook(
            capture_edge_head_input
        )
        model.three_body_angle_head.register_forward_pre_hook(
            capture_angle_head_input
        )

        out = model(make_test_graph())
        receiver = out.edge_index[0]
        sender = out.edge_index[1]
        expected_h_ij = (
            captured["m_prime"]
            + captured["h_prime"][receiver]
            + captured["h_prime"][sender]
        )
        torch.testing.assert_close(
            captured["edge_head_input"], expected_h_ij
        )
        self.assertEqual(
            model.three_body_angle_head.in_features, model.head_channels
        )

        triple_edge_index = out[THREE_BODY_EDGE_INDEX_KEY]
        expected_angle_input = (
            expected_h_ij[triple_edge_index[0]]
            + expected_h_ij[triple_edge_index[1]]
        )
        torch.testing.assert_close(
            captured["angle_head_input"], expected_angle_input
        )

    def test_signal_subsets_construct_only_required_heads(self):
        vector_model = make_pretraining_model(signals=["edge_vector"])
        self.assertIsNotNone(vector_model.edge_vector_head)
        self.assertIsNone(vector_model.three_body_angle_head)
        vector_out = vector_model(make_test_graph())
        self.assertIn(PRED_PSEUDO_EDGE_VECTORS_KEY, vector_out.to_dict())
        self.assertNotIn(
            PRED_PSEUDO_THREE_BODY_ANGLES_KEY, vector_out.to_dict()
        )
        self.assertNotIn(THREE_BODY_EDGE_INDEX_KEY, vector_out.to_dict())

        length_model = make_pretraining_model(signals=["edge_length"])
        self.assertIsNotNone(length_model.edge_vector_head)
        self.assertIsNone(length_model.three_body_angle_head)
        length_out = length_model(make_test_graph())
        self.assertIn(PRED_PSEUDO_EDGE_LENGTHS_KEY, length_out.to_dict())

        angle_model = make_pretraining_model(signals=["three_body_angle"])
        self.assertIsNone(angle_model.edge_vector_head)
        self.assertIsNotNone(angle_model.three_body_angle_head)
        angle_out = angle_model(make_test_graph())
        self.assertIn(
            PRED_PSEUDO_THREE_BODY_ANGLES_KEY, angle_out.to_dict()
        )
        self.assertNotIn(
            PRED_PSEUDO_EDGE_VECTORS_KEY, angle_out.to_dict()
        )

    def test_batched_graph_forward(self):
        model = make_pretraining_model(max_pseudo_timestep=1)
        graph_1 = make_test_graph(num_nodes=4)
        graph_2 = make_test_graph(num_nodes=3)
        graph_2.pos = graph_2.pos + torch.tensor([5.0, 0.0, 0.0])
        batch = Batch.from_data_list([graph_1, graph_2])

        out = model(batch)
        self.assertEqual(out[PSEUDO_VELOCITIES_KEY].shape[0], 7)
        self.assertEqual(
            out[PSEUDO_EDGE_VECTORS_KEY].shape[0],
            graph_1.edge_index.shape[1] + graph_2.edge_index.shape[1],
        )
        self.assertEqual(
            out[PRED_PSEUDO_THREE_BODY_ANGLES_KEY].shape[1], 2
        )

    def test_backbone_state_dict_can_initialize_backbone(self):
        model = make_pretraining_model()
        backbone = EfficientTrajCastModel(config=make_backbone_config())
        state = model.backbone_state_dict()
        self.assertTrue(all(not key.startswith("backbone.") for key in state))
        backbone.load_state_dict(state, strict=True)

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            make_pretraining_model(signals=["unknown_signal"])
        with self.assertRaises(ValueError):
            make_pretraining_model(signals=[])
        with self.assertRaises(ValueError):
            make_pretraining_model(max_pseudo_timestep=-1)
        with self.assertRaises(ValueError):
            make_pretraining_model(v_scale=-0.1)
        with self.assertRaises(ValueError):
            make_pretraining_model(
                extra_pretraining_config={"pseudo_timestep": 0.0}
            )
        with self.assertRaises(KeyError):
            make_pretraining_model(activation="not-an-activation")


def make_loss_data(
    edge_vectors=None,
    pred_edge_vectors=None,
    edge_lengths=None,
    pred_edge_lengths=None,
    angles=None,
    pred_angles=None,
):
    data = {}
    if edge_vectors is not None:
        data[PSEUDO_EDGE_VECTORS_KEY] = edge_vectors
    if pred_edge_vectors is not None:
        data[PRED_PSEUDO_EDGE_VECTORS_KEY] = pred_edge_vectors
    if edge_lengths is not None:
        data[PSEUDO_EDGE_LENGTHS_KEY] = edge_lengths
    if pred_edge_lengths is not None:
        data[PRED_PSEUDO_EDGE_LENGTHS_KEY] = pred_edge_lengths
    if angles is not None:
        data[PSEUDO_THREE_BODY_ANGLES_KEY] = angles
    if pred_angles is not None:
        data[PRED_PSEUDO_THREE_BODY_ANGLES_KEY] = pred_angles
    return data


class TestGeometryPretrainingLoss(unittest.TestCase):
    def test_default_combines_all_signal_losses_equally(self):
        data = make_loss_data(
            edge_vectors=torch.zeros(2, 3, 2),
            pred_edge_vectors=torch.ones(2, 3, 2),
            edge_lengths=torch.full((2, 2), 2.0),
            pred_edge_lengths=torch.full((2, 2), 1.0),
            angles=torch.zeros(3, 2),
            pred_angles=torch.full((3, 2), 0.5),
        )
        loss = GeometryPretrainingLoss()(data)
        expected = 1.0 + 9.0 + 0.25
        torch.testing.assert_close(loss, torch.tensor(expected))

    def test_edge_length_loss_uses_squared_lengths(self):
        data = make_loss_data(
            edge_lengths=torch.full((2, 2), 2.0),
            pred_edge_lengths=torch.full((2, 2), 1.0),
        )
        loss = GeometryPretrainingLoss(signals=["edge_length"])(data)
        torch.testing.assert_close(loss, torch.tensor(9.0))
        self.assertNotAlmostEqual(loss.item(), 1.0, places=5)

    def test_signal_subset_weights_and_individual_losses(self):
        data = make_loss_data(
            edge_vectors=torch.zeros(2, 3, 2),
            pred_edge_vectors=torch.ones(2, 3, 2),
            edge_lengths=torch.full((2, 2), 2.0),
            pred_edge_lengths=torch.full((2, 2), 1.0),
            angles=torch.zeros(3, 2),
            pred_angles=torch.full((3, 2), 0.5),
        )
        loss_fn = GeometryPretrainingLoss(
            signals=["edge_vector", "three_body_angle"],
            weights={"edge_vector": 2.0, "three_body_angle": 0.5},
        )
        torch.testing.assert_close(
            loss_fn(data), torch.tensor(2.0 * 1.0 + 0.5 * 0.25)
        )

        individual = GeometryPretrainingLoss(
            signals=["edge_vector", "three_body_angle"],
            return_individual_losses=True,
        )(data)
        self.assertEqual(set(individual), {"edge_vector", "three_body_angle"})
        torch.testing.assert_close(
            individual["edge_vector"], torch.tensor(1.0)
        )
        torch.testing.assert_close(
            individual["three_body_angle"], torch.tensor(0.25)
        )

    def test_empty_tensors_give_zero_loss(self):
        data = make_loss_data(
            edge_vectors=torch.empty(0, 3, 2),
            pred_edge_vectors=torch.empty(0, 3, 2),
            edge_lengths=torch.empty(0, 2),
            pred_edge_lengths=torch.empty(0, 2),
            angles=torch.empty(0, 2),
            pred_angles=torch.empty(0, 2),
        )
        loss_fn = GeometryPretrainingLoss()
        loss = loss_fn(data)
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(loss, torch.tensor(0.0))
        individual = GeometryPretrainingLoss(
            return_individual_losses=True
        )(data)
        for value in individual.values():
            torch.testing.assert_close(value, torch.tensor(0.0))

    def test_zero_loss_when_predictions_match_targets(self):
        torch.manual_seed(3)
        model = make_pretraining_model(max_pseudo_timestep=1)
        out = model(make_test_graph())
        out[PRED_PSEUDO_EDGE_VECTORS_KEY] = out[PSEUDO_EDGE_VECTORS_KEY]
        out[PRED_PSEUDO_EDGE_LENGTHS_KEY] = out[PSEUDO_EDGE_LENGTHS_KEY]
        out[PRED_PSEUDO_THREE_BODY_ANGLES_KEY] = out[
            PSEUDO_THREE_BODY_ANGLES_KEY
        ]
        loss = GeometryPretrainingLoss()(out)
        torch.testing.assert_close(loss, torch.tensor(0.0))

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            GeometryPretrainingLoss(weights={"unknown": 1.0})
        with self.assertRaises(ValueError):
            GeometryPretrainingLoss(weights={"edge_vector": -1.0})
        with self.assertRaises(ValueError):
            GeometryPretrainingLoss(signals=[])


def make_aspirin_graphs(num_frames=2):
    frames = ase.io.read(
        "tests/unit/data/data/aspirin_energy.extxyz",
        index=f":{num_frames}",
        format="extxyz",
    )
    if not isinstance(frames, list):
        frames = [frames]
    atom_type_mapper = {1: 0, 6: 1, 8: 2}
    graphs = []
    for frame in frames:
        atoms_dict = format_values_in_dictionary(
            convert_ase_atoms_to_dictionary(frame)
        )
        graphs.append(
            AtomicGraph.from_atoms_dict(
                atoms_dict=atoms_dict,
                r_cut=5.0,
                atom_type_mapper=atom_type_mapper,
            )
        )
    return graphs


def make_trainer_config(
    num_epochs=1,
    batch_size=2,
    model_save_path=None,
    log_dir=None,
    extra_training=None,
):
    config = {
        "model": make_backbone_config(
            num_hidden_channels=8,
            num_mp_layers=1,
            num_chem_elements=3,
        ),
        "data": {},
        "training": {
            "seed": 42,
            "device": "cpu",
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "optimizer": "adam",
            "optimizer_settings": {"lr": 0.01},
            "max_grad_norm": 1.0,
        },
    }
    config["model"]["pretraining"] = {
        "max_pseudo_timestep": 1,
        "v_scale": 0.1,
        "pseudo_timestep": 1.0,
        "signals": ["edge_vector", "edge_length", "three_body_angle"],
        "head_channels": 8,
        "head_hidden_channels": 8,
        "activation": "silu",
    }
    if model_save_path is not None:
        config["training"]["model_save_path"] = model_save_path
    if log_dir is not None:
        config["training"]["log_dir"] = log_dir
    if extra_training:
        config["training"].update(extra_training)
    return config


class TestGeometryPretrainingTrainer(unittest.TestCase):
    def test_one_epoch_training_smoke_on_aspirin_data(self):
        graphs = make_aspirin_graphs(num_frames=2)
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_dir = os.path.join(tmp_dir, "logs")
            trainer = GeometryPretrainingTrainer(
                make_trainer_config(
                    num_epochs=1, batch_size=2, log_dir=log_dir
                ),
                dataset=graphs,
            )
            initial_weights = {
                name: parameter.detach().clone()
                for name, parameter in trainer.model.named_parameters()
            }

            history = trainer.train()

            self.assertEqual(len(history), 1)
            self.assertTrue(math.isfinite(history[0]))
            self.assertGreaterEqual(history[0], 0.0)
            self.assertTrue(
                any(
                    not torch.equal(initial_weights[name], parameter)
                    for name, parameter in trainer.model.named_parameters()
                )
            )
            log_files = os.listdir(log_dir)
            self.assertEqual(len(log_files), 1)
            with open(
                os.path.join(log_dir, log_files[0]), "r"
            ) as log_file:
                log_text = log_file.read()
            self.assertIn("Epoch 0: train_loss=", log_text)

    def test_model_save_path_writes_state_dict(self):
        graphs = make_aspirin_graphs(num_frames=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path = os.path.join(tmp_dir, "nested", "model.pt")
            trainer = GeometryPretrainingTrainer(
                make_trainer_config(
                    num_epochs=1,
                    batch_size=1,
                    model_save_path=save_path,
                    log_dir=os.path.join(tmp_dir, "logs"),
                ),
                dataset=graphs,
            )
            trainer.train()
            self.assertTrue(os.path.exists(save_path))
            loaded_model = GeometryPretrainingModel(
                config=trainer.config["model"]
            )
            loaded_model.load_state_dict(
                torch.load(save_path, map_location="cpu")
            )

    def test_build_from_yaml(self):
        graphs = make_aspirin_graphs(num_frames=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            yaml_path = os.path.join(tmp_dir, "config.yaml")
            config = make_trainer_config(
                log_dir=os.path.join(tmp_dir, "logs")
            )
            with open(yaml_path, "w") as file:
                yaml.safe_dump(config, file)
            trainer = GeometryPretrainingTrainer.build_from_yaml(
                yaml_path, dataset=graphs
            )
            self.assertEqual(len(trainer.train()), 1)

        with self.assertRaises(FileNotFoundError):
            GeometryPretrainingTrainer.build_from_yaml(
                "does_not_exist.yaml", dataset=graphs
            )

    def test_avg_num_neighbors_is_computed_from_dataset(self):
        graphs = make_aspirin_graphs(num_frames=2)
        config = make_trainer_config(log_dir=None)
        config["model"].pop("avg_num_neighbors", None)
        trainer = GeometryPretrainingTrainer(config, dataset=graphs)

        expected = (
            torch.tensor(
                [graph.num_edges / graph.num_nodes for graph in graphs],
                dtype=torch.float32,
            )
            .mean()
            .item()
        )
        self.assertAlmostEqual(
            trainer.config["model"]["avg_num_neighbors"], expected, places=5
        )
        self.assertAlmostEqual(
            float(trainer.model.backbone.avg_num_neighbors),
            expected,
            places=5,
        )

    def test_seed_default_and_reproducibility(self):
        graphs = make_aspirin_graphs(num_frames=2)

        def run_once(log_dir):
            config = make_trainer_config(log_dir=log_dir)
            config["training"].pop("seed")
            trainer = GeometryPretrainingTrainer(
                config, dataset=[graph.clone() for graph in graphs]
            )
            history = trainer.train()
            parameter = next(iter(trainer.model.parameters())).detach().clone()
            return trainer.seed, history, parameter

        with tempfile.TemporaryDirectory() as tmp_dir:
            seed_1, history_1, parameter_1 = run_once(
                os.path.join(tmp_dir, "run1")
            )
            seed_2, history_2, parameter_2 = run_once(
                os.path.join(tmp_dir, "run2")
            )

        self.assertEqual(seed_1, 42)
        self.assertEqual(seed_2, 42)
        self.assertAlmostEqual(history_1[0], history_2[0], places=6)
        torch.testing.assert_close(parameter_1, parameter_2)

    def test_amsgrad_and_lr_scheduler(self):
        graphs = make_aspirin_graphs(num_frames=2)
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_dir = os.path.join(tmp_dir, "logs")
            config = make_trainer_config(
                num_epochs=2,
                log_dir=log_dir,
                extra_training={
                    "optimizer_settings": {"lr": 0.01, "amsgrad": True},
                    "scheduler": ["LinearLR"],
                    "scheduler_settings": {
                        "LinearLR": {
                            "start_factor": 1.0,
                            "end_factor": 0.5,
                            "total_iters": 2,
                        }
                    },
                    "chained_scheduler_hp": {
                        "milestones": [100],
                        "per_epoch": True,
                        "monitor_lr_scheduler": False,
                    },
                },
            )
            trainer = GeometryPretrainingTrainer(config, dataset=graphs)
            self.assertTrue(trainer.optimizer.param_groups[0]["amsgrad"])
            initial_lr = trainer.optimizer.param_groups[0]["lr"]
            history = trainer.train()
            self.assertEqual(len(history), 2)
            self.assertLess(
                trainer.optimizer.param_groups[0]["lr"], initial_lr
            )

    def test_wandb_logging_when_configured(self):
        graphs = make_aspirin_graphs(num_frames=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_dir = os.path.join(tmp_dir, "logs")
            trainer = GeometryPretrainingTrainer(
                make_trainer_config(
                    log_dir=log_dir,
                    extra_training={
                        "wandb_settings": {
                            "project": "trajcast_test",
                            "name": "unit_test",
                            "mode": "disabled",
                            "dir": os.path.join(tmp_dir, "wandb"),
                        }
                    },
                ),
                dataset=graphs,
            )
            with mock.patch("wandb.init") as mock_init, mock.patch(
                "wandb.log"
            ) as mock_log, mock.patch("wandb.finish") as mock_finish, mock.patch(
                "wandb.summary", {}
            ):
                mock_init.return_value = mock.MagicMock()
                trainer.train()
            mock_init.assert_called_once()
            mock_log.assert_called_once()
            mock_finish.assert_called_once()
            self.assertEqual(len(os.listdir(log_dir)), 1)

    def test_requires_velocities_and_valid_training_config(self):
        graph_without_velocities = AtomicGraph(
            pos=torch.zeros(2, 3),
            edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            shifts=torch.zeros(1, 3),
            atom_types=torch.tensor([[0], [1]], dtype=torch.long),
        )
        with self.assertRaises(KeyError):
            GeometryPretrainingTrainer(
                make_trainer_config(), dataset=[graph_without_velocities]
            )

        graphs = make_aspirin_graphs(num_frames=1)
        with self.assertRaises(ValueError):
            GeometryPretrainingTrainer(
                make_trainer_config(extra_training={"unknown": 1}),
                dataset=graphs,
            )
        with self.assertRaises(ValueError):
            GeometryPretrainingTrainer(
                make_trainer_config(), dataset=[]
            )
        with self.assertRaises(KeyError):
            GeometryPretrainingTrainer(
                make_trainer_config(extra_training={"optimizer": "rmsprop"}),
                dataset=graphs,
            )
        invalid_scheduler_trainer = GeometryPretrainingTrainer(
            make_trainer_config(
                extra_training={"scheduler": ["LinearLR"]}
            ),
            dataset=graphs,
        )
        with self.assertRaises(TypeError):
            invalid_scheduler_trainer.train()
        with self.assertRaises(ValueError):
            GeometryPretrainingTrainer(
                make_trainer_config(extra_training={"max_steps": 0}),
                dataset=graphs,
            )
        with self.assertRaises(ValueError):
            GeometryPretrainingTrainer(
                make_trainer_config(extra_training={"val_batch_size": 0}),
                dataset=graphs,
            )
        with self.assertRaises(ValueError):
            GeometryPretrainingTrainer(
                make_trainer_config(extra_training={"num_workers": -1}),
                dataset=graphs,
            )
        loader_trainer = GeometryPretrainingTrainer(
            make_trainer_config(
                extra_training={"num_workers": 2, "pin_memory": True}
            ),
            dataset=graphs,
        )
        self.assertEqual(loader_trainer.num_workers, 2)
        self.assertTrue(loader_trainer.pin_memory)

    def test_max_steps_validation_best_backbone_and_metrics(self):
        graphs = make_aspirin_graphs(num_frames=2)
        with tempfile.TemporaryDirectory() as tmp_dir:
            best_path = os.path.join(tmp_dir, "ckpt", "best_backbone.pt")
            metrics_path = os.path.join(tmp_dir, "metrics.json")
            log_dir = os.path.join(tmp_dir, "logs")
            config = make_trainer_config(
                num_epochs=1,
                batch_size=1,
                log_dir=log_dir,
                extra_training={
                    "max_steps": 4,
                    "eval_every_steps": 2,
                    "log_every_steps": 1,
                    "val_batch_size": 1,
                    "best_backbone_save_path": best_path,
                    "metrics_save_path": metrics_path,
                },
            )
            trainer = GeometryPretrainingTrainer(
                config, dataset=graphs, val_dataset=graphs
            )
            history = trainer.train()

            self.assertEqual(len(trainer.eval_history), 2)
            self.assertEqual(len(history), 2)
            self.assertTrue(all(math.isfinite(loss) for loss in history))
            self.assertTrue(trainer.model.training)
            self.assertTrue(os.path.exists(best_path))
            with open(metrics_path, "r") as metrics_file:
                metrics = json.load(metrics_file)
            self.assertEqual(len(metrics["eval_history"]), 2)
            self.assertEqual(
                [record["step"] for record in metrics["eval_history"]],
                [2, 4],
            )
            for record in metrics["eval_history"]:
                self.assertTrue(math.isfinite(record["val_loss"]))
                for signal in (
                    "edge_vector",
                    "edge_length",
                    "three_body_angle",
                ):
                    self.assertIn(f"train_{signal}", record)
                    self.assertIn(f"val_{signal}", record)
                    self.assertTrue(
                        math.isfinite(record[f"val_{signal}"])
                    )

            backbone = EfficientTrajCastModel(
                config=dict(trainer.config["model"])
            )
            backbone.load_state_dict(
                torch.load(best_path, map_location="cpu"), strict=True
            )
            log_files = os.listdir(log_dir)
            self.assertEqual(len(log_files), 1)
            with open(os.path.join(log_dir, log_files[0]), "r") as log_file:
                log_text = log_file.read()
            self.assertIn("Step 2: train_loss=", log_text)
            self.assertIn("Step 4: train_loss=", log_text)
            self.assertIn("val_loss=", log_text)
            self.assertIn("val_edge_vector=", log_text)

    def test_cosine_scheduler_steps_per_optimizer_step(self):
        graphs = make_aspirin_graphs(num_frames=2)
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = make_trainer_config(
                num_epochs=1,
                batch_size=1,
                log_dir=os.path.join(tmp_dir, "logs"),
                extra_training={
                    "max_steps": 2,
                    "eval_every_steps": 2,
                    "log_every_steps": 0,
                    "scheduler": ["CosineAnnealingLR"],
                    "scheduler_settings": {
                        "CosineAnnealingLR": {
                            "T_max": 4,
                            "eta_min": 1e-4,
                        }
                    },
                    "chained_scheduler_hp": {
                        "milestones": [10**9],
                        "per_epoch": False,
                        "monitor_lr_scheduler": False,
                    },
                },
            )
            trainer = GeometryPretrainingTrainer(config, dataset=graphs)
            base_lr = trainer.optimizer.param_groups[0]["lr"]
            trainer.train()
            expected_lr = 1e-4 + (base_lr - 1e-4) * (
                1.0 + math.cos(math.pi * 2 / 4)
            ) / 2
            self.assertAlmostEqual(
                trainer.optimizer.param_groups[0]["lr"],
                expected_lr,
                places=5,
            )
            self.assertAlmostEqual(
                trainer.eval_history[-1]["lr"], expected_lr, places=5
            )
            self.assertLess(
                trainer.optimizer.param_groups[0]["lr"], base_lr
            )

    def test_val_data_config_builds_validation_dataset(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            shutil.copy(
                "tests/unit/data/data/aspirin_energy.extxyz",
                os.path.join(tmp_dir, "aspirin_energy.extxyz"),
            )
            log_dir = os.path.join(tmp_dir, "logs")
            config = make_trainer_config(
                num_epochs=1, batch_size=2, log_dir=log_dir
            )
            data_config = {
                "root": tmp_dir,
                "name": "aspirin_train_subset",
                "cutoff_radius": 5.0,
                "files": ["aspirin_energy.extxyz"],
                "atom_type_mapper": {1: 0, 6: 1, 8: 2},
                "rename": True,
                "subset_size": 2,
            }
            config["data"] = data_config
            config["val_data"] = {
                **data_config,
                "name": "aspirin_val_subset",
                "subset_size": 1,
            }
            config["training"]["val_batch_size"] = 1
            trainer = GeometryPretrainingTrainer(config)
            self.assertEqual(len(trainer.dataset), 2)
            self.assertEqual(len(trainer.val_dataset), 1)
            self.assertEqual(len(trainer.train()), 1)
            self.assertTrue(
                math.isfinite(trainer.eval_history[0]["val_loss"])
            )


class TestPretrainedBackboneTransfer(unittest.TestCase):
    def _pretraining_model(self, avg_num_neighbors=7.0):
        config = make_backbone_config(
            num_hidden_channels=8,
            num_mp_layers=1,
            num_chem_elements=2,
        )
        config["avg_num_neighbors"] = avg_num_neighbors
        config["pretraining"] = {
            "max_pseudo_timestep": 1,
            "v_scale": 0.1,
        }
        return GeometryPretrainingModel(config=config)

    def _finetuning_model(self, avg_num_neighbors=12.0):
        config = make_backbone_config(
            num_hidden_channels=8,
            num_mp_layers=1,
            num_chem_elements=2,
        )
        config["avg_num_neighbors"] = avg_num_neighbors
        return EfficientTrajCastModel(
            config=config,
            rms_targets=[0.5, 0.01],
            mean_targets=[0.1, 0.2],
        )

    def test_loads_stripped_backbone_and_skips_recomputed_buffers(self):
        pretraining = self._pretraining_model()
        finetuning = self._finetuning_model()
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "backbone.pt")
            torch.save(pretraining.backbone_state_dict(), path)
            summary = load_pretrained_backbone(finetuning, path)
        self.assertGreater(summary["loaded"], 0)
        self.assertEqual(summary["skipped"], 8)
        torch.testing.assert_close(
            finetuning.rms_targets, torch.tensor([0.5, 0.01])
        )
        torch.testing.assert_close(
            finetuning.mean_targets, torch.tensor([0.1, 0.2])
        )
        self.assertAlmostEqual(float(finetuning.avg_num_neighbors), 12.0)
        self.assertAlmostEqual(
            float(finetuning._int_out.mp_layer_0.avg_num_neighbors), 12.0
        )
        finetuning_params = dict(finetuning.named_parameters())
        for name, parameter in pretraining.backbone.named_parameters():
            torch.testing.assert_close(parameter, finetuning_params[name])

    def test_loads_full_pretraining_state_dict_ignoring_heads(self):
        pretraining = self._pretraining_model()
        finetuning = self._finetuning_model()
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "model.pt")
            torch.save(pretraining.state_dict(), path)
            load_pretrained_backbone(finetuning, path)
        finetuning_params = dict(finetuning.named_parameters())
        for name, parameter in pretraining.backbone.named_parameters():
            torch.testing.assert_close(parameter, finetuning_params[name])

    def test_rejects_missing_file_and_bad_state_dicts(self):
        pretraining = self._pretraining_model()
        finetuning = self._finetuning_model()
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(FileNotFoundError):
                load_pretrained_backbone(
                    finetuning, os.path.join(tmp_dir, "missing.pt")
                )
            state = pretraining.backbone_state_dict()
            unexpected = dict(state)
            unexpected["unexpected.weight"] = torch.zeros(1)
            path = os.path.join(tmp_dir, "unexpected.pt")
            torch.save(unexpected, path)
            with self.assertRaises(ValueError):
                load_pretrained_backbone(finetuning, path)

            missing = dict(state)
            missing.pop("edge_cutoff")
            path = os.path.join(tmp_dir, "missing_key.pt")
            torch.save(missing, path)
            with self.assertRaises(ValueError):
                load_pretrained_backbone(finetuning, path)

    def test_trainer_pretrained_ckpt_initializes_efficient_model(self):
        pretraining = self._pretraining_model()
        with tempfile.TemporaryDirectory() as tmp_dir:
            extxyz_path = os.path.join(tmp_dir, "frames.extxyz")
            atoms_list = []
            for t in range(2):
                atoms = ase.Atoms(
                    numbers=[1, 6],
                    positions=[[0.0, 0.0, 0.0], [1.1 + 0.1 * t, 0.0, 0.0]],
                    pbc=False,
                )
                atoms.arrays[VELOCITIES_KEY] = torch.zeros(2, 3).numpy()
                atoms.arrays[DISPLACEMENTS_KEY] = torch.full(
                    (2, 3), 0.1
                ).numpy()
                atoms.arrays[UPDATE_VELOCITIES_KEY] = torch.full(
                    (2, 3), 0.05
                ).numpy()
                atoms.info["timestep"] = 5.0
                atoms_list.append(atoms)
            ase.io.write(extxyz_path, atoms_list, format="extxyz")

            ckpt_path = os.path.join(tmp_dir, "best_backbone.pt")
            torch.save(pretraining.backbone_state_dict(), ckpt_path)

            model_config = make_backbone_config(
                num_hidden_channels=8,
                num_mp_layers=1,
                num_chem_elements=2,
            )
            model_config.pop("avg_num_neighbors", None)
            model_config["precision"] = 32
            config = {
                "model": model_config,
                "data": {
                    "root": tmp_dir,
                    "name": "pretrained_transfer_test",
                    "cutoff_radius": 4.0,
                    "files": ["frames.extxyz"],
                    "atom_type_mapper": {1: 0, 6: 1},
                    "rename": True,
                },
                "training": {
                    "seed": 7,
                    "device": "cpu",
                    "model_type": "EfficientTrajCastModel",
                    "target_field": "target",
                    "reference_fields": [
                        DISPLACEMENTS_KEY,
                        UPDATE_VELOCITIES_KEY,
                    ],
                    "batch_size": 2,
                    "num_epochs": 1,
                    "max_grad_norm": 0.5,
                    "criterion": {
                        "loss_type": {"main_loss": "mse"},
                        "learnable_weights": False,
                        "weights": [1, 1],
                    },
                    "optimizer": "adam",
                    "optimizer_settings": {"lr": 0.001, "amsgrad": True},
                    "pretrained_ckpt": ckpt_path,
                },
            }
            trainer = Trainer(config)
            # Normalization and neighbour buffers are recomputed, not loaded.
            self.assertAlmostEqual(
                float(trainer.model.rms_targets[0]), 0.1, places=5
            )
            self.assertAlmostEqual(
                float(trainer.model.rms_targets[1]), 0.05, places=5
            )
            self.assertNotAlmostEqual(
                float(trainer.model.avg_num_neighbors), 7.0
            )
            trainer_params = dict(trainer.model.named_parameters())
            for name, parameter in pretraining.backbone.named_parameters():
                torch.testing.assert_close(parameter, trainer_params[name])


if __name__ == "__main__":
    unittest.main()
