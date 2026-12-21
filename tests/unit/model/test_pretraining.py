import unittest

import torch
from e3nn.o3 import Irreps

from trajcast.data._keys import (
    EDGE_MESSAGES_KEY,
    NODE_FEATURES_KEY,
)
from trajcast.data.atomic_graph import AtomicGraph
from trajcast.model.models import EfficientTrajCastModel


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
        last_layer.dtp_edge.register_forward_hook(
            lambda module, inputs, output: captured.setdefault(
                "messages", output.detach().clone()
            )
        )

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


if __name__ == "__main__":
    unittest.main()
