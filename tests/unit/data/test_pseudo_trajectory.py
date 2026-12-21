import math
import unittest

import torch

from trajcast.data._keys import (
    PSEUDO_EDGE_LENGTHS_KEY,
    PSEUDO_EDGE_VECTORS_KEY,
    PSEUDO_THREE_BODY_ANGLES_KEY,
    THREE_BODY_EDGE_INDEX_KEY,
)
from trajcast.data.atomic_graph import AtomicGraph
from trajcast.data.pseudo_trajectory import (
    build_three_body_triples,
    compute_pseudo_geometry_targets,
    compute_pseudo_geometry_targets_from_graph,
    pseudo_trajectory_positions,
    sample_pseudo_velocities,
)


class TestSamplePseudoVelocities(unittest.TestCase):
    def test_uses_per_component_gaussian_with_norm_scaled_sigma(self):
        velocities = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, -2.0, 1.0]], dtype=torch.float64
        )
        v_scale = 0.25

        torch.manual_seed(7)
        pseudo = sample_pseudo_velocities(velocities, v_scale)

        torch.manual_seed(7)
        sigma = torch.linalg.norm(velocities, dim=-1, keepdim=True) * v_scale
        expected = velocities + sigma * torch.randn_like(velocities)

        self.assertEqual(pseudo.shape, velocities.shape)
        torch.testing.assert_close(pseudo, expected)

    def test_zero_velocity_stays_zero(self):
        velocities = torch.zeros(4, 3)
        pseudo = sample_pseudo_velocities(velocities, v_scale=1.0)
        self.assertTrue(torch.equal(pseudo, velocities))
        self.assertTrue(torch.isfinite(pseudo).all())

    def test_generator_reproducibility(self):
        velocities = torch.randn(5, 3)
        gen1 = torch.Generator().manual_seed(11)
        gen2 = torch.Generator().manual_seed(11)
        out1 = sample_pseudo_velocities(velocities, 0.5, generator=gen1)
        out2 = sample_pseudo_velocities(velocities, 0.5, generator=gen2)
        torch.testing.assert_close(out1, out2)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            sample_pseudo_velocities(torch.zeros(3, 2), 0.1)
        with self.assertRaises(ValueError):
            sample_pseudo_velocities(torch.zeros(3, 3), -0.1)


class TestPseudoTrajectoryPositions(unittest.TestCase):
    def test_positions_are_linear_in_pseudo_steps(self):
        positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        velocities = torch.tensor([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]])
        result = pseudo_trajectory_positions(
            positions, velocities, tau=2, time_step=1.0
        )

        expected = torch.stack(
            [positions, positions + velocities, positions + 2.0 * velocities], dim=1
        )
        self.assertEqual(result.shape, (2, 3, 3))
        torch.testing.assert_close(result, expected)

    def test_rejects_invalid_tau_and_shape(self):
        with self.assertRaises(ValueError):
            pseudo_trajectory_positions(
                torch.zeros(2, 3), torch.zeros(2, 3), tau=-1
            )
        with self.assertRaises(ValueError):
            pseudo_trajectory_positions(
                torch.zeros(2, 3), torch.zeros(3, 3), tau=1
            )


class TestBuildThreeBodyTriples(unittest.TestCase):
    def test_returns_unordered_pairs_per_center(self):
        edge_index = torch.tensor(
            [
                [0, 0, 0, 1, 1, 3, 3],
                [1, 2, 3, 0, 2, 1, 2],
            ]
        )
        triples = build_three_body_triples(edge_index, num_nodes=4)

        self.assertEqual(triples.shape, (2, 5))
        self.assertEqual(triples.dtype, torch.long)

        seen = set()
        for e1, e2 in zip(triples[0].tolist(), triples[1].tolist()):
            self.assertNotEqual(e1, e2)
            center = edge_index[0, e1].item()
            self.assertEqual(center, edge_index[0, e2].item())
            pair = frozenset(
                (edge_index[1, e1].item(), edge_index[1, e2].item())
            )
            seen.add((center, pair))

        expected = {
            (0, frozenset((1, 2))),
            (0, frozenset((1, 3))),
            (0, frozenset((2, 3))),
            (1, frozenset((0, 2))),
            (3, frozenset((1, 2))),
        }
        self.assertEqual(seen, expected)

    def test_matches_bruteforce(self):
        edge_list = [
            (0, 1),
            (0, 2),
            (0, 4),
            (1, 2),
            (1, 3),
            (2, 0),
            (2, 3),
            (2, 4),
            (2, 5),
            (4, 5),
            (5, 0),
            (5, 2),
        ]
        edge_index = torch.tensor(edge_list, dtype=torch.long).T
        triples = build_three_body_triples(edge_index, num_nodes=6)

        neighbors = {i: [] for i in range(6)}
        for center, neighbor in edge_list:
            neighbors[center].append(neighbor)

        expected = set()
        for center, nbrs in neighbors.items():
            for a in range(len(nbrs)):
                for b in range(a + 1, len(nbrs)):
                    expected.add((center, frozenset((nbrs[a], nbrs[b]))))

        seen = set()
        for e1, e2 in zip(triples[0].tolist(), triples[1].tolist()):
            center = edge_index[0, e1].item()
            pair = frozenset(
                (edge_index[1, e1].item(), edge_index[1, e2].item())
            )
            seen.add((center, pair))
            self.assertEqual(center, edge_index[0, e2].item())

        self.assertEqual(seen, expected)
        self.assertEqual(triples.shape[1], len(expected))

    def test_empty_and_low_degree_graphs(self):
        empty = build_three_body_triples(torch.empty(2, 0, dtype=torch.long), 3)
        self.assertEqual(empty.shape, (2, 0))

        single_edge = build_three_body_triples(
            torch.tensor([[0], [1]]), num_nodes=2
        )
        self.assertEqual(single_edge.shape, (2, 0))

        two_edges = build_three_body_triples(
            torch.tensor([[0, 0], [1, 2]]), num_nodes=3
        )
        self.assertEqual(two_edges.shape, (2, 1))
        self.assertEqual(
            {two_edges[0, 0].item(), two_edges[1, 0].item()}, {0, 1}
        )

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            build_three_body_triples(torch.zeros(3, 2, dtype=torch.long), 2)
        with self.assertRaises(ValueError):
            build_three_body_triples(torch.empty(2, 0, dtype=torch.long), -1)


class TestPseudoGeometryTargets(unittest.TestCase):
    def setUp(self):
        self.positions = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            dtype=torch.float64,
        )
        self.velocities = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=torch.float64,
        )
        self.edge_index = torch.tensor([[0, 0, 1], [1, 2, 2]])
        self.shifts = torch.tensor(
            [[0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
            dtype=torch.float64,
        )

    def test_edge_vectors_lengths_and_angles_with_shifts(self):
        tau = 2
        targets = compute_pseudo_geometry_targets(
            self.positions,
            self.velocities,
            self.edge_index,
            shifts=self.shifts,
            num_nodes=3,
            tau=tau,
        )

        base = torch.zeros(3, 3, dtype=torch.float64)
        delta_v = torch.zeros(3, 3, dtype=torch.float64)
        for edge in range(3):
            i = self.edge_index[0, edge]
            j = self.edge_index[1, edge]
            base[edge] = self.positions[j] - self.positions[i] + self.shifts[edge]
            delta_v[edge] = self.velocities[j] - self.velocities[i]

        expected_vectors = torch.stack(
            [base + step * delta_v for step in range(tau + 1)], dim=2
        )
        expected_lengths = torch.linalg.norm(expected_vectors, dim=1)

        torch.testing.assert_close(
            targets[PSEUDO_EDGE_VECTORS_KEY], expected_vectors
        )
        torch.testing.assert_close(
            targets[PSEUDO_EDGE_LENGTHS_KEY], expected_lengths
        )

        triples = targets[THREE_BODY_EDGE_INDEX_KEY]
        self.assertEqual(triples.shape, (2, 1))
        self.assertEqual(
            {triples[0, 0].item(), triples[1, 0].item()}, {0, 1}
        )
        angles = targets[PSEUDO_THREE_BODY_ANGLES_KEY]
        self.assertEqual(angles.shape, (1, tau + 1))
        torch.testing.assert_close(
            angles, torch.full_like(angles, math.pi / 2)
        )

    def test_tau_zero_reproduces_initial_geometry(self):
        targets = compute_pseudo_geometry_targets(
            self.positions,
            self.velocities,
            self.edge_index,
            shifts=self.shifts,
            num_nodes=3,
            tau=0,
        )
        self.assertEqual(
            targets[PSEUDO_EDGE_VECTORS_KEY].shape, (3, 3, 1)
        )
        base = torch.stack(
            [
                self.positions[j] - self.positions[i] + self.shifts[e]
                for e, (i, j) in enumerate(self.edge_index.T.tolist())
            ]
        )
        torch.testing.assert_close(
            targets[PSEUDO_EDGE_VECTORS_KEY][:, :, 0], base
        )

    def test_shifts_add_constant_offset_over_pseudo_steps(self):
        with_shift = compute_pseudo_geometry_targets(
            self.positions,
            self.velocities,
            self.edge_index,
            shifts=self.shifts,
            num_nodes=3,
            tau=2,
            include_three_body=False,
        )
        without_shift = compute_pseudo_geometry_targets(
            self.positions,
            self.velocities,
            self.edge_index,
            shifts=None,
            num_nodes=3,
            tau=2,
            include_three_body=False,
        )
        diff = (
            with_shift[PSEUDO_EDGE_VECTORS_KEY]
            - without_shift[PSEUDO_EDGE_VECTORS_KEY]
        )
        torch.testing.assert_close(
            diff, self.shifts[:, :, None].expand_as(diff)
        )
        self.assertNotIn(THREE_BODY_EDGE_INDEX_KEY, with_shift)
        self.assertNotIn(PSEUDO_THREE_BODY_ANGLES_KEY, with_shift)

    def test_collinear_and_zero_length_vectors_are_finite(self):
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        )
        velocities = torch.zeros(4, 3)
        edge_index = torch.tensor([[0, 0, 0], [1, 2, 3]])
        targets = compute_pseudo_geometry_targets(
            positions, velocities, edge_index, num_nodes=4, tau=1
        )
        angles = targets[PSEUDO_THREE_BODY_ANGLES_KEY]
        self.assertTrue(torch.isfinite(angles).all())
        # Pair (1, 2) is collinear and opposite -> pi; pairs with atom 3 are
        # degenerate and clamped to finite values.
        triples = targets[THREE_BODY_EDGE_INDEX_KEY]
        edge_pairs = [
            frozenset(
                (edge_index[1, triples[0, t]].item(), edge_index[1, triples[1, t]].item())
            )
            for t in range(triples.shape[1])
        ]
        opposite_idx = edge_pairs.index(frozenset((1, 2)))
        torch.testing.assert_close(
            angles[opposite_idx], torch.full_like(angles[opposite_idx], math.pi)
        )

    def test_batched_graph_matches_individual_graphs(self):
        positions_2 = self.positions + torch.tensor([10.0, 0.0, 0.0])
        velocities_2 = self.velocities * 0.5
        shifts_2 = self.shifts * 0.0
        batch_positions = torch.cat([self.positions, positions_2], dim=0)
        batch_velocities = torch.cat([self.velocities, velocities_2], dim=0)
        batch_edges = torch.cat(
            [self.edge_index, self.edge_index + 3], dim=1
        )
        batch_shifts = torch.cat([self.shifts, shifts_2], dim=0)

        batch_targets = compute_pseudo_geometry_targets(
            batch_positions,
            batch_velocities,
            batch_edges,
            shifts=batch_shifts,
            num_nodes=6,
            tau=2,
        )
        targets_1 = compute_pseudo_geometry_targets(
            self.positions,
            self.velocities,
            self.edge_index,
            shifts=self.shifts,
            num_nodes=3,
            tau=2,
        )
        targets_2 = compute_pseudo_geometry_targets(
            positions_2,
            velocities_2,
            self.edge_index,
            shifts=shifts_2,
            num_nodes=3,
            tau=2,
        )

        torch.testing.assert_close(
            batch_targets[PSEUDO_EDGE_VECTORS_KEY],
            torch.cat(
                [
                    targets_1[PSEUDO_EDGE_VECTORS_KEY],
                    targets_2[PSEUDO_EDGE_VECTORS_KEY],
                ],
                dim=0,
            ),
        )
        torch.testing.assert_close(
            batch_targets[PSEUDO_THREE_BODY_ANGLES_KEY],
            torch.cat(
                [
                    targets_1[PSEUDO_THREE_BODY_ANGLES_KEY],
                    targets_2[PSEUDO_THREE_BODY_ANGLES_KEY],
                ],
                dim=0,
            ),
        )
        self.assertEqual(
            batch_targets[THREE_BODY_EDGE_INDEX_KEY].shape, (2, 2)
        )
        self.assertEqual(
            batch_targets[THREE_BODY_EDGE_INDEX_KEY][0, 1].item(), 3
        )

    def test_from_graph_wrapper(self):
        graph = AtomicGraph(
            pos=self.positions,
            edge_index=self.edge_index,
            shifts=self.shifts,
            velocities=self.velocities,
        )
        wrapped = compute_pseudo_geometry_targets_from_graph(
            graph, self.velocities, tau=2
        )
        direct = compute_pseudo_geometry_targets(
            self.positions,
            self.velocities,
            self.edge_index,
            shifts=self.shifts,
            num_nodes=3,
            tau=2,
        )
        for key in direct:
            torch.testing.assert_close(wrapped[key], direct[key])

        graph_without_shifts = AtomicGraph(
            pos=self.positions,
            edge_index=self.edge_index,
            velocities=self.velocities,
        )
        wrapped_no_shifts = compute_pseudo_geometry_targets_from_graph(
            graph_without_shifts, self.velocities, tau=1
        )
        self.assertEqual(
            wrapped_no_shifts[PSEUDO_EDGE_VECTORS_KEY].shape[0], 3
        )

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            compute_pseudo_geometry_targets(
                self.positions,
                self.velocities,
                self.edge_index,
                tau=-1,
            )
        with self.assertRaises(ValueError):
            compute_pseudo_geometry_targets(
                self.positions,
                torch.zeros(2, 3),
                self.edge_index,
                tau=1,
            )


if __name__ == "__main__":
    unittest.main()
