import os
import shutil
import tempfile
import unittest

import torch

from trajcast.data.dataset import AtomicGraphDataset


class TestAtomicGraphDatasetSubset(unittest.TestCase):
    def _make_dataset(self, root, subset_size=None):
        return AtomicGraphDataset(
            root=root,
            name="aspirin_subset",
            cutoff_radius=5.0,
            files=["aspirin_energy.extxyz"],
            atom_type_mapper={1: 0, 6: 1, 8: 2},
            rename=True,
            subset_size=subset_size,
        )

    def test_prefix_subset_keeps_first_graphs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            shutil.copy(
                "tests/unit/data/data/aspirin_energy.extxyz",
                os.path.join(tmp_dir, "aspirin_energy.extxyz"),
            )
            full = self._make_dataset(tmp_dir)
            self.assertGreater(len(full), 3)
            subset = self._make_dataset(tmp_dir, subset_size=3)

            self.assertEqual(len(subset), 3)
            self.assertEqual(
                subset.num_nodes,
                sum(dataset.num_nodes for dataset in full[:3]),
            )
            for idx in range(3):
                torch.testing.assert_close(
                    subset[idx].pos, full[idx].pos
                )
                torch.testing.assert_close(
                    subset[idx].edge_index, full[idx].edge_index
                )
            # Aggregated attributes follow the truncated slices.
            self.assertEqual(
                subset.displacements.shape[0], subset.num_nodes
            )
            torch.testing.assert_close(
                subset.displacements,
                torch.cat([full[idx].displacements for idx in range(3)]),
            )

    def test_rejects_invalid_subset_size(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            shutil.copy(
                "tests/unit/data/data/aspirin_energy.extxyz",
                os.path.join(tmp_dir, "aspirin_energy.extxyz"),
            )
            full = self._make_dataset(tmp_dir)
            with self.assertRaises(ValueError):
                self._make_dataset(tmp_dir, subset_size=0)
            with self.assertRaises(ValueError):
                self._make_dataset(tmp_dir, subset_size=-2)
            with self.assertRaises(ValueError):
                self._make_dataset(tmp_dir, subset_size=len(full) + 1)


if __name__ == "__main__":
    unittest.main()
