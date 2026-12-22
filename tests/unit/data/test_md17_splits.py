import importlib.util
import json
import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HELPER = os.path.join(ROOT, "scripts", "md17_uracil", "md17_splits.py")
_spec = importlib.util.spec_from_file_location("md17_splits", HELPER)
md17_splits = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(md17_splits)


class TestMD17Splits(unittest.TestCase):
    def test_registry_has_all_eight_molecules(self):
        self.assertEqual(len(md17_splits.MOLECULES), 8)
        self.assertEqual(len(md17_splits.NON_URACIL_MOLECULES), 7)
        self.assertEqual(
            md17_splits.MOLECULES["benzene"], "md17_benzene2017.npz"
        )
        self.assertNotIn("uracil", md17_splits.NON_URACIL_MOLECULES)

    def test_downsampled_frame_counts(self):
        self.assertEqual(md17_splits.n_downsampled_frames(133770), 13377)
        self.assertEqual(md17_splits.n_downsampled_frames(211762), 21177)
        self.assertEqual(md17_splits.n_downsampled_frames(1), 0)

    def test_split_specs_match_geotdm_uracil_aspirin(self):
        expected = {
            13377: {
                "train": (5000, 1, 8026),
                "val": (256, 10, 2675),
                "test": (1000, 2, 2676),
            },
            21177: {
                "train": (5000, 2, 12706),
                "val": (256, 16, 4235),
                "test": (1000, 4, 4236),
            },
        }
        for n_ds, modes in expected.items():
            specs = md17_splits.split_specs(n_ds)
            for mode, (num, interval, frames) in modes.items():
                self.assertEqual(specs[mode]["num_windows"], num)
                self.assertEqual(specs[mode]["sample_interval"], interval)
                self.assertEqual(specs[mode]["split_frames"], frames)

    def test_split_specs_match_saved_geotdm_json(self):
        for molecule, n_ds in [("uracil", 13377), ("aspirin", 21177)]:
            path = os.path.join(ROOT, "logs", "splits", f"{molecule}_split.json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                saved = json.load(f)
            specs = md17_splits.split_specs(n_ds)
            for mode in ["train", "val", "test"]:
                self.assertEqual(
                    saved[mode]["n_windows"], specs[mode]["num_windows"]
                )
                self.assertEqual(
                    saved[mode]["sample_interval"],
                    specs[mode]["sample_interval"],
                )
                self.assertEqual(
                    saved[mode]["split_frames"], specs[mode]["split_frames"]
                )

    def test_finetune_transition_counts(self):
        uracil = md17_splits.split_specs(13377)["train"]
        self.assertEqual(
            [
                md17_splits.finetune_transitions(y, uracil["sample_interval"])
                for y in (100, 80, 60, 40, 20)
            ],
            [5028, 4028, 3028, 2028, 1028],
        )
        aspirin = md17_splits.split_specs(21177)["train"]
        self.assertEqual(
            [
                md17_splits.finetune_transitions(y, aspirin["sample_interval"])
                for y in (100, 80, 60, 40, 20)
            ],
            [10027, 8027, 6027, 4027, 2027],
        )

    def test_y100_transitions_equal_full_clip_union_all_molecules(self):
        n_ds_by_molecule = {
            "aspirin": 21177,
            "benzene": 62799,
            "ethanol": 55510,
            "malonaldehyde": 99324,
            "naphthalene": 32625,
            "salicylic": 32023,
            "toluene": 44279,
            "uracil": 13377,
        }
        for molecule, n_ds in n_ds_by_molecule.items():
            train = md17_splits.split_specs(n_ds)["train"]
            self.assertEqual(
                md17_splits.finetune_transitions(100, train["sample_interval"]),
                train["transitions"],
                molecule,
            )
            self.assertLessEqual(train["transitions"], train["split_frames"])

    def test_pretrain_prefix_frames(self):
        self.assertEqual(
            [
                md17_splits.pretrain_prefix_frames(x, 8026)
                for x in (100, 60, 20)
            ],
            [8026, 4816, 1605],
        )
        self.assertEqual(
            [
                md17_splits.pretrain_prefix_frames(x, 12706)
                for x in (100, 60, 20)
            ],
            [12706, 7624, 2541],
        )
        with self.assertRaises(ValueError):
            md17_splits.pretrain_prefix_frames(0, 8026)
        with self.assertRaises(ValueError):
            md17_splits.pretrain_prefix_frames(101, 8026)

    def test_unknown_molecule_raises(self):
        with self.assertRaises(KeyError):
            md17_splits.molecule_npz("water")
        with self.assertRaises(KeyError):
            md17_splits.molecule_data_dir("water")


if __name__ == "__main__":
    unittest.main()
