import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SCRIPTS = os.path.join(ROOT, "scripts", "md17_uracil")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)


def load_script(filename):
    spec = importlib.util.spec_from_file_location(
        os.path.splitext(filename)[0], os.path.join(SCRIPTS, filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_data_root(root, molecule, interval, transitions, split_frames):
    data_root = os.path.join(root, f"trajcast_{molecule}")
    os.makedirs(data_root, exist_ok=True)
    with open(os.path.join(data_root, "meta.json"), "w") as f:
        json.dump(
            {
                "molecule": molecule,
                "splits": {
                    "train": {
                        "sample_interval": interval,
                        "transitions": transitions,
                        "split_frames": split_frames,
                    },
                    "val": {},
                    "test": {},
                },
            },
            f,
        )
    return data_root


def finetune_args(data_root, molecule="aspirin", y=100, pretrained_ckpt=None):
    return types.SimpleNamespace(
        exp="ft_test",
        log_root="logs/test_md17",
        molecule=molecule,
        data_root=data_root,
        hidden_channels=64,
        num_mp_layers=5,
        o3_backend="e3nn",
        y=y,
        scheduler="none",
        plateau_patience=200,
        min_lr=1e-6,
        warmup_epochs=10,
        warmup_start_factor=0.1,
        epochs=100,
        seed=100,
        device="cpu",
        batch_size=128,
        max_grad_norm=0.5,
        lr=3e-3,
        val_batch_size=1024,
        checkpoint_interval=100,
        keep_latest_checkpoints=False,
        save_checkpoints=False,
        save_final_model=False,
        wandb_project="test",
        wandb_entity="test",
        wandb_mode="disabled",
        pretrained_ckpt=pretrained_ckpt,
    )


class TestTrainUracilConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("train_uracil.py")

    def test_molecule_names_and_y_subsets_follow_sample_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = make_data_root(tmp, "aspirin", 2, 10027, 12706)
            expected = {100: None, 80: 8027, 60: 6027, 40: 4027, 20: 2027}
            for y, size in expected.items():
                cfg = self.module.build_config(
                    finetune_args(data_root, y=y)
                )
                self.assertEqual(cfg["data"]["name"], "aspirin_train")
                self.assertEqual(cfg["data"]["files"], ["train.extxyz"])
                if size is None:
                    self.assertNotIn("subset_size", cfg["data"])
                else:
                    self.assertEqual(cfg["data"]["subset_size"], size)
                val_data = cfg["training"]["tensorboard_settings"][
                    "loss_validation"
                ]["data"]
                self.assertEqual(val_data["name"], "aspirin_val")

    def test_uracil_y_subsets_preserve_reference_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = make_data_root(tmp, "uracil", 1, 5028, 8026)
            expected = {100: None, 80: 4028, 60: 3028, 40: 2028, 20: 1028}
            for y, size in expected.items():
                cfg = self.module.build_config(
                    finetune_args(data_root, molecule="uracil", y=y)
                )
                if size is None:
                    self.assertNotIn("subset_size", cfg["data"])
                else:
                    self.assertEqual(cfg["data"]["subset_size"], size)

    def test_checkpoint_flags_and_pretrained_ckpt_wired(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = make_data_root(tmp, "benzene", 7, 35022, 37679)
            cfg = self.module.build_config(
                finetune_args(
                    data_root,
                    molecule="benzene",
                    y=100,
                    pretrained_ckpt="logs/trajcast_pretrain/PT_cos_test/final_model.pt",
                )
            )
            self.assertFalse(
                cfg["training"]["checkpoint_settings"]["save"]
            )
            self.assertFalse(
                cfg["training"]["checkpoint_settings"]["save_final_model"]
            )
            self.assertEqual(
                cfg["training"]["pretrained_ckpt"],
                "logs/trajcast_pretrain/PT_cos_test/final_model.pt",
            )

    def test_rejects_y_subset_larger_than_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = make_data_root(tmp, "aspirin", 2, 100, 12706)
            with self.assertRaises(ValueError):
                self.module.build_config(
                    finetune_args(data_root, y=100)
                )


class TestTrainPretrainConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("train_pretrain.py")

    def make_args(self, data_root, molecule="aspirin", x=60, tau=2, vs=0.5, save_best=True):
        return types.SimpleNamespace(
            exp="PT_cos_test",
            log_root="logs/test_pretrain",
            molecule=molecule,
            data_root=data_root,
            x_percent=x,
            tau=tau,
            v_scale=vs,
            seed=100,
            device="cpu",
            batch_size=512,
            steps=5000,
            eval_every_steps=400,
            log_every_steps=100,
            val_batch_size=512,
            lr=1e-3,
            max_grad_norm=1.0,
            num_workers=0,
            pin_memory=False,
            save_best_backbone=save_best,
            wandb_project="test",
            wandb_entity="test",
            wandb_mode="disabled",
            scheduler="cosine",
            cosine_tmax=5000,
            cosine_eta_min=1e-5,
        )

    def test_molecule_pretrain_data_and_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = make_data_root(tmp, "aspirin", 2, 10027, 12706)
            cfg = self.module.build_config(
                self.make_args(data_root, x=60, tau=2, vs=0.5)
            )
            self.assertEqual(cfg["data"]["name"], "aspirin_pretrain_train")
            self.assertEqual(cfg["data"]["subset_size"], 7624)
            self.assertEqual(cfg["val_data"]["name"], "aspirin_val")
            self.assertEqual(
                cfg["model"]["pretraining"]["max_pseudo_timestep"], 2
            )
            self.assertEqual(cfg["model"]["pretraining"]["v_scale"], 0.5)
            self.assertIn(
                "best_backbone_save_path", cfg["training"]
            )
            self.assertTrue(
                cfg["training"]["model_save_path"].endswith("final_model.pt")
            )
            self.assertTrue(
                cfg["training"]["metrics_save_path"].endswith("metrics.json")
            )
            self.assertEqual(
                cfg["training"]["scheduler_settings"]["CosineAnnealingLR"]["T_max"],
                5000,
            )

    def test_no_best_backbone_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = make_data_root(tmp, "benzene", 7, 35022, 37679)
            cfg = self.module.build_config(
                self.make_args(
                    data_root, molecule="benzene", x=20, save_best=False
                )
            )
            self.assertNotIn("best_backbone_save_path", cfg["training"])
            self.assertEqual(cfg["data"]["subset_size"], 7536)


class TestEvaluateCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("evaluate_uracil.py")

    def test_self_test_expansion(self):
        # compute_ade_fde works for any atom count (aspirin-like 21 atoms)
        import torch

        base = torch.randn(2, 20, 21, 3)
        ade, fde = self.module.compute_ade_fde(base, base)
        self.assertTrue(torch.allclose(ade, torch.zeros(2)))
        self.assertTrue(torch.allclose(fde, torch.zeros(2)))


if __name__ == "__main__":
    unittest.main()
