import importlib.util
import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PLOT = os.path.join(
    ROOT, ".agent", "2026-12-20", "exp1", "plot_results.py"
)
_spec = importlib.util.spec_from_file_location("exp1_plot_results", PLOT)
plot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plot)


class TestExp1PlotSelection(unittest.TestCase):
    def test_selects_minimum_final_pretrain_train_loss_per_x(self):
        data = {
            "pretrain": {},
            "finetune": {str(y): {} for y in plot.Y_VALUES},
        }
        losses = {
            (100, 0, 0.1): 1.5,
            (100, 0, 0.5): 1.4,
            (100, 1, 0.1): 1.7,
            (100, 1, 0.5): 1.2,
            (100, 2, 0.1): 1.3,
            (100, 2, 0.5): 1.6,
            (60, 0, 0.1): 0.9,
        }
        for (x, tau, vs), loss in losses.items():
            arm = plot.arm_id(x, tau, vs)
            data["pretrain"][arm] = {"final_train_loss": loss}
            for y in plot.Y_VALUES:
                data["finetune"][str(y)][arm] = {"summary": {}}
        selected = plot.select_tau_vscale(data, 100)
        self.assertEqual(set(selected), set(plot.Y_VALUES))
        for y, sel in selected.items():
            self.assertEqual(sel["tau"], 1)
            self.assertEqual(sel["v_scale"], 0.5)
            self.assertAlmostEqual(sel["final_train_loss"], 1.2)
        selected60 = plot.select_tau_vscale(data, 60)
        self.assertEqual(selected60[20]["tau"], 0)
        selected20 = plot.select_tau_vscale(data, 20)
        self.assertEqual(selected20, {})

    def test_tie_breaks_on_smaller_tau_then_v_scale(self):
        data = {
            "pretrain": {
                plot.arm_id(100, 1, 0.1): {"final_train_loss": 1.0},
                plot.arm_id(100, 0, 0.5): {"final_train_loss": 1.0},
                plot.arm_id(100, 0, 0.1): {"final_train_loss": 1.0},
            },
            "finetune": {str(y): {} for y in plot.Y_VALUES},
        }
        for arm in data["pretrain"]:
            for y in plot.Y_VALUES:
                data["finetune"][str(y)][arm] = {"summary": {}}
        selected = plot.select_tau_vscale(data, 100)
        self.assertEqual(selected[100]["tau"], 0)
        self.assertEqual(selected[100]["v_scale"], 0.1)

    def test_summary_value_prefers_valid_then_raw(self):
        summary = {
            "ade_mean_mean": 1.0,
            "ade_mean_std": 0.2,
            "ade_mean_valid_mean": 0.8,
            "ade_mean_valid_std": 0.1,
        }
        self.assertEqual(plot.summary_value(summary, "ade_mean", "mean"), 0.8)
        self.assertEqual(plot.summary_value(summary, "ade_mean", "std"), 0.1)
        summary.pop("ade_mean_valid_mean")
        summary.pop("ade_mean_valid_std")
        self.assertEqual(plot.summary_value(summary, "ade_mean", "mean"), 1.0)
        self.assertEqual(plot.summary_value(summary, "ade_mean", "std"), 0.2)


if __name__ == "__main__":
    unittest.main()
