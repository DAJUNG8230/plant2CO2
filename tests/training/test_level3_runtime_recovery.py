"""Regression tests: first-batch Dice loss and failed-run recovery guard."""

# Resolve shared imports from the project root after directory classification.
import sys as _sys
import os as _os
from pathlib import Path as _Path
_project_root = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_project_root))
from project_paths import PROJECT_ROOT, checkpoint_path, configure_imports
configure_imports()
if __name__ == "__main__":
    _os.chdir(PROJECT_ROOT)
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = PROJECT_ROOT
sys.path.insert(0, str(ROOT / "training"))

from experiment_planner import archive_failed_preflight, save_decision


class TrainLossAndRecoveryTests(unittest.TestCase):
    def test_masked_dice_loss_without_main_scope(self):
        import torch
        spec = importlib.util.spec_from_file_location("deeplab_v5_train_regression", ROOT / "training/deeplab/scripts/train.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        outputs = torch.randn(2, 6, 8, 8, requires_grad=True)
        targets = torch.randint(0, 6, (2, 8, 8))
        targets[0, 0, 0] = 255
        loss = module.masked_dice_loss(outputs, targets)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(torch.isfinite(outputs.grad).all().item())

    def test_per_crop_vegetation_coverage_absolute_errors(self):
        import torch
        spec = importlib.util.spec_from_file_location("deeplab_v5_coverage", ROOT / "training/deeplab/scripts/train.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        gt = torch.tensor([
            [[2, 3], [0, 255]],
            [[0, 0], [5, 5]],
        ], dtype=torch.long)
        pred = torch.tensor([
            [[2, 0], [0, 5]],
            [[0, 2], [5, 5]],
        ], dtype=torch.long)
        result = module.per_image_vegetation_coverage_errors(pred, gt, gt != 255)
        self.assertEqual(result.numel(), 2)
        self.assertAlmostEqual(result[0].item(), 100 / 3, places=4)
        self.assertAlmostEqual(result[1].item(), 25.0, places=4)
        ignored = torch.full_like(gt, 255)
        self.assertEqual(module.per_image_vegetation_coverage_errors(pred, ignored,
                         ignored != 255).numel(), 0)

    def test_recover_failed_pre_epoch_archives_without_deleting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("control_for_shrub_weight_down_pilot", "shrub_weight_down_pilot"):
                folder = root / name
                folder.mkdir()
                (folder / "class_weights.png").write_bytes(b"keep this file")
            save_decision(root / "monitor" / "experiment_decision.json", {
                "status": "failed", "experiment_id": "shrub_weight_down",
                "control_output": str(root / "control_for_shrub_weight_down_pilot"),
                "output": str(root / "shrub_weight_down_pilot"),
            })
            archive_failed_preflight(root)
            archives = list((root / "failed_runs").iterdir())
            self.assertEqual(len(archives), 2)
            for archive in archives:
                self.assertEqual((archive / "class_weights.png").read_bytes(), b"keep this file")

    def test_recovery_refuses_existing_model_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "control_for_shrub_weight_down_pilot"
            first.mkdir()
            (checkpoint_path(first / "latest_state.pth")).write_bytes(b"must preserve")
            save_decision(root / "monitor" / "experiment_decision.json", {
                "status": "failed", "experiment_id": "shrub_weight_down",
                "control_output": str(first),
                "output": str(root / "shrub_weight_down_pilot"),
            })
            with self.assertRaises(RuntimeError):
                archive_failed_preflight(root)
            self.assertTrue((checkpoint_path(first / "latest_state.pth")).exists())


if __name__ == "__main__":
    unittest.main()
