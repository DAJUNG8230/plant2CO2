"""SegFormer active Full FLAIR adapter tests; no GPU or real checkpoint needed."""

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
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = PROJECT_ROOT
sys.path.insert(0, str(ROOT))
import inference


class _ConstantSixClassModel:
    def __call__(self, pixel_values):
        logits = torch.zeros(
            (pixel_values.shape[0], 6, 128, 128), device=pixel_values.device, dtype=torch.float32
        )
        logits[:, 3] = 10
        return type("Output", (), {"logits": logits})()


class SegFormerDeploymentTests(unittest.TestCase):
    def test_deployment_path_has_priority(self):
        self.assertEqual(
            inference.MODEL_CONFIG["segformer"]["paths"][0].name,
            'SegFormer_B0_Full_FLAIR_Web_Integration',
        )

    def test_tiled_prediction_restores_original_shape(self):
        info = None  # Active Full FLAIR uses the tiled runtime.
        with patch.dict(inference._PROCESSORS, {"segformer": info}), patch.object(
            inference, "load_model", return_value=_ConstantSixClassModel()
        ):
            for shape in ((900, 1400, 3), (1400, 900, 3), (180, 180, 3)):
                with self.subTest(shape=shape):
                    rgb = np.zeros(shape, dtype=np.uint8)
                    mask = inference._predict_segformer(rgb)
                    self.assertEqual(mask.shape, shape[:2])
                    self.assertEqual(mask.dtype, np.uint8)
                    self.assertTrue(np.all(mask == 3))

    def test_deployment_class_order_matches_six_ground_categories(self):
        self.assertEqual(inference.VEGETATION_CLASS_IDS, [2, 3, 4, 5])
        self.assertEqual(len(inference.CLASS_NAMES), 6)


if __name__ == "__main__":
    unittest.main()
