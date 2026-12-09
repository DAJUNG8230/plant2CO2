import importlib.util
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'web'))
sys.path.insert(0, str(ROOT / 'tools/review'))
from carbon_calculation import calculate_scenario
from checkpoint_files import checkpoint_complete
from review_validation import confusion, scores, error_summary


class ResearchCalculations(unittest.TestCase):
    def test_original_scale_and_cm_conversion(self):
        self.assertAlmostEqual(calculate_scenario(250000, 20, .4)['vegetation_area_m2'], 10000)
        self.assertAlmostEqual(calculate_scenario(250000, 20, .4)['annual_scenario_estimate_kg_co2e'], 4000)

    def test_gsd_squared_sensitivity(self):
        reference = calculate_scenario(100, 20, .4)['vegetation_area_m2']
        self.assertAlmostEqual(calculate_scenario(100, 18, .4)['vegetation_area_m2']/reference, .81)
        self.assertAlmostEqual(calculate_scenario(100, 22, .4)['vegetation_area_m2']/reference, 1.21)

    def test_zero_coefficient_and_pixels_are_valid(self):
        self.assertEqual(calculate_scenario(0, 20, .4)['annual_scenario_estimate_kg_co2e'], 0)
        self.assertEqual(calculate_scenario(100, 20, 0)['annual_scenario_estimate_kg_co2e'], 0)

    def test_invalid_parameters(self):
        for args in [(-1, 20, .4), (1, 0, .4), (1, 20, -1), (1.5, 20, .4), (True, 20, .4),
                     (1, float('nan'), .4), (1, 20, float('inf')), (1, 1e308, .4)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                calculate_scenario(*args)

    def test_shared_ignore_region_and_binary_merge(self):
        gt = np.array([[0, 2, 3], [4, 5, 255]], dtype=np.uint8)
        pred = np.array([[2, 3, 3], [4, 1, 5]], dtype=np.uint8)
        cm = confusion(gt, pred)
        _, result = scores(cm)
        self.assertEqual(cm.sum(), 5)
        self.assertEqual(result['pixel_accuracy'], 2/5)
        self.assertEqual(result['binary_vegetation_iou'], 3/5)

    def test_unmapped_prediction_counts_as_error(self):
        gt, pred = np.array([[2]], dtype=np.uint8), np.array([[6]], dtype=np.uint8)
        cm = confusion(gt, pred)
        self.assertEqual(scores(cm)[1]['binary_vegetation_iou'], 0)
        self.assertEqual(cm[2, 6], 1)

    def test_bad_dimensions_and_ids_are_rejected(self):
        for gt, pred in [(np.zeros((2,2)), np.zeros((1,1))), (np.array([[7]]), np.array([[0]])),
                         (np.array([[0]]), np.array([[255]]))]:
            with self.assertRaises(ValueError):
                confusion(gt, pred)

    def test_macro_rule_is_explicit(self):
        cm = confusion(np.array([[2, 2]], dtype=np.uint8), np.array([[2, 5]], dtype=np.uint8))
        self.assertEqual(scores(cm, 'gt_supported')[1]['macro_iou'], .5)
        self.assertEqual(scores(cm, 'union')[1]['macro_iou'], .25)

    def test_net_bias_does_not_replace_mae(self):
        summary = error_summary([-10, 10])
        self.assertEqual(summary['total_bias'], 0)
        self.assertEqual(summary['mae'], 10)
        self.assertEqual(summary['rmse'], 10)

    def test_partial_segformer_folder_is_not_available(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'config.json').write_text('{}')
            self.assertFalse(checkpoint_complete(root, 'segformer'))
            (root/'model').mkdir()
            (root/'model/best.pt').write_bytes(b'unit-test-placeholder-not-real-weights')
            self.assertTrue(checkpoint_complete(root, 'segformer'))


if __name__ == '__main__':
    unittest.main()
