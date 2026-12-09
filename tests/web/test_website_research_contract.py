"""Real Flask routes and calculation pipeline; prediction is an explicit fixture."""
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'web'))
import app as website
import inference


class WebsiteResearchContract(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.client = website.app.test_client()
        for item in [patch.object(website, 'UPLOAD_DIR', self.root),
                     patch.object(website, 'OUTPUT_DIR', self.root),
                     patch.object(website, 'get_version', return_value={'label':'explicit unit-test fixture'}),
                     patch.object(inference, '_get_model_path', return_value=self.root/'unit_test_not_real.pth')]:
            item.start(); self.addCleanup(item.stop)

    def form(self, **overrides):
        stream = BytesIO()
        Image.new('RGB', (4, 3)).save(stream, 'PNG')
        stream.seek(0)
        result = dict(image=(stream,'fixture.png'),model='unet',version='best',gsd='20',carbon_coefficient='.4',scenario_id='grass_cover')
        result.update(overrides)
        return result

    def test_true_calculation_and_mask_output_with_explicit_prediction_fixture(self):
        mask = np.array([[0,1,2,3],[4,5,0,1],[2,3,4,5]],dtype=np.uint8)
        with patch.object(inference,'predict_with_model',return_value=mask):
            response = self.client.post('/api/analyze',data=self.form())
        self.assertEqual(response.status_code,200)
        data = response.json
        self.assertEqual(data['vegetation_pixels'],8)
        self.assertEqual(data['vegetation_area_m2'],.32)
        self.assertEqual(data['annual_scenario_estimate_kg_co2e'],.128)
        self.assertFalse(data['is_measured_carbon_sink'])
        self.assertEqual(data['land_management_scenario'],'草生栽培')
        self.assertEqual(sum(r['pixels'] for r in data['class_stats']),12)
        self.assertAlmostEqual(sum(r['area_m2'] for r in data['class_stats']),.48)
        with Image.open(self.root/data['class_id_mask_filename']) as source:
            np.testing.assert_array_equal(np.asarray(source),mask)

    def test_bad_gsd_coefficient_and_scenario_are_rejected(self):
        for params in [dict(gsd='nan'),dict(gsd='0'),dict(gsd='1e308'),dict(carbon_coefficient='inf'),
                       dict(carbon_coefficient='-1'),dict(scenario_id='invalid'),dict(scenario_id='grass_cover',carbon_coefficient='.35')]:
            with self.subTest(params=params):
                self.assertEqual(self.client.post('/api/analyze',data=self.form(**params)).status_code,400)

    def test_invalid_image_returns_client_error(self):
        response = self.client.post('/api/analyze', data=self.form(image=(BytesIO(b'not an image'),'wrong.png')))
        self.assertEqual(response.status_code,400)

    def test_missing_image_and_model_are_rejected(self):
        self.assertEqual(self.client.post('/api/analyze',data={}).status_code,400)
        self.assertEqual(self.client.post('/api/analyze',data=self.form(model='unknown')).status_code,400)

    def test_pages_disclose_scenario_limitations(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code,200)
        self.assertIn('假設情境係數',response.get_data(as_text=True))
        self.assertIn('非實測碳匯量',response.get_data(as_text=True))
        self.assertEqual(self.client.get('/training-comparison').status_code,200)


if __name__ == '__main__':
    unittest.main()
