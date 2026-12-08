"""Availability rules without loading GPU models or modifying real checkpoints."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'web'))
import model_versions as versions
import training_comparison as comparison
from flask import Flask


class AvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.catalog_path = self.base / 'catalog.json'
        self.library = self.base / 'legacy'
        self.library.mkdir()
        self.weight = self.base / 'valid.pth'
        self.weight.touch()
        self.rows = [
            dict(model='unet', id='best', label='deployed', enabled=True, path=''),
            dict(model='unet', id='valid', label='valid', enabled=True, path='valid.pth', format='smp'),
            dict(model='unet', id='missing', label='missing', enabled=True, path='missing.pth', format='smp'),
            dict(model='unet', id='event', label='event', enabled=False, path='', format='timeline_event'),
            dict(model='segformer', id='config', label='config', enabled=True, path='valid.pth', format='segformer_v3', config='config.json'),
            dict(model='unet', id='unsupported', label='unsupported', enabled=True, path='valid.pth', format='unknown'),
        ]
        self.catalog_path.write_text(json.dumps(self.rows))
        patches = [patch.object(versions, 'BASE', self.base),
                   patch.object(versions, 'CATALOG', self.catalog_path),
                   patch.object(comparison, 'LIBRARY', self.library),
                   patch.dict(sys.modules, inference=types.SimpleNamespace(_get_model_path=lambda name: self.weight))]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        app = Flask(__name__)
        app.register_blueprint(comparison.comparison)
        self.client = app.test_client()

    def test_public_list_excludes_disabled_missing_config_and_unsupported(self):
        self.assertEqual([row['id'] for row in versions.public_versions()], ['best', 'valid'])
        self.assertNotIn('path', versions.public_versions()[1])

    def test_best_uses_deployed_resolver_instead_of_empty_catalog_path(self):
        self.assertEqual(versions.get_version('unet', 'best')['id'], 'best')
        with patch.dict(sys.modules, inference=types.SimpleNamespace(_get_model_path=lambda name: None)):
            self.assertNotIn('best', [row['id'] for row in versions.public_versions()])

    def test_direct_request_for_hidden_version_is_rejected(self):
        for version in ('missing', 'event', 'unsupported'):
            with self.subTest(version=version), self.assertRaises(ValueError):
                versions.get_version('unet', version)

    def test_required_config_and_weight_changes_are_reflected_without_restart(self):
        (self.base / 'config.json').write_text('{}')
        self.assertIn('config', [row['id'] for row in versions.public_versions()])
        self.weight.unlink()
        self.assertNotIn('valid', [row['id'] for row in versions.public_versions()])

    def test_comparison_api_filters_legacy_and_version_rows(self):
        (self.library / 'catalog.json').write_text(json.dumps([
            dict(id='existing', label='existing', weight='../valid.pth'),
            dict(id='gone', label='gone', weight='missing.pth'),
        ]))
        response = self.client.get('/api/training-stages?model=all')
        self.assertEqual(response.status_code, 200)
        self.assertEqual({row['id'] for row in response.json['stages']},
                         {'existing', 'unet--best', 'unet--valid'})
        rejected = self.client.post('/api/training-comparison/' + 'a' * 32 + '/gone')
        self.assertEqual(rejected.status_code, 404)

    def test_missing_legacy_catalog_keeps_other_models_available(self):
        response = self.client.get('/api/training-stages?model=all')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json['stages']), 2)


if __name__ == '__main__':
    unittest.main()
