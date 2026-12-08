"""Allowlisted training versions, using isolated inference for historical weights."""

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
import json
from pathlib import Path
import subprocess
import sys
import threading

BASE = PROJECT_ROOT
CATALOG = BASE / 'models/catalog.json'
version_lock = threading.Lock()


def get_versions():
    return json.loads(CATALOG.read_text(encoding='utf8'))


def version_available(row):
    """Exclude non-model events and versions without the required local files."""
    if not row.get('enabled'):
        return False
    if row['id'] == 'best':
        # Deployed models resolve their own fallback paths (including ZIP bundles).
        from inference import _get_model_path
        return _get_model_path(row['model']) is not None
    if row.get('format') not in {
        'smp', 'unet_full_checkpoint', 'pspnet_raw_resize',
        'segformer_official', 'segformer_v3', 'native_unet4',
        'native_pspnet7', 'native_aa_unet',
    }:
        return False
    if not row.get('path') or not (BASE / row['path']).is_file():
        return False
    if row['format'] in {'segformer_official', 'segformer_v3'}:
        return bool(row.get('config')) and (BASE / row['config']).is_file()
    return True


def available_versions():
    return [row for row in get_versions() if version_available(row)]


def get_version(model, version):
    row = next((r for r in get_versions() if r['model'] == model and r['id'] == version), None)
    if row is None:
        raise ValueError('找不到此模型的訓練階段。')
    if not version_available(row):
        raise ValueError('此訓練階段目前無法分析，請重新整理並選擇可用版本。')
    return row


def public_versions():
    return [{k: r[k] for k in ('model', 'id', 'label', 'enabled', 'note', 'history_url', 'history_rows', 'num_classes', 'class_names', 'time_basis', 'architecture', 'training_summary', 'common_validation_miou', 'common_validation_source', 'timeline_order') if k in r} for r in available_versions()]


def analyze_selected_version(image_path, output_dir, job_id, model, version, gsd, coefficient):
    if not version_lock.acquire(blocking=False):
        raise RuntimeError('另一個階段正在推論，請稍後重試。')
    try:
        result = subprocess.run(
            [sys.executable, str(BASE / 'web/model_version_worker.py'), model, version, job_id,
             str(image_path), str(gsd), str(coefficient)],
            cwd=str(BASE), capture_output=True, text=True, errors='replace', timeout=600)
        if result.returncode:
            raise RuntimeError('此階段推論失敗，' + result.stderr[-400:])
        return json.loads((output_dir / f'{job_id}_version_result.json').read_text(encoding='utf8'))
    finally:
        version_lock.release()

