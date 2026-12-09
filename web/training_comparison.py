"""Isolated per-checkpoint comparison, retaining the normal analysis runtime."""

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
import math
import time
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import uuid

from flask import Blueprint, current_app, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from model_versions import available_versions
from literature_service import attach, METHOD
from carbon_literature import validate_conditions

BASE = PROJECT_ROOT
OUTPUT = BASE / 'runs/web/outputs'
LIBRARY = BASE / 'models' / 'deeplabv3plus/versions/training_stages'
comparison = Blueprint('training_comparison', __name__)
worker_lock = threading.Lock()


MODEL_NAMES = {'deeplabv3plus': 'DeepLabV3+', 'pspnet': 'PSPNet', 'segformer': 'SegFormer', 'unet': 'U-Net'}


def catalog():
    legacy_path = LIBRARY / 'catalog.json'
    legacy = json.loads(legacy_path.read_text(encoding='utf8')) if legacy_path.is_file() else []
    rows = {}
    for entry in legacy:
        if not entry.get('enabled', True) or not entry.get('weight') or not (LIBRARY / entry['weight']).is_file():
            continue
        row = dict(entry, model='deeplabv3plus', kind='legacy', enabled=True)
        if row['id'] == 'stage_01':
            row['default_selected'] = False
        rows[row['id']] = row
    defaults = {
        'pspnet': {'early384', 'rerun384', 'v3_512', 'best'},
        'unet': {'unified_v2', 'stage2', 'stage3', 'best'},
        'segformer': {'v3', 'official295', 'best'},
        'deeplabv3plus': {'best'},
    }
    for entry in available_versions():
        if entry['model'] == 'deeplabv3plus' and entry['id'] != 'best':
            continue
        stage_id = entry['model'] + '--' + entry['id']
        row = {'id':stage_id, 'model':entry['model'], 'version':entry['id'],
               'kind':'best' if entry['id'] == 'best' else 'version',
               'label':entry['label'], 'version_note':entry.get('note', ''),
               'enabled':entry['enabled'],
               'default_selected':entry['enabled'] and entry['id'] in defaults[entry['model']]}
        for key in ('history_url', 'history_rows') + ('time_basis', 'architecture', 'training_summary', 'common_validation_miou', 'common_validation_source', 'timeline_order', 'format'):
            if key in entry:
                row[key] = entry[key]
        rows[stage_id] = row
    return rows


@comparison.get('/training-comparison')
def page():
    return render_template('training_comparison.html')


@comparison.get('/api/training-stages')
def stages():
    try:
        model = request.args.get('model', 'deeplabv3plus')
        if model not in (*MODEL_NAMES, 'all'):
            return jsonify(message='不支援的模型。'), 400
        rows = [r for r in catalog().values() if model == 'all' or r['model'] == model]
    except (OSError, ValueError):
        return jsonify(message='階段權重清單無法讀取。'), 503
    public = [{k: v for k, v in r.items() if k not in ('weight', 'sha256')} for r in rows]
    return jsonify(stages=public)


@comparison.post('/api/training-comparison/upload')
def upload():
    image = request.files.get('image')
    if not image or not image.filename:
        return jsonify(message='請選擇影像。'), 400
    try:
        gsd = float(request.form.get('gsd', ''))
        if 'coefficient' in request.form:raise ValueError('舊係數已停用')
        site_conditions=validate_conditions(json.loads(request.form.get('site_conditions','{}')))
        coefficient=0
        if not math.isfinite(gsd) or gsd <= 0 or not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError()
    except (ValueError, TypeError):
        return jsonify(message='GSD須大於零，且文獻場址條件格式須正確。'), 400
    suffix = Path(image.filename).suffix.lower()
    if suffix not in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'):
        return jsonify(message='支援 PNG、JPG、TIF、TIFF。'), 400
    try:
        stream = current_app.extensions['tiff_converter'](image) if suffix in ('.tif', '.tiff') else image.stream
        with Image.open(stream) as source:
            if source.width * source.height > 25_000_000:
                raise ValueError('影像上限為 2500 萬像素。')
            rgb = source.convert('RGB')
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        return jsonify(message=f'影像讀取失敗，{exc}'), 400
    job = uuid.uuid4().hex
    OUTPUT.mkdir(exist_ok=True)
    rgb.save(OUTPUT / f'{job}_original.png')
    (OUTPUT / f'{job}_comparison.json').write_text(json.dumps({'gsd': gsd, 'site_conditions':site_conditions, 'carbon_method':METHOD}), encoding='utf8')
    return jsonify(job=job, original_url=f'/outputs/{job}_original.png', gsd=gsd, carbon_method=METHOD)


@comparison.post('/api/training-comparison/<job>/<stage_id>')
def run_stage(job, stage_id):
    if not re.fullmatch(r'[0-9a-f]{32}', job):
        return jsonify(message='影像工作編號不正確。'), 400
    row = catalog().get(stage_id)
    if row is None:
        return jsonify(message='找不到此訓練階段。'), 404
    if not row['enabled']:
        return jsonify(message=row['version_note'] or '此階段仍待補設定。'), 400
    if not (OUTPUT / f'{job}_comparison.json').is_file():
        return jsonify(message='影像工作已不存在，請重新上傳。'), 404
    existing_settings=json.loads((OUTPUT / f'{job}_comparison.json').read_text(encoding='utf8'))
    if existing_settings.get('carbon_method') != METHOD:return jsonify(message='舊版紀錄保留，請重新上傳以使用文獻分項法'),409
    result_path = OUTPUT / f'{job}_{stage_id}_comparison_result.json'
    if result_path.exists():
        data=json.loads(result_path.read_text(encoding='utf8'))
        settings=json.loads((OUTPUT / f'{job}_comparison.json').read_text(encoding='utf8'))
        if settings.get('carbon_method') != METHOD:return jsonify(message='舊版工作請重新上傳'),409
        return jsonify(attach(data,OUTPUT,settings['gsd'],settings.get('site_conditions')))
    if not worker_lock.acquire(blocking=False):
        return jsonify(message='另一個階段正在推論，請稍後重試。'), 409
    try:
        started = time.perf_counter()
        if row['kind'] == 'version':
            settings = json.loads((OUTPUT / f'{job}_comparison.json').read_text(encoding='utf8'))
            prefix = f'{job}_{stage_id}'
            command = [sys.executable, str(BASE / 'web/model_version_worker.py'), row['model'],
                       row['version'], prefix, str(OUTPUT / f'{job}_original.png'),
                       str(settings['gsd']), '0']
        else:
            command = [sys.executable, str(BASE / 'web/training_stage_worker.py'), job, stage_id]
        result = subprocess.run(command, cwd=str(BASE), capture_output=True,
                                text=True, errors='replace', timeout=600)
        if result.returncode:
            current_app.logger.error('Stage %s failed: %s', stage_id, result.stderr[-3000:])
            return jsonify(message='此階段推論失敗，其他結果已保留，可重試此階段。'), 500
        if row['kind'] == 'version':
            data = json.loads((OUTPUT / f'{prefix}_version_result.json').read_text(encoding='utf8'))
            data.update(stage_id=stage_id, model_id=row['model'],
                        elapsed_seconds=round(time.perf_counter()-started, 2),
                        mask_url='/outputs/'+data['mask_filename'],
                        overlay_url='/outputs/'+data['overlay_filename'])
            temporary = result_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
            os.replace(temporary, result_path)
        data=json.loads(result_path.read_text(encoding='utf8'))
        settings=json.loads((OUTPUT / f'{job}_comparison.json').read_text(encoding='utf8'))
        if settings.get('carbon_method') != METHOD:return jsonify(message='舊版工作請重新上傳'),409
        return jsonify(attach(data,OUTPUT,settings['gsd'],settings.get('site_conditions')))
    except subprocess.TimeoutExpired:
        return jsonify(message='此階段超過十分鐘，可縮小影像後重試。'), 504
    finally:
        worker_lock.release()


