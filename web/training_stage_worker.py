"""Run one fixed stage in a fresh process to keep model caches isolated."""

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
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import inference
from training_comparison import catalog

base = PROJECT_ROOT
job, stage_id = sys.argv[1:]
library = base / 'models/deeplabv3plus/versions/training_stages'
row = catalog()[stage_id]
if row['kind'] == 'legacy':
    weight = library / row['weight']
    digest = hashlib.sha256()
    with weight.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != row['sha256']:
        raise ValueError('Stage checkpoint checksum mismatch')
    inference.MODEL_CONFIG['deeplabv3plus']['paths'] = [weight]
settings = json.loads((base / f'runs/web/outputs/{job}_comparison.json').read_text(encoding='utf8'))
started = time.perf_counter()
prefix = f'{job}_{stage_id}'
result = inference.analyze_image(base / f'runs/web/outputs/{job}_original.png', base / 'runs/web/outputs', prefix,
                                 settings['gsd'], settings['coefficient'], row['model'])
result.update(stage_id=stage_id, model_id=row['model'], elapsed_seconds=round(time.perf_counter()-started, 2),
              mask_url='/outputs/'+result['mask_filename'], overlay_url='/outputs/'+result['overlay_filename'])
path = base / f'runs/web/outputs/{prefix}_comparison_result.json'
temporary = path.with_suffix('.tmp')
temporary.write_text(json.dumps(result, ensure_ascii=False), encoding='utf8')
os.replace(temporary, path)
