"""Real HTTP analysis using recovered checkpoints and one real dataset image."""
import argparse
import csv
import json
from pathlib import Path
import sys
import threading

import requests
from werkzeug.serving import make_server

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from project_paths import configure_imports
configure_imports()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-config',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    import torch
    import inference
    from web.app import app
    torch.set_num_threads(2)
    config=json.loads(args.model_config.read_text())
    for name,row in config.items():inference.MODEL_CONFIG[name]['paths']=[Path(row['path'])]
    row=next(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    args.out.mkdir(parents=True,exist_ok=False)
    server=make_server('127.0.0.1',0,app)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    results=[]
    try:
        for name in config:
            with Path(row['image']).open('rb') as stream:
                response=requests.post(base+'/api/analyze',files={'image':('real_validation_image.png',stream,'image/png')},
                    data=dict(model=name,version='best',gsd='20',carbon_coefficient='.4',scenario_id='grass_cover'),timeout=300)
            data=response.json()
            if response.status_code!=200:raise RuntimeError(f'{name}: {data}')
            assert data['success'] and data['is_measured_carbon_sink'] is False
            assert sum(c['pixels'] for c in data['class_stats'])==512*512
            assert abs(data['vegetation_area_m2']-data['vegetation_pixels']*.04)<.00011
            assert abs(data['annual_scenario_estimate_kg_co2e']-data['vegetation_area_m2']*.4)<.00011
            for key in ['mask_url','overlay_url','class_id_mask_url']:
                assert requests.get(base+data[key],timeout=30).status_code==200
            results.append(dict(model=name,http_status=response.status_code,result=data,checkpoint_config=config[name]))
        status=requests.get(base+'/api/status').json()
        assert all(r['loaded'] for r in status['models'].values())
        (args.out/'runtime_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
        (args.out/'real_model_api_tests.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
        print('PASS real HTTP + real checkpoints:',','.join(config))
    finally:
        server.shutdown();thread.join(timeout=5)


if __name__=='__main__':main()
