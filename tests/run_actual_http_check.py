"""Actual CPU HTTP attempts using recovered weights; never invent missing models.

This does not access or change the Windows deployment. Config overrides are
process-local test paths; model construction/preprocessing remain base versions.
"""
import io,json,sys,threading,traceback,urllib.request,urllib.error,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import app,inference,torch
from werkzeug.serving import make_server

OUT=ROOT/'website_update_report';OUT.mkdir(exist_ok=True)
prior=ROOT.parent/'plant2CO2_review/final_review/02_common_validation/reinference_selected'
import csv
with (prior/'image_manifest.csv').open(encoding='utf-8-sig') as f:record=next(csv.DictReader(f))
image=Path(record['image'])
weights=ROOT.parents[1]/'work/review_extracted/plant2CO2_four_model_weights/models'
paths={'unet':weights/'unet_best.pth','deeplabv3plus':weights/'deeplabv3plus_best.pth','pspnet':weights/'best_pnet.pth',
 'segformer':ROOT.parents[1]/'work/review_extracted/final_segformer/SegFormer_B0_Full_FLAIR_Web_Integration'}
for name,path in paths.items():inference.MODEL_CONFIG[name]['paths']=[path]
torch.set_num_threads(2)
app.UPLOAD_DIR=OUT/'actual_http/uploads';app.OUTPUT_DIR=OUT/'actual_http/outputs'
app.UPLOAD_DIR.mkdir(parents=True,exist_ok=True);app.OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
server=make_server('127.0.0.1',0,app.app);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
base=f'http://127.0.0.1:{server.server_port}'
results=[]
try:
 for route in ['/','/api/status','/api/literature/sources','/static/literature.js']:
  with urllib.request.urlopen(base+route) as r:results.append(dict(route=route,status=r.status,bytes=len(r.read()),kind='actual HTTP route'))
 for model in ['unet','deeplabv3plus','pspnet','segformer']:
  boundary='----plant2co2LiteratureV2'
  parts=[]
  for k,v in [('model',model),('gsd','20'),('site_conditions','{}')]:parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
  parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="real_flair.png"\r\nContent-Type: image/png\r\n\r\n'.encode()+image.read_bytes()+b'\r\n')
  body=b''.join(parts)+f'--{boundary}--\r\n'.encode()
  req=urllib.request.Request(base+'/api/analyze',body,{'Content-Type':'multipart/form-data; boundary='+boundary})
  try:
   with urllib.request.urlopen(req,timeout=240) as response:status=response.status;data=json.load(response)
  except urllib.error.HTTPError as exc:status=exc.code;data=json.load(exc)
  weight_file=paths[model] if paths[model].is_file() else paths[model]/'model/best.pt'
  digest=hashlib.sha256()
  with weight_file.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
  results.append(dict(model=model,status=status,success=data.get('success'),message=data.get('message'),test_weight_sha256=digest.hexdigest(),
    literature_status=data.get('literature_analysis',{}).get('total_status'),test_weight=str(paths[model]),image=str(image),kind='actual CPU inference HTTP attempt; recovered test weights, not Windows weights'))
  if status==200:
   (OUT/f'actual_http/{model}_response.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
finally:server.shutdown();thread.join()
(OUT/'actual_http_results.json').write_text(json.dumps(dict(platform=sys.platform,torch=torch.__version__,cuda=torch.cuda.is_available(),results=results),ensure_ascii=False,indent=2))
print(json.dumps(results,ensure_ascii=False,indent=2))
