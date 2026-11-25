
# Resolve shared imports from the project root after directory classification.
import sys as _sys
import os as _os
from pathlib import Path as _Path
_project_root = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_project_root))
from project_paths import PROJECT_ROOT, checkpoint_path, run_directory, configure_imports
configure_imports()
if __name__ == "__main__":
    _os.chdir(PROJECT_ROOT)
from pathlib import Path
import csv,json,io,hashlib,torch,sys,zipfile,html,math
import segmentation_models_pytorch as smp
from datetime import datetime
torch.set_num_threads(2)
root=Path.home()/'OneDrive/桌面/plant2CO2'
base=Path('runs/evaluation/deeplab_best_runs');base.mkdir(parents=True,exist_ok=True)
archive=root/'releases'/('DeepLabV3Plus_best_each_run_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.zip')
candidates=[checkpoint_path(root/'models/deeplabv3plus/deployed/deeplabv3plus_best.pth'),checkpoint_path(root/'models/deeplabv3plus/versions/legacy/deeplabv3plus_best_backup.pth')]+sorted(root.glob('models/deeplabv3plus/versions/runs/**/best_model.pth'))
model=smp.DeepLabV3Plus(encoder_name='resnet50',encoder_weights=None,in_channels=3,classes=6).eval()
seen={};catalog=[]
def clean(v):
 if isinstance(v,float) and not math.isfinite(v):return None
 if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
 if isinstance(v,list):return [clean(x) for x in v]
 return v
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for p in candidates:
  raw=p.read_bytes();digest=hashlib.sha256(raw).hexdigest()
  payload=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
  state=payload.get('model_state_dict')
  if state is None:raise ValueError(f'No model state: {p}')
  if payload.get('encoder','resnet50')!='resnet50' or payload.get('num_classes',6)!=6:raise ValueError(f'Incompatible metadata: {p}')
  model.load_state_dict(state,strict=True)
  with torch.inference_mode(): result=model(torch.zeros(1,3,64,64))
  assert result.shape==(1,6,64,64) and torch.isfinite(result).all()
  rel=p.relative_to(root).as_posix();run=rel.rsplit('/',1)[0].replace('/','__')
  if p.parent.name=='models':run='models__'+p.stem
  if digest not in seen:
   weight='weights/'+run+'.pth';z.writestr(weight,raw);seen[digest]=weight
  metadata={k:v for k,v in payload.items() if isinstance(v,(str,int,float,bool))}
  for key in ['class_names','vegetation_class_ids','class_weights']:
   if key in payload:metadata[key]=payload[key]
  rec={'run':run,'source':str(p),'weight':seen[digest],'sha256':digest,'bytes':len(raw),'strict_load':True,'inference_smoke_passed':True,'history':[], 'recorded_best_miou':payload.get('best_miou'),'checkpoint_epoch':payload.get('epoch'),'metadata':metadata}
  if p.parent.name!='models':
   history=run_directory(p)/'history.csv'
   if history.exists():
    b=history.read_bytes();z.writestr('runs/'+run+'/history.csv',b)
    rec['history']=list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
   for doc in sorted(p.parent.iterdir()):
    if doc.is_file() and doc.name!='history.csv' and doc.suffix in ['.csv','.json','.log','.txt'] and doc.stat().st_size<12_000_000:
     z.writestr('runs/'+run+'/'+doc.name,doc.read_bytes())
  rec['history_points']=len(rec['history'])
  rec['training_epochs_recorded']=sum(float(r.get('epoch',0))>0 for r in rec['history'])
  for field in ['miou_all','miou_vegetation']:
   matches=[r for r in rec['history'] if r.get(field) and rec['recorded_best_miou'] is not None and abs(float(r[field])-rec['recorded_best_miou'])<1e-6]
   if matches:rec['best_score_history_field']=field;rec['best_score_matching_epochs']=[r['epoch'] for r in matches]
  z.writestr('runs/'+run+'/checkpoint_metadata.json',json.dumps(clean(metadata),ensure_ascii=False,indent=2))
  catalog.append(clean(rec));print(run, 'history',rec['history_points'],'verified',flush=True)
  del raw,payload,state
 # Model deployments in models/ inherit traceable history only when byte-identical to a run checkpoint.
 for rec in catalog:
  if not rec['history']:
   donor=next((r for r in catalog if r['sha256']==rec['sha256'] and r['history']),None)
   if donor:
    rec['history']=donor['history'];rec['history_points']=donor['history_points'];rec['history_source_run']=donor['run']
 summary=[]
 for r in catalog:
  summary.append({k:r.get(k,'') for k in ['run','weight','recorded_best_miou','checkpoint_epoch','best_score_history_field','history_points','training_epochs_recorded','strict_load','inference_smoke_passed','sha256','source']})
 buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
 csvdata='\ufeff'+buf.getvalue();jsondata=json.dumps(catalog,ensure_ascii=False,indent=2)
 z.writestr('model_catalog.csv',csvdata);z.writestr('model_catalog.json',jsondata)
 (base/'model_catalog.csv').write_text(csvdata,encoding='utf8')
 (base/'model_catalog.json').write_text(jsondata,encoding='utf8')
 readme='''DeepLabV3+ 本機每次實驗最佳權重與訓練紀錄

每次實驗指各 outputs_training* 實驗子資料夾的 best_model.pth，並收錄目前部署與備份版本。
weights/ 保留原始 checkpoint，SHA256 相同的副本只儲存一次；每筆來源與對應檔名見 model_catalog.csv。
所有收錄權重已用 DeepLabV3+ ResNet50、RGB 三通道、六類輸出 strict=True 完整載入，並通過有限值與尺寸推論檢查。
這表示架構載入相容。實際推論需依各次訓練的 image_size、crop_mode、正規化與標註規則設定，詳見 metadata、run_config 及原始訓練程式。

展示訓練過程
直接雙擊 index.html，選擇實驗即可查看現存的 loss、mIoU、學習率與各類 IoU 紀錄。
每份最佳權重只能呈現該次最佳狀態；曲線由原始 history.csv 提供。
沒有 history 的備份只能展示 checkpoint 指標與推論結果。
只有 epoch 0 的 candidate 是起始基準驗證，沒有訓練進步曲線。
模型檔名 best_miou 的定義依各次實驗而異，有些對應 miou_vegetation。清單標記可核對的 history 欄位；請依 run_config 解讀。
不同資料切分與標註規則的分數須各自呈現。
訓練可能仍進行中，本包是讀取時的最佳 checkpoint 與紀錄快照。

載入方法
將本包解壓到自己的網頁後端專案，安裝 PyTorch 與 segmentation-models-pytorch。
model_catalog.json 的 weight 欄位指向相對路徑。
先比對檔案 SHA256，再讀取可信的原始 checkpoint。

import torch
import segmentation_models_pytorch as smp
model = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=6)
checkpoint = torch.load(weight_path, map_location='cpu', weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'], strict=True)
model.eval()

類別與實驗的來源設定請保留。現有網站 inference.py 可使用相同 model_state_dict 載入流程。
原始訓練程式置於 training_code/；各次參數以對應 run_config.json／checkpoint_metadata.json 為準。
'''
 z.writestr('說明.txt',readme)
 for p in (root/'training').glob('*.py'):
  z.writestr('training_code/'+p.name,p.read_bytes())
 js=json.dumps(catalog,ensure_ascii=False).replace('</','<\\/')
 page='''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>DeepLabV3+ 訓練紀錄</title><style>body{font:16px system-ui;background:#f4f5f0;color:#233d31;max-width:1180px;margin:35px auto;padding:0 22px}select{font:inherit;padding:10px;width:100%}.plots{display:grid;grid-template-columns:1fr 1fr;gap:20px}canvas{width:100%;background:white;border:1px solid #ddd}pre{white-space:pre-wrap;font-size:13px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:6px}@media(max-width:700px){.plots{grid-template-columns:1fr}}</style><h1>DeepLabV3+ 訓練紀錄</h1><p>每次實驗的最佳 checkpoint 與現存 epoch 紀錄。分數依各次資料與標註規則解讀。</p><select id="run"></select><p id="info"></p><div id="plots" class="plots"></div><details><summary>Checkpoint 與參數</summary><pre id="meta"></pre></details><details><summary>逐 epoch 原始紀錄</summary><div id="records" style="overflow:auto"></div></details><script>const data=CATALOG;
const sel=document.getElementById('run');data.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.run;sel.append(o)});
function draw(){const r=data[Number(sel.value)],rows=r.history;document.getElementById('info').textContent='最佳權重 '+r.weight+' ｜紀錄 '+rows.length+' 筆 ｜checkpoint 選模分數 '+(r.recorded_best_miou==null?'未記錄':(100*r.recorded_best_miou).toFixed(2)+'%')+(r.training_epochs_recorded===0?' ｜只有起始驗證或缺少訓練紀錄':'');document.getElementById('meta').textContent=JSON.stringify({...r,history:undefined},null,2);const host=document.getElementById('plots');host.replaceChildren();const fields=rows.length?Object.keys(rows[0]).filter(k=>/loss|iou|learning_rate/i.test(k)):[];for(const key of fields){const points=rows.filter(x=>x[key]!==''&&Number.isFinite(Number(x[key]))&&Number.isFinite(Number(x.epoch))).map(x=>[Number(x.epoch),Number(x[key])]);if(!points.length)continue;const cv=document.createElement('canvas');cv.width=620;cv.height=265;host.append(cv);const c=cv.getContext('2d');c.font='15px system-ui';c.fillStyle='#233d31';c.fillText(key,15,23);let xmin=Math.min(...points.map(x=>x[0])),xmax=Math.max(...points.map(x=>x[0]));if(xmax===xmin)xmax++;let ymin=Math.min(...points.map(x=>x[1])),ymax=Math.max(...points.map(x=>x[1]));if(ymax===ymin){ymin-=0.01;ymax+=0.01}const X=x=>65+510*(x-xmin)/(xmax-xmin),Y=y=>218-175*(y-ymin)/(ymax-ymin);c.font='12px system-ui';for(let i=0;i<5;i++){let y=ymin+(ymax-ymin)*i/4;c.strokeStyle='#e3e8e0';c.beginPath();c.moveTo(65,Y(y));c.lineTo(575,Y(y));c.stroke();c.fillText(y.toPrecision(3),4,Y(y)+4)}c.fillText('epoch '+xmin,65,245);c.fillText('epoch '+(Math.max(...points.map(x=>x[0]))),500,245);c.strokeStyle='#38785c';c.lineWidth=2;c.beginPath();points.forEach(([x,y],i)=>i?c.lineTo(X(x),Y(y)):c.moveTo(X(x),Y(y)));c.stroke();for(const [x,y]of points){c.beginPath();c.arc(X(x),Y(y),3,0,7);c.fill()}}if(!fields.length)host.textContent='這份權重缺少逐 epoch 紀錄，可查看 checkpoint 參數。';const box=document.getElementById('records');box.replaceChildren();if(rows.length){const table=document.createElement('table');const keys=Object.keys(rows[0]);const head=table.insertRow();for(const k of keys){const th=document.createElement('th');th.textContent=k;head.append(th)}for(const row of rows){const tr=table.insertRow();for(const k of keys)tr.insertCell().textContent=row[k]}box.append(table)}}sel.onchange=draw;draw();</script></html>'''.replace('CATALOG',js)
 z.writestr('index.html',page);(base/'index.html').write_text(page,encoding='utf8')
 z.writestr('snapshot.json',json.dumps({'created_local':datetime.now().isoformat(),'source_records':len(catalog),'unique_checkpoints':len(seen),'scope':'DeepLabV3+ ResNet50 six-class per-run best snapshots'},indent=2))
print('ZIP complete',archive, len(catalog),'records',len(seen),'unique checkpoints',flush=True)
with zipfile.ZipFile(archive) as z:
 assert len(z.namelist())==len(set(z.namelist()))
 assert z.testzip() is None
 for digest,path in seen.items():
  h=hashlib.sha256()
  with z.open(path) as f:
   for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
  assert h.hexdigest()==digest
print('VERIFIED',archive.stat().st_size/1024**3,'GiB',flush=True)
