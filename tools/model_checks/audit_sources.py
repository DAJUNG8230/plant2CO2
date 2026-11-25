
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
from zipfile import ZipFile
import torch,json,csv,hashlib,io
root=Path.home()/'OneDrive/桌面/plant2CO2'
files=list((root/'models/deeplabv3plus').rglob('*.pth'))+[checkpoint_path(root/'models/segformer/full_flair/SegFormer_B0_Full_FLAIR_Web_Integration/model/best.pt'),checkpoint_path(root/'models/segformer/full_v3/original_deployment/segformer_best_v3.pth')]
for p in files:
 try:
  d=torch.load(p,map_location='cpu',weights_only=False)
  scalar={k:v for k,v in d.items() if isinstance(v,(str,float,int,bool))}
  states=[(k,len(v)) for k,v in d.items() if isinstance(v,dict)]
  hist=run_directory(p)/'history.csv'
  print(str(p.relative_to(root)),json.dumps(scalar,ensure_ascii=False),states[:6], 'history_rows='+str(sum(1 for _ in hist.open())-1) if hist.exists() else '')
  if 'history' in d: print('EMBEDDED HISTORY',type(d['history']).__name__,str(d['history'])[:300])
 except Exception as e:print('ERROR',p.name,str(e))
for n in ['Unet_Comparison.zip','best_unet_resnet50_v5_lovasz_experiment.zip','best_miou.zip']:
 with ZipFile(Path.home()/'Downloads'/n) as z:
  print('ARCHIVE',n,[(f.filename,f.file_size) for f in z.infolist()][:5])
  for f in z.infolist():
   if f.filename.endswith('.pth'):
    d=torch.load(io.BytesIO(z.read(f)),map_location='cpu',weights_only=False)
    print('META',{k:v for k,v in d.items() if isinstance(v,(str,float,int,bool))},'statekeys',list(d)[:4]);del d
