from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryFile
import torch,io,json,shutil
from safetensors.torch import load as safe_load
out=[]
def inspect(z,prefix):
 for f in z.infolist():
  if not f.filename.endswith(('.pth','.pt','.safetensors')):continue
  raw=z.read(f)
  try:
   d=safe_load(raw) if f.filename.endswith('.safetensors') else torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
   state=d.get('model_state_dict',d.get('model',d.get('state_dict',d)))
   meta={k:v for k,v in d.items() if isinstance(v,(str,int,float,bool))}
   structured={k:str(v)[:140] for k,v in d.items() if isinstance(v,(list,dict)) and k not in ['model_state_dict','model','state_dict','optimizer_state_dict','optimizer','scheduler','scheduler_state_dict']}
   heads={k:list(v.shape) for k,v in state.items() if isinstance(v,torch.Tensor) and any(s in k for s in ['segmentation_head.0.weight','decode_head.classifier.weight','outc.conv.weight','final_conv.weight'])}
   r={'file':prefix+'!'+f.filename,'metadata':meta,'other_metadata':structured,'head_shapes':heads}
  except Exception as e:r={'file':prefix+'!'+f.filename,'safe_load_error':str(e)[:180]}
  out.append(r);print(json.dumps(r,ensure_ascii=False),flush=True)
for n in ['PSPNet-20261114T054640Z-1-001.zip','SegFormer-B0-20261114T054520Z-1-001.zip','U-Net-20261114T053935Z-1-001.zip']:
 with ZipFile(Path.home()/'Downloads'/n) as z:
  inspect(z,n)
  for f in z.infolist():
   if not f.filename.endswith('.zip'):continue
   with TemporaryFile() as temp:
    with z.open(f) as src:shutil.copyfileobj(src,temp)
    temp.seek(0)
    with ZipFile(temp) as inner:inspect(inner,n+'!'+f.filename)
Path(__file__).with_name('checkpoint_metadata.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
