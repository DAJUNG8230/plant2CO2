"""Read-only inventory for the actual project host, including dataset counts.

Does not deserialize weights, change data, or follow directory symlinks.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--hash-weights',action='store_true')
    args=parser.parse_args();root=args.root.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    counts={};rows=[]
    for directory,folders,files in os.walk(root,followlinks=False):
        folders[:]=[f for f in folders if f not in {'.git','.venv','venv','node_modules','__pycache__','final_review'}]
        for name in files:
            path=Path(directory)/name;ext=path.suffix.lower();counts[ext]=counts.get(ext,0)+1
            if ext not in {'.pth','.pt','.ckpt','.safetensors','.csv','.json','.jsonl','.log','.md','.py','.html','.js','.pdf','.pptx','.docx','.zip'}:continue
            digest=''
            if path.stat().st_size<10_000_000 or args.hash_weights and ext in {'.pth','.pt','.ckpt','.safetensors'}:
                h=hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
                digest=h.hexdigest()
            rows.append(dict(path=str(path),bytes=path.stat().st_size,type=ext,sha256=digest))
    with (args.out/'project_inventory.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,['path','bytes','type','sha256']);writer.writeheader();writer.writerows(rows)
    status=subprocess.run(['git','status','--short'],cwd=root,text=True,capture_output=True)
    env=dict(root=str(root),utc_time=datetime.now().astimezone().isoformat(),python=sys.version,platform=platform.platform(),
             cpu=platform.processor(),logical_cpus=os.cpu_count(),extension_counts=counts,
             git_status=status.stdout,git_error=status.stderr,nvidia_smi=shutil.which('nvidia-smi'))
    try:
        import torch
        env.update(torch=torch.__version__,cuda_available=torch.cuda.is_available(),cuda_runtime=torch.version.cuda,
                   gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
        if torch.cuda.is_available():env['gpu_free_total_bytes']=list(torch.cuda.mem_get_info())
    except ImportError:env['torch']='not installed'
    try:
        import psutil
        env['ram']=dict(psutil.virtual_memory()._asdict())
    except ImportError:env['ram']='psutil not installed'
    (args.out/'environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2))
    print(args.out)


if __name__=='__main__':main()
