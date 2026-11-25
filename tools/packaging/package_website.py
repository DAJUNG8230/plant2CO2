"""Package the current website and all selectable model versions."""
from pathlib import Path
import argparse
from datetime import datetime
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'project_paths.py').is_file())

def website_files():
    files={ROOT/name for name in ['project_paths.py','start_web.bat','README.md','models/catalog.json']}
    for name in ['web','models/deeplabv3plus/versions/training_stages',
                 'models/segformer/full_flair/SegFormer_B0_Full_FLAIR_Web_Integration']:
        files.update(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for name in ['models/deeplabv3plus/deployed','models/unet/deployed','models/pspnet/deployed']:
        files.update(p for p in (ROOT/name).iterdir() if p.suffix!='.zip')
    for row in json.loads((ROOT/'models/catalog.json').read_text(encoding='utf8')):
        if row['enabled']:
            files.update(ROOT/row[key] for key in ['path','config'] if row.get(key))
    return sorted(p for p in files if p.suffix not in ['.pyc','.log'])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='Only inspect the package contents')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    files=website_files()
    missing=[str(p) for p in files if not p.is_file()]
    if missing: raise FileNotFoundError('\n'.join(missing))
    print(f'{len(files)} files; {sum(p.stat().st_size for p in files)/1024**3:.2f} GiB uncompressed')
    if args.list: return
    output=args.output or ROOT/'releases'/('plant2CO2_website_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.zip')
    output.parent.mkdir(parents=True,exist_ok=True)
    manifest=[]
    with ZipFile(output,'x',ZIP_DEFLATED,compresslevel=3) as z:
        for p in files:
            relative=p.relative_to(ROOT).as_posix()
            digest=hashlib.sha256()
            with p.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
            z.write(p,'plant2CO2/'+relative)
            manifest.append({'path':relative,'bytes':p.stat().st_size,'sha256':digest.hexdigest()})
        z.writestr('plant2CO2/file_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    print(output)

if __name__=='__main__': main()
