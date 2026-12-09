"""Measured 512px batch-1 CPU/CUDA pipeline with separately timed stages.

First verifies its single-tile mask against the existing website predictor.
It is not a large-image tiling benchmark. No training or manual-speed claims.
"""
import argparse
import csv
import json
from pathlib import Path
import platform
try:
    import resource
except ImportError:
    resource = None
import sys
import time

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from project_paths import configure_imports
configure_imports()
from carbon_calculation import calculate_scenario
from review_validation import write_csv


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-config',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    import torch
    import torch.nn.functional as F
    import inference
    torch.set_num_threads(args.threads)
    config=json.loads(args.model_config.read_text(encoding='utf-8-sig'))
    manifest=list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))[:3]
    args.out.mkdir(parents=True,exist_ok=False)
    def sync():
        if inference.DEVICE.type=='cuda':torch.cuda.synchronize()
    def timed(fn):
        sync();started=time.perf_counter();value=fn();sync();return value,time.perf_counter()-started
    rows=[];raw=[]
    for name,settings in config.items():
        inference.MODEL_CONFIG[name]['paths']=[Path(settings['path'])]
        model,load_seconds=timed(lambda:inference.load_model(name))
        def pipeline(row):
            rgb,decode=timed(lambda:np.asarray(Image.open(row['image']).convert('RGB')))
            if rgb.shape!=(512,512,3):raise ValueError('Benchmark restricted to original 512px images')
            tensor,preprocess=timed(lambda:inference._prepare_tensor(rgb,512,normalize=True))
            def forward():
                with torch.inference_mode():return model(pixel_values=tensor).logits if name=='segformer' else model(tensor)
            logits,forward_seconds=timed(forward)
            def postprocess():
                scaled=F.interpolate(logits,size=(512,512),mode='bilinear',align_corners=False) if logits.shape[-2:]!=(512,512) else logits
                return scaled.argmax(1)[0].cpu().numpy().astype(np.uint8)
            mask,postprocess_seconds=timed(postprocess)
            def statistics():
                counts=np.bincount(mask.ravel(),minlength=6)
                # This benchmark controls GSD=20cm and r=.4; no carbon measurement.
                return calculate_scenario(int(counts[2:6].sum()),20,.4)
            _,statistics_seconds=timed(statistics)
            return mask,dict(decode_seconds=decode,preprocess_seconds=preprocess,forward_seconds=forward_seconds,
                             postprocess_seconds=postprocess_seconds,statistics_scenario_seconds=statistics_seconds)
        mask,_=pipeline(manifest[0])
        rgb=np.asarray(Image.open(manifest[0]['image']).convert('RGB'))
        reference=inference.predict_with_model(rgb,name)
        if not np.array_equal(mask,reference):
            raise ValueError(f'{name}: staged benchmark differs from website single-tile predictor')
        for _ in range(2):pipeline(manifest[0])
        if inference.DEVICE.type=='cuda':torch.cuda.reset_peak_memory_stats()
        samples=[]
        for repeat in range(args.repeats):
            for row in manifest:
                sync();started=time.perf_counter();_,times=pipeline(row);sync();elapsed=time.perf_counter()-started
                samples.append(dict(model=name,repeat=repeat,image=row['image'],end_to_end_seconds=elapsed,**times))
        # Sequential batch processing with batch size one, not a fabricated vectorized batch.
        sync();started=time.perf_counter()
        for row in manifest:pipeline(row)
        sync();batch_seconds=time.perf_counter()-started
        average={key:float(np.mean([s[key] for s in samples])) for key in samples[0] if key.endswith('_seconds')}
        row=dict(model=name,version=settings['version'],device=str(inference.DEVICE),precision='FP32',batch_size=1,
                 torch_threads=args.threads,input_size='512x512 RGB',warmup=2,repeats=args.repeats,images_per_repeat=len(manifest),
                 model_load_seconds=load_seconds,**average,
                 sequential_batch_images=len(manifest),sequential_batch_seconds=batch_seconds,
                 images_per_second=1/average['end_to_end_seconds'],
                 assumed_20cm_image_footprint_m2_per_minute=512*512*.04*60/average['end_to_end_seconds'],
                 gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if inference.DEVICE.type=='cuda' else '',
                 process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else '',
                 single_tile_matches_website=True)
        rows.append(row);raw.extend(samples)
        print(name,row['images_per_second'],'images/s',flush=True)
    write_csv(args.out/'inference_benchmark.csv',rows)
    write_csv(args.out/'benchmark_raw_samples.csv',raw)
    (args.out/'environment.json').write_text(json.dumps(dict(platform=platform.platform(),python=sys.version,
        pytorch=torch.__version__,cuda=torch.cuda.is_available(),threads=args.threads,config=config,
        limitation='CPU if no CUDA; original-size512 batch1 only; assumed20cm footprint not deduplicated land area; I/O excludes writing preview PNGs',
        load_time='first load in this process; OS filesystem cache not forcibly cleared',
        ram='process-wide max RSS, not isolated per-model allocation'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
