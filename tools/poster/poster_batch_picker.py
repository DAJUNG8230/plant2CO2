#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plant2CO2: batch poster-example selector, using the project's existing inference.py.

Outputs only one disposable `current_batch` directory at a time; curated
examples live in `selected` and are never automatically deleted.
"""
from __future__ import annotations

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

import argparse
import csv
import hashlib
import html
import json
import os
import random
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = PROJECT_ROOT
DEFAULT_BASE = ROOT / 'runs/web/outputs' / 'poster_picker'
PALETTE = np.array([
    [154, 103, 64],   # Bare Soil
    [100, 116, 139],  # Other Non-Veg
    [132, 204, 22],   # Herbaceous
    [22, 163, 74],    # Shrub
    [21, 128, 61],    # Trees
    [234, 179, 8],    # Cultivated
], dtype=np.uint8)
NAMES = ['Bare Soil', 'Other Non-Veg', 'Herbaceous', 'Shrub', 'Trees', 'Cultivated']
VALID_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
MODELS = ('deeplabv3plus', 'unet', 'pspnet', 'segformer')


class TrainCompatibleDeepLab:
    """DeepLab RGB->[0,1] inference, consistent with training/deeplab/scripts/train.py load_pair.

    Uses 512px overlapping tiles at native resolution for larger poster images.
    """
    def __init__(self, checkpoint: Path, tile: int=512):
        import torch
        import torch.nn.functional as F
        import segmentation_models_pytorch as smp
        self.torch, self.F = torch, F
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if not checkpoint.is_file():
            raise FileNotFoundError(f'找不到 DeepLab 權重：{checkpoint}')
        try:
            ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
        except TypeError:
            ckpt = torch.load(checkpoint, map_location='cpu')
        if not isinstance(ckpt, dict):
            raise ValueError('Checkpoint 格式錯誤')
        state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
        if not isinstance(state, dict):
            raise ValueError('Checkpoint 沒有可用的 state_dict')
        encoder = str(ckpt.get('encoder', 'resnet50'))
        model = smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=6)
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()
        self.tile = tile
        print(f'DeepLab 模型已載入：{checkpoint} | device={self.device} | encoder={encoder}')

    def predict(self, rgb, unused_model=None):
        torch, F = self.torch, self.F
        height, width = rgb.shape[:2]
        tile = self.tile
        padded_h, padded_w = max(tile, height), max(tile, width)
        padded = np.pad(rgb, ((0,padded_h-height),(0,padded_w-width),(0,0)), mode='edge')
        stride = tile//2
        def positions(n):
            values = list(range(0, n-tile+1, stride))
            if values[-1] != n-tile: values.append(n-tile)
            return values
        ys, xs = positions(padded_h), positions(padded_w)
        # Keep the weighted mask lightweight (H,W,6) and consistent across seams.
        logits_sum = np.zeros((padded_h,padded_w,6), dtype=np.float32)
        weight_sum = np.zeros((padded_h,padded_w), dtype=np.float32)
        win = np.maximum(np.hanning(tile).astype(np.float32), 0.05)
        weight = np.outer(win,win)
        with torch.inference_mode():
            for y in ys:
                for x in xs:
                    crop = padded[y:y+tile,x:x+tile]
                    arr = np.ascontiguousarray(crop.transpose(2,0,1)).astype(np.float32) / 255.0
                    inp = torch.from_numpy(arr).unsqueeze(0).to(self.device)
                    if self.device.type == 'cuda':
                        with torch.amp.autocast('cuda'):
                            logits = self.model(inp)
                    else:
                        logits = self.model(inp)
                    if logits.shape[-2:] != (tile,tile):
                        logits = F.interpolate(logits, size=(tile,tile), mode='bilinear', align_corners=False)
                    out = logits[0].float().cpu().numpy().transpose(1,2,0)
                    logits_sum[y:y+tile,x:x+tile] += out*weight[:,:,None]
                    weight_sum[y:y+tile,x:x+tile] += weight
        return np.argmax(logits_sum[:height,:width]/weight_sum[:height,:width,None],axis=-1).astype(np.uint8)


def find_deeplab_checkpoint(explicit: str | None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    for path in [checkpoint_path(ROOT/'models'/'deeplabv3plus/deployed/deeplabv3plus_best.pth'),checkpoint_path(ROOT/'models'/'best_model.pth')]:
        if path.is_file():return path
    raise FileNotFoundError('找不到預設 DeepLab 權重；請用 --checkpoint 指定 .pth')


def load_rgb(path: Path) -> Image.Image:
    if path.suffix.lower() in {'.tif', '.tiff'}:
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError('讀取 GeoTIFF 需要 rasterio：pip install rasterio') from exc
        with rasterio.open(path) as src:
            if src.count < 3:
                raise ValueError(f'TIFF 不足 3 個 band：{path}')
            bands = src.read([1, 2, 3])
        if bands.dtype != np.uint8:
            raise ValueError(f'目前 TIFF 必須是 uint8 RGB：{path} ({bands.dtype})')
        return Image.fromarray(np.moveaxis(bands, 0, 2), 'RGB')
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def load_pairs(manifest: Path | None, image_dir: Path | None):
    if manifest is not None:
        if not manifest.is_file():
            raise FileNotFoundError(f'找不到驗證清單：{manifest}')
        with manifest.open('r', encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows or 'image' not in rows[0]:
            raise ValueError('Manifest 須包含 image 欄，mask 欄可選')
        pairs = []
        for row in rows:
            raw = (row.get('image') or '').strip()
            if not raw:
                continue
            p = Path(raw)
            if not p.is_absolute():
                p = manifest.parent / p
            raw_mask = (row.get('mask') or '').strip()
            m = Path(raw_mask) if raw_mask else None
            if m and not m.is_absolute():
                m = manifest.parent / m
            if p.is_file() and (m is None or m.is_file()):
                pairs.append({'image': str(p.resolve()), 'mask': str(m.resolve()) if m else None})
        if not pairs:
            raise ValueError('Manifest 中沒有可讀取的 image/GT 配對')
        return pairs, f'manifest:{manifest.resolve()}'
    if image_dir is not None:
        if not image_dir.is_dir():
            raise FileNotFoundError(f'找不到圖片資料夾：{image_dir}')
        pairs = [{'image': str(p.resolve()), 'mask': None} for p in sorted(image_dir.rglob('*'))
                 if p.is_file() and p.suffix.lower() in VALID_SUFFIXES]
        if not pairs:
            raise ValueError(f'資料夾內沒有圖片：{image_dir}')
        return pairs, f'folder:{image_dir.resolve()}'
    for p in [ROOT / 'data/manifests/flair_manifests_paper' / 'val.csv', ROOT / 'data/manifests/flair_manifests' / 'val.csv']:
        if p.is_file():
            return load_pairs(p, None)
    raise FileNotFoundError('找不到預設 val.csv。請使用 --manifest 或 --input 指定圖片來源')


def source_fingerprint(pairs, source_id, model):
    # Changing the set of candidate photos, or the model, restarts shuffle.
    payload = json.dumps([source_id, model, pairs], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def next_indices(pairs, source_id, model, output_base, n, seed):
    state_path = output_base / 'state.json'
    fingerprint = source_fingerprint(pairs, source_id, model)
    state = None
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding='utf-8'))
        except (ValueError, OSError):
            pass
    if (not isinstance(state, dict) or state.get('fingerprint') != fingerprint or
            not isinstance(state.get('order'), list) or len(state['order']) != len(pairs)):
        order = list(range(len(pairs)))
        random.Random(seed).shuffle(order)
        state = {'fingerprint': fingerprint, 'order': order, 'cursor': 0,
                 'model': model, 'source': source_id, 'round': 1}
    cursor = int(state.get('cursor', 0))
    if cursor >= len(pairs):
        order = list(range(len(pairs)))
        random.Random(seed + int(state.get('round', 1))).shuffle(order)
        state.update({'order': order, 'cursor': 0, 'round': int(state.get('round', 1)) + 1})
        cursor = 0
        print('已看完來源影像，開始下一輪隨機抽樣。')
    take = min(n, len(pairs) - cursor)
    indices = state['order'][cursor:cursor + take]
    state['cursor'] = cursor + take
    return indices, state


def mask_to_rgb(ids):
    if np.any((ids > 5) & (ids != 255)):
        raise ValueError('模型輸出超出 0～5 類')
    color = PALETTE[np.minimum(ids, 5)]
    color[ids == 255] = [0, 0, 0]
    return color


def metrics(gt_path, pred, shape):
    if not gt_path:
        return None, None
    with Image.open(gt_path) as im:
        gt = np.array(im)
    if gt.ndim != 2:
        return None, 'GT 不是單通道 class-ID mask，略過量化評分'
    if gt.shape != shape:
        gt = np.asarray(Image.fromarray(gt).resize((shape[1], shape[0]), Image.Resampling.NEAREST))
    valid = gt != 255
    if not np.isin(gt[valid], np.arange(6)).all():
        return None, 'GT 含非 0～5/255 類別，略過量化評分'
    if valid.sum() == 0:
        return None, 'GT 全部為 Ignore=255'
    gt = gt[valid].astype(np.int64)
    pr = pred[valid].astype(np.int64)
    cm = np.bincount(gt * 6 + pr, minlength=36).reshape(6, 6)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1) - tp
    iou = np.divide(tp, denom, out=np.full(6, np.nan), where=denom != 0)
    dice_denom = cm.sum(axis=0) + cm.sum(axis=1)
    dice = np.divide(2*tp, dice_denom, out=np.full(6, np.nan), where=dice_denom != 0)
    gt_veg = np.isin(gt, [2,3,4,5]); pred_veg = np.isin(pr,[2,3,4,5])
    veg_tp = np.logical_and(gt_veg, pred_veg).sum()
    veg_union = np.logical_or(gt_veg,pred_veg).sum()
    metrics_out = {'valid_pixels': int(valid.sum()), 'oa': round(float(tp.sum()/valid.sum()*100), 2),
                   'miou6': round(float(np.nanmean(iou)*100),2),
                   'miou_vegetation': round(float(np.nanmean(iou[2:])*100),2),
                   'macro_dice': round(float(np.nanmean(dice)*100),2),
                   'binary_veg_iou': round(float(100*veg_tp/veg_union),2) if veg_union else None,
                   'class_iou': [round(float(v*100), 2) if np.isfinite(v) else None for v in iou]}
    return metrics_out, None


def card_html(item):
    name = html.escape(item['source_name'])
    no = item['no']
    m = item.get('metrics')
    if m:
        info = (f"六類 mIoU {m['miou6']:.2f}%　植被 mIoU {m['miou_vegetation']:.2f}%　"
                f"OA {m['oa']:.2f}%　Binary IoU {m['binary_veg_iou']}%")
    else:
        info = '僅供人工目視選圖（無有效 GT 可量化評估）'
    warning = f"<small class='warn'>{html.escape(item['warning'])}</small>" if item.get('warning') else ''
    gt = f'<figure><img loading="lazy" src="{no}_gt.png"><figcaption>GT（參考）</figcaption></figure>' if item.get('has_gt') else ''
    return (f'<article><header><strong>#{no}　{name}</strong><span>{html.escape(info)}</span>{warning}</header>'
            f'<section class="imgs"><figure><a href="{no}_original.png"><img loading="lazy" src="{no}_original.png"></a><figcaption>Original</figcaption></figure>'
            f'<figure><a href="{no}_mask.png"><img loading="lazy" src="{no}_mask.png"></a><figcaption>Prediction Mask</figcaption></figure>'
            f'<figure><a href="{no}_overlay.png"><img loading="lazy" src="{no}_overlay.png"></a><figcaption>Overlay</figcaption></figure>{gt}</section>'
            f'<footer>要保留這組：<code>--keep {no}</code></footer></article>')


def write_gallery(folder, items, model):
    css = '''*{box-sizing:border-box}body{font-family:Arial,"Microsoft JhengHei",sans-serif;background:#f4f6f1;color:#1c2a22;margin:0;padding:26px;max-width:1560px;margin:auto}h1{font-size:26px}p{line-height:1.7}article{margin:20px 0;padding:16px 20px;background:#fff;border:1px solid #d5dfd3;border-radius:12px}header{display:flex;flex-direction:column;gap:8px;margin-bottom:12px;overflow-wrap:anywhere}header strong{font-size:20px}.imgs{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}figure{margin:0}figure img{width:100%;aspect-ratio:1;object-fit:contain;background:#f2f2f2;border:1px solid #e3e3e3}figcaption{text-align:center;font-size:14px;padding:5px}footer{margin-top:10px;color:#566b58}code{background:#eaf1e6;padding:4px 8px;border-radius:4px}.warn{color:#a04620}'''
    body = ''.join(card_html(item) for item in items)
    doc = f'''<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>plant2CO2 海報圖片挑選</title><style>{css}</style></head><body><h1>plant2CO2｜海報圖片挑選 · {html.escape(model)}</h1><p>每組包含原圖、預測 Mask 和 Overlay；若有有效 GT 也會一併顯示。選好後執行 <code>python tools/poster/poster_batch_picker.py --keep 003 007</code> 保存；下一次執行會替換本批暫存，但不刪除已保存組合。</p>{body}</body></html>'''
    (folder/'index.html').write_text(doc, encoding='utf-8')


def save_one(pair, no, folder, model, inference):
    path = Path(pair['image'])
    rgb = np.asarray(load_rgb(path), dtype=np.uint8)
    ids = np.asarray(inference.predict_with_model(rgb, model), dtype=np.uint8)
    if ids.shape != rgb.shape[:2]:
        raise ValueError(f'模型 Mask 尺寸不符：{ids.shape} / {rgb.shape}')
    mask_rgb = mask_to_rgb(ids)
    overlay = np.clip(rgb.astype(float)*.58 + mask_rgb.astype(float)*.42, 0,255).astype(np.uint8)
    Image.fromarray(rgb).save(folder/f'{no}_original.png')
    Image.fromarray(mask_rgb).save(folder/f'{no}_mask.png')
    Image.fromarray(overlay).save(folder/f'{no}_overlay.png')
    # Raw prediction pixel IDs are useful for precise export or later audits.
    Image.fromarray(ids).save(folder/f'{no}_mask_ids.png')
    m, warning = metrics(pair.get('mask'), ids, ids.shape)
    has_gt = False
    if pair.get('mask'):
        try:
            with Image.open(pair['mask']) as im:
                gt = np.asarray(im)
            if gt.ndim == 2:
                if gt.shape != ids.shape:
                    gt = np.asarray(Image.fromarray(gt).resize((ids.shape[1],ids.shape[0]), Image.Resampling.NEAREST))
                if np.isin(gt, [0,1,2,3,4,5,255]).all():
                    Image.fromarray(mask_to_rgb(gt.astype(np.uint8))).save(folder/f'{no}_gt.png')
                    has_gt=True
        except OSError as exc:
            warning = f'GT 讀取失敗：{exc}'
    return {'no': no, 'source_name': path.name, 'source_path': str(path),
            'gt_path': pair.get('mask'), 'model': model, 'has_gt': has_gt,
            'metrics': m, 'warning': warning}


def save_selected(base, ids):
    current = base / 'current_batch'
    if not current.is_dir() or not (current/'results.json').is_file():
        raise FileNotFoundError('尚無上一批輸出，請先執行批次推論')
    entries = json.loads((current/'results.json').read_text(encoding='utf-8'))
    index = {e['no']: e for e in entries}
    selected = base / 'selected'
    selected.mkdir(exist_ok=True, parents=True)
    for raw in ids:
        no = str(raw).zfill(3)
        if no not in index:
            print(f'找不到編號 {raw}，已略過')
            continue
        e = index[no]
        source_key = hashlib.sha256((e['source_path']+e['model']).encode('utf-8')).hexdigest()[:10]
        stem = f"{e['model']}_{Path(e['source_path']).stem}_{source_key}"
        dest = selected / stem
        dest.mkdir(exist_ok=True)
        for suffix in ('original.png','mask.png','overlay.png','mask_ids.png','gt.png'):
            src = current / f'{no}_{suffix}'
            if src.is_file():
                shutil.copy2(src, dest/suffix)
        (dest/'details.json').write_text(json.dumps(e, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'已永久保留：{dest}')
    print(f'保留資料夾：{selected}')


def run_batch(args):
    manifest = Path(args.manifest).expanduser() if args.manifest else None
    input_dir = Path(args.input).expanduser() if args.input else None
    pairs, source_id = load_pairs(manifest, input_dir)
    base = Path(args.output).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    checkpoint = find_deeplab_checkpoint(args.checkpoint) if args.model == 'deeplabv3plus' and args.pipeline == 'train' else None
    model_id = f'{args.model}:{args.pipeline}:{checkpoint}'
    indices, pending_state = next_indices(pairs, source_id, model_id, base, args.count, args.seed)
    if len(indices) < args.count:
        print(f'本輪剩 {len(indices)} 張未抽過的圖；下次會重新洗牌。')
    # Import after --keep has been handled: no GPU/PyTorch needed to save picks.
    sys.path.insert(0, str(ROOT))
    if args.model == 'deeplabv3plus' and args.pipeline == 'train':
        engine = TrainCompatibleDeepLab(checkpoint)
        inference = type('InferenceProxy', (), {'predict_with_model': staticmethod(engine.predict)})()
    else:
        import inference
        # Refuse to clear anything before checking the requested model loads.
        inference.load_model(args.model)
    staging = base / '_batch_building'
    if staging.is_dir():
        shutil.rmtree(staging)
    staging.mkdir()
    items=[]
    failures=[]
    try:
        for i, idx in enumerate(indices, 1):
            no=f'{i:03d}'
            pair=pairs[idx]
            print(f'[{i}/{len(indices)}] {Path(pair["image"]).name}', flush=True)
            try:
                entry=save_one(pair, no, staging, args.model, inference)
                items.append(entry)
            except Exception as exc:
                failures.append({'source_path':pair['image'],'error':str(exc)})
                print(f'  失敗：{exc}')
        if not items:
            raise RuntimeError('這批圖片全部推論失敗；上一批仍被保留')
        (staging/'results.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf-8')
        (staging/'errors.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2),encoding='utf-8')
        write_gallery(staging, items, args.model)
        # Only this dedicated, tool-owned directory can be replaced.
        current=base/'current_batch'
        if current.exists():
            if not current.is_dir() or current.is_symlink():
                raise RuntimeError('current_batch 並非一般資料夾，為保護資料已拒絕覆蓋')
            shutil.rmtree(current)
        staging.rename(current)
        (base/'state.json').write_text(json.dumps(pending_state,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'\n已完成：{len(items)} 張；失敗 {len(failures)} 張')
        print(f'挑選頁面：{current / "index.html"}')
        print(f'保留指定圖片：python tools/poster/poster_batch_picker.py --keep 003 007')
        print('下一次使用相同指令會抽取下一批，並清除本次 current_batch；selected 永不自動清除。')
        if args.open:
            os.startfile(str(current/'index.html')) if sys.platform=='win32' else None
    except Exception:
        # On failure the last good `current_batch` is not deleted.
        raise


def parse_args():
    p=argparse.ArgumentParser(description='plant2CO2 海報示例圖片批次挑選工具')
    source=p.add_mutually_exclusive_group()
    source.add_argument('--manifest',help='FLAIR val.csv（image,mask 欄位）')
    source.add_argument('--input',help='自訂照片資料夾（可包含子資料夾）')
    p.add_argument('--model',choices=MODELS,default='deeplabv3plus',help='現有網站模型')
    p.add_argument('--count',type=int,default=12,help='每批圖片數量，預設12張')
    p.add_argument('--seed',type=int,default=8230,help='抽樣亂數種子')
    p.add_argument('--pipeline',choices=('train','website'),default='train',help='DeepLab 預設 train：RGB/255；website：沿用網站推論流程')
    p.add_argument('--checkpoint',help='使用特定 DeepLab .pth 權重；只有 --pipeline train 時生效')
    p.add_argument('--output',default=str(DEFAULT_BASE),help='此工具專用的輸出根目錄')
    p.add_argument('--keep',nargs='+',help='保存上一批的指定編號，如 --keep 003 007')
    p.add_argument('--open',action='store_true',help='完成後在 Windows 開啟 HTML 選圖頁')
    args=p.parse_args()
    if not args.keep and not 1 <= args.count <= 100:
        p.error('--count 須介於 1 到 100')
    return args


def main():
    args=parse_args()
    if args.keep:
        save_selected(Path(args.output).expanduser().resolve(),args.keep)
    else:
        run_batch(args)


if __name__ == '__main__':
    main()
