"""離線 SegFormer-B0 FP32 推論；重用正式 Test 的視窗重組程式。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
import torch
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from official_runtime.sliding_window import ImageKey, ImageSpec, SlidingWindowMerger
from official_runtime.tiling import generate_tile_coordinates

PACKAGE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


class SegFormerPredictor:
    """每個程序載入一次，predict() 可接檔案路徑、PIL.Image 或圖片串流。

    同一實例以鎖序列化推論。不同程序各有模型及GPU記憶體副本。
    不下載預訓練權重，不載入 optimizer，不執行訓練。
    """

    def __init__(self, device='cpu', checkpoint=None, *, package_dir=PACKAGE,
                 batch_size=4, max_pixels=20_000_000):
        self.package_dir = Path(package_dir).resolve()
        self.config = read_json(self.package_dir / 'config.json')
        self.labels = read_json(self.package_dir / 'labels.json')['classes']
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('device 必須為 cpu、cuda 或 cuda:N')
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA不可用，請改用device="cpu"或安裝相容的CUDA版PyTorch')
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size 必須為正整數')
        if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels < 1:
            raise ValueError('max_pixels 必須為正整數')
        self.batch_size, self.max_pixels = batch_size, max_pixels
        self._lock = threading.Lock()
        self.checkpoint_path = Path(checkpoint) if checkpoint else self.package_dir / self.config['default_checkpoint']
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = self.package_dir / self.checkpoint_path
        hashes = self.config['checkpoint_sha256']
        actual = sha256(self.checkpoint_path)
        if actual not in hashes.values():
            raise ValueError('權重SHA256不屬於本交付包已驗證版本')
        payload = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
        if (payload.get('run_id') != self.config['identity']['run_id']
                or payload.get('epoch') != self.config['identity']['epoch']
                or payload.get('best_mIoU') != self.config['identity']['validation_combined_miou']):
            raise ValueError('權重身分不符指定Epoch 26模型')
        state = payload['model']
        hf = SegformerConfig.from_dict(self.config['huggingface_config'])
        if (hf.num_labels != 6 or hf.num_channels != 3
                or hf.hidden_sizes != [32, 64, 160, 256]
                or hf.depths != [2, 2, 2, 2] or hf.decoder_hidden_size != 256
                or tuple(state['decode_head.classifier.weight'].shape) != (6, 256, 1, 1)):
            raise ValueError('必須為RGB六類SegFormer-B0')
        self.model = SegformerForSemanticSegmentation(hf)
        self.model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
            raise ValueError('權重包含非有限值')
        del payload, state
        # Same process-wide backend flags as the formal Test checkpoint.
        flags = self.config['runtime_flags']
        torch.use_deterministic_algorithms(flags['deterministic_algorithms'])
        torch.backends.cudnn.deterministic = flags['cudnn_deterministic']
        torch.backends.cudnn.benchmark = flags['cudnn_benchmark']
        torch.backends.cuda.matmul.allow_tf32 = flags['matmul_allow_tf32']
        torch.backends.cudnn.allow_tf32 = flags['cudnn_allow_tf32']
        self.model.to(device=self.device, dtype=torch.float32).eval()
        norm = self.config['preprocessing']['normalization']
        self.mean = torch.tensor(norm['mean'], dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(norm['std'], dtype=torch.float32)[:, None, None]
        self.colors = np.array([r['color_rgb'] for r in self.labels], dtype=np.uint8)

    def _read_rgb(self, image):
        if isinstance(image, Image.Image):
            original = image
            close = False
        else:
            original = Image.open(image)
            close = True
        try:
            if original.format not in (None, 'JPEG', 'PNG'):
                raise ValueError('只支援JPG／PNG圖片')
            w, h = original.size
            if w * h > self.max_pixels:
                raise ValueError(f'圖片超過max_pixels={self.max_pixels}，請確認記憶體後調整上限')
            # Match formal Dataset: convert RGB, do not apply EXIF transpose/resize.
            return np.array(original.convert('RGB'), dtype=np.uint8)
        finally:
            if close:
                original.close()

    @torch.inference_mode()
    def _predict_mask(self, rgb):
        h, w = rgb.shape[:2]
        ph, pw = max(h, 512), max(w, 512)
        padded = np.pad(rgb, ((0, ph-h), (0, pw-w), (0, 0)), constant_values=0)
        boxes = generate_tile_coordinates(h, w, tile_size=512, stride=256)
        # Internal key satisfies the unmodified formal merger's metadata contract;
        # it is NOT a claim that uploaded website images belong to Our_Data/Test.
        key = ImageKey('test', 'Our_Data', 'website_input')
        merger = SlidingWindowMerger([ImageSpec(key, (h, w), tuple(boxes))])
        completed = []
        for start in range(0, len(boxes), self.batch_size):
            batch_boxes = boxes[start:start+self.batch_size]
            tensors, regions, valid_sizes = [], [], []
            for y, x, y2, x2 in batch_boxes:
                tile = torch.from_numpy(np.ascontiguousarray(padded[y:y2, x:x2].transpose(2, 0, 1)))
                tensors.append((tile.to(torch.float32).div(255.0) - self.mean) / self.std)
                vh, vw = min(y2, h)-y, min(x2, w)-x
                region = torch.zeros((512, 512), dtype=torch.bool)
                region[:vh, :vw] = True
                regions.append(region)
                valid_sizes.append((vh, vw))
            n = len(batch_boxes)
            metadata = {
                'source': [key.source]*n, 'image_id': [key.image_id]*n,
                'original_size': torch.tensor([(h, w)]*n),
                'padded_size': torch.tensor([(ph, pw)]*n),
                'padding': torch.tensor([(0, 0, ph-h, pw-w)]*n),
                'tile_coords': torch.tensor(batch_boxes),
                'valid_size': torch.tensor(valid_sizes),
                'valid_region': torch.stack(regions),
            }
            # Formal evaluation precision: FP32, no autocast, no gradient graph.
            with torch.autocast(device_type=self.device.type, enabled=False):
                output = self.model(pixel_values=torch.stack(tensors).to(self.device))
            completed.extend(merger.add_batch(output.logits, metadata, split='test'))
            del output
        merger.finish()
        if len(completed) != 1:
            raise RuntimeError('原圖重組結果數量錯誤')
        return completed[0].prediction.numpy().astype(np.uint8)

    def predict(self, image, output_dir=None):
        """回傳mask:uint8[H,W]、overlay:uint8[H,W,3]及可JSON序列化stats。

        output_dir若提供，寫入mask.png、overlay.png、stats.json；請為每次請求
        提供獨立資料夾。比例以整張輸入圖片為分母，並非GT有效區域評估指標。
        """
        rgb = self._read_rgb(image)
        with self._lock:
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            mask = self._predict_mask(rgb)
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            inference_seconds = time.perf_counter() - started
        h, w = mask.shape
        counts = np.bincount(mask.ravel(), minlength=6)
        colored = self.colors[mask]
        overlay = (.58*rgb.astype(np.float32) + .42*colored.astype(np.float32)).astype(np.uint8)
        vegetation_ids = [r['id'] for r in self.labels if r['is_vegetation']]
        vegetation_count = int(counts[vegetation_ids].sum())
        total = h*w
        stats = {
            'inference_seconds': inference_seconds,
            'timing_scope': 'normalization, tiling, transfers, model forward, CPU logit merging and argmax; excludes image decoding, colorization, stats, saving and lock wait',
            'width': w, 'height': h, 'total_pixels': total,
            'denominator': 'all_input_image_pixels',
            'classes': [dict(r, pixel_count=int(counts[r['id']]),
                             ratio=float(counts[r['id']]/total),
                             percentage=float(counts[r['id']]/total*100)) for r in self.labels],
            'vegetation_class_ids': vegetation_ids,
            'vegetation_pixels': vegetation_count,
            'vegetation_ratio': vegetation_count/total,
            'vegetation_percentage': vegetation_count/total*100,
            'evaluated_against_ground_truth': False,
            'area_m2': None, 'carbon_estimate': None,
        }
        paths = {}
        if output_dir is not None:
            folder = Path(output_dir)
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(folder/'mask.png')
            Image.fromarray(colored).save(folder/'colored_mask.png')
            Image.fromarray(overlay).save(folder/'overlay.png')
            (folder/'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
            paths = {k: str(folder/v) for k, v in [('mask','mask.png'),('colored_mask','colored_mask.png'),('overlay','overlay.png'),('stats','stats.json')]}
        return {'mask': mask, 'class_id_mask': mask, 'colored_mask': colored,
                'overlay': overlay, 'stats': stats, 'paths': paths,
                'class_pixel_counts': {r['id']: int(counts[r['id']]) for r in self.labels},
                'class_percentages': {r['id']: float(counts[r['id']]/total*100) for r in self.labels},
                'inference_seconds': inference_seconds}


def load_model(checkpoint_path=None, device='cpu', **kwargs):
    """供Flask等Python後端於啟動時呼叫一次。"""
    return SegFormerPredictor(device=device, checkpoint=checkpoint_path, **kwargs)


def predict_image(predictor, image, output_dir=None):
    return predictor.predict(image, output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser(description='SegFormer-B0六類語意分割')
    parser.add_argument('--image', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--checkpoint')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--cpu-threads', type=int, default=1)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error('--cpu-threads 必須為正整數')
    torch.set_num_threads(args.cpu_threads)
    predictor = load_model(checkpoint_path=args.checkpoint, device=args.device, batch_size=args.batch_size)
    result = predictor.predict(args.image, args.output_dir)
    print(json.dumps({'paths': result['paths'], 'stats': result['stats']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
