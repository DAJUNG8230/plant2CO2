"""Load one historical checkpoint without modifying the primary model cache."""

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
import hashlib
import json
from pathlib import Path
import sys

import torch
import inference
from model_versions import BASE, get_version

torch.set_num_threads(2)
model_name, version, job, image_path, gsd, coefficient = sys.argv[1:]
row = get_version(model_name, version)
path = BASE / row['path']
digest = hashlib.sha256()
with path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
if digest.hexdigest() != row['sha256']:
    raise ValueError('權重校驗不符')
if row['format'] in ('segformer_official', 'segformer_v3'):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    config = json.loads((BASE / row['config']).read_text(encoding='utf-8-sig'))
    payload = torch.load(path, map_location='cpu', weights_only=True)
    model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(config.get('huggingface_config', config)))
    state = payload['model'] if row['format'] == 'segformer_official' else payload
    model.load_state_dict(state, strict=True)
    model.to(inference.DEVICE).eval()
    inference._MODELS[model_name] = model
    inference._PROCESSORS[model_name] = None
    inference._MODEL_META[model_name] = {
        'encoder':'MiT-B0', 'num_classes':6, 'image_size':512,
        'best_miou':float(payload['best_mIoU']) if 'best_mIoU' in payload else None,
        'epoch':row.get('epoch', payload.get('epoch', 10)),
        'checkpoint_path':str(path), 'checkpoint_sha256':row['sha256'],
        'id2label':{int(k):v for k,v in model.config.id2label.items()}}
    # Keep the existing loader's cache identity consistent with the selected path.
    inference.MODEL_CONFIG[model_name]['paths'] = [path]
    inference._MODEL_MTIMES[model_name] = (str(path.resolve()), inference._path_mtime(path))
elif row['format'] == 'unet_full_checkpoint':
    import numpy as np
    allowed = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype('int64'))]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(path, map_location='cpu', weights_only=True)
    model = inference._build_smp_model('unet', 'resnet50', 6)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    model.to(inference.DEVICE).eval()
    inference.MODEL_CONFIG[model_name]['paths'] = [path]
    inference._MODELS[model_name] = model
    inference._MODEL_MTIMES[model_name] = (str(path.resolve()), inference._path_mtime(path))
    inference._MODEL_META[model_name] = {
        'encoder':'resnet50', 'num_classes':6, 'image_size':512,
        'best_miou':float(payload['best_val_miou']), 'epoch':int(payload['epoch']),
        'checkpoint_path':str(path), 'checkpoint_sha256':row['sha256'],
        'id2label':dict(enumerate(inference.CLASS_NAMES))}
else:
    inference.MODEL_CONFIG[model_name]['paths'] = [path]
if row['format'] == 'pspnet_raw_resize':
    import numpy as np
    import torch.nn.functional as F
    model = inference.load_model('pspnet')
    inference._MODEL_META['pspnet']['preprocessing'] = 'RGB/255 resize ' + str(row['input_size'])

    def predict_raw_pspnet(rgb):
        tensor = inference._prepare_tensor(rgb, row['input_size'], normalize=False)
        with torch.inference_mode():
            logits = model(tensor)
            logits = F.interpolate(logits, size=rgb.shape[:2], mode='bilinear', align_corners=False)
        return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)

    inference._predict_pspnet = predict_raw_pspnet
if row['format'] == 'segformer_v3':
    import numpy as np
    from PIL import Image
    import torch.nn.functional as F

    def predict_v3(rgb):
        height, width = rgb.shape[:2]
        scale = min(512 / width, 512 / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        left, top = (512-resized_width)//2, (512-resized_height)//2
        frame = Image.new('RGB', (512,512), (0,0,0))
        frame.paste(Image.fromarray(rgb).resize((resized_width,resized_height),Image.Resampling.BILINEAR), (left,top))
        tensor = inference._prepare_tensor(np.asarray(frame), 512, normalize=True)
        with torch.inference_mode():
            logits = model(pixel_values=tensor).logits
            logits = F.interpolate(logits,size=(512,512),mode='bilinear',align_corners=False)
            logits = logits[:,:,top:top+resized_height,left:left+resized_width]
            logits = F.interpolate(logits,size=(height,width),mode='bilinear',align_corners=False)
        return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)

    inference._predict_segformer = predict_v3
if row['format'] in ('native_unet4', 'native_pspnet7'):
    import numpy as np
    import torch.nn.functional as F
    native_psp = row['format'] == 'native_pspnet7'
    model = inference._build_smp_model(model_name, 'resnet50' if native_psp else 'resnet34', row['num_classes'])
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    model.to(inference.DEVICE).eval()
    inference.NUM_CLASSES = row['num_classes']
    inference.CLASS_NAMES = row['class_names']
    inference.VEGETATION_CLASS_IDS = [2,3,4,5,6] if native_psp else [1,3]
    inference.CLASS_COLORS = np.array([[185,140,85],[100,100,220],[65,160,90],[230,170,50],[30,100,60],[120,200,60],[220,90,120]], dtype=np.uint8) if native_psp else np.array([[100,116,139],[21,128,61],[154,103,64],[132,204,22]], dtype=np.uint8)
    inference._MODEL_META[model_name] = {'encoder':'resnet50' if native_psp else 'resnet34', 'id2label':dict(enumerate(row['class_names']))}
    def predict_native(rgb, selected_model):
        tensor = inference._prepare_tensor(rgb, row.get('input_size',512), normalize=not native_psp)
        with torch.inference_mode():
            logits = F.interpolate(model(tensor), size=rgb.shape[:2], mode='bilinear', align_corners=False)
        return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    inference.predict_with_model = predict_native
if row['format'] == 'native_aa_unet':
    import numpy as np
    from PIL import Image
    import torchvision.transforms.functional as TF
    from native_aa_unet import UNet
    model = UNet(in_channels=3, num_classes=6)
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in state.items()}, strict=True)
    model.to(inference.DEVICE).eval()
    inference.NUM_CLASSES = 6
    inference.CLASS_NAMES = row['class_names']
    inference.VEGETATION_CLASS_IDS = [1,2]
    inference.CLASS_COLORS = np.array([[0,0,0],[34,139,34],[124,252,0],[30,144,255],[128,128,128],[165,42,42]], dtype=np.uint8)
    inference._MODEL_META[model_name] = {'encoder':'AA handwritten UNet', 'id2label':dict(enumerate(row['class_names']))}
    def predict_aa(rgb, selected_model):
        tensor = TF.normalize(TF.resize(TF.to_tensor(rgb),[512,512]),[.485,.456,.406],[.229,.224,.225])
        with torch.inference_mode():
            mask = model(tensor.unsqueeze(0).to(inference.DEVICE)).argmax(1)[0].cpu().numpy().astype(np.uint8)
        return np.asarray(Image.fromarray(mask).resize((rgb.shape[1],rgb.shape[0]),Image.Resampling.NEAREST))
    inference.predict_with_model = predict_aa
result = inference.analyze_image(Path(image_path), BASE / 'runs/web/outputs', job, float(gsd), float(coefficient), model_name)
result.update(checkpoint_filename=path.name, version_id=version, version_label=row['label'])
(BASE / 'runs/web/outputs' / f'{job}_version_result.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
