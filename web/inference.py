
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
import io
import json
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from carbon_calculation import calculate_scenario
from checkpoint_files import checkpoint_complete

BASE_DIR = PROJECT_ROOT
MODELS_DIR = BASE_DIR / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Bare Soil",
    "Other Non-Veg",
    "Herbaceous",
    "Shrub",
    "Trees",
    "Cultivated",
]
NUM_CLASSES = 6
VEGETATION_CLASS_IDS = [2, 3, 4, 5]

INFERENCE_TILE_SIZE = 512
TILE_OVERLAP_RATIO = 0.50

CLASS_COLORS = np.array(
    [
        [154, 103, 64],   # Bare Soil
        [100, 116, 139],  # Other Non-Veg
        [132, 204, 22],   # Herbaceous
        [22, 163, 74],    # Shrub
        [21, 128, 61],    # Trees
        [234, 179, 8],    # Cultivated
    ],
    dtype=np.uint8,
)

MODEL_CONFIG = {
    "deeplabv3plus": {
        "display_name": "DeepLabV3+",
        "default_encoder": "resnet50",
        "paths": [
            MODELS_DIR / 'deeplabv3plus/deployed/deeplabv3plus_best.pth',
            MODELS_DIR / "best_model.pth",
        ],
    },
    "unet": {
        "display_name": "U-Net",
        "default_encoder": "resnet50",
        "paths": [
            MODELS_DIR / 'unet/deployed/BEST_THIS_RUN_unet_resnet50_stage4_finetune50.pth',
            MODELS_DIR / '../archive/source_packages/BEST_THIS_RUN_unet_resnet50_stage4_finetune50.zip',
            MODELS_DIR / 'unet/versions/legacy/unet_best.pth',
        ],
    },
    "pspnet": {
        "display_name": "PSPNet",
        "default_encoder": "resnet50",
        "paths": [MODELS_DIR / 'pspnet/deployed/best_pnet.pth'],
    },
    "segformer": {
        "display_name": "SegFormer",
        "default_encoder": "MiT",
        "paths": [
            MODELS_DIR / 'segformer/full_flair/SegFormer_B0_Full_FLAIR_Web_Integration',
            MODELS_DIR / '../archive/source_packages/SegFormer_B0_Full_FLAIR_Web_Integration.zip',
            MODELS_DIR / "best_model_segformer",
            MODELS_DIR / "segformer_best",
            MODELS_DIR / 'segformer/legacy/segformer_best.pth',
        ],
    },
}

_MODELS = {}
_PROCESSORS = {}
_MODEL_META = {}
_MODEL_MTIMES = {}


def _get_model_path(model_name):
    for path in MODEL_CONFIG[model_name]["paths"]:
        if checkpoint_complete(path, model_name):
            return path
    return None


def _path_mtime(path):
    if path.is_file():
        return path.stat().st_mtime
    mtimes = [path.stat().st_mtime]
    for child in path.rglob("*"):
        if child.is_file():
            mtimes.append(child.stat().st_mtime)
    return max(mtimes)


def _load_checkpoint(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def _load_stage4_unet(path):
    member = 'BEST_THIS_RUN_unet_resnet50_stage4_finetune50.pth'
    expected = "ff26cad1c30a5c3571d6e0de3cdb8c30205e2bdbbac361c408848b9fa8a39d3a"
    from contextlib import nullcontext
    source = ZipFile(path) if path.suffix.lower() == ".zip" else nullcontext(None)
    with source as archive, TemporaryFile() as checkpoint_file:
        size = archive.getinfo(member).file_size if archive else path.stat().st_size
        if size != 390818787:
            raise ValueError("U-Net Stage 4 權重大小不符")
        digest = hashlib.sha256()
        with (archive.open(member) if archive else path.open("rb")) as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                checkpoint_file.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("U-Net Stage 4 權重 SHA-256 不符")
        checkpoint_file.seek(0)
        # This exact training checkpoint contains a NumPy confusion matrix.
        # Only deserialize after verifying the complete, pinned byte stream.
        payload = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    return {
        "model_state_dict": payload["model_state_dict"],
        "encoder": "resnet50",
        "class_names": [row["class"] for row in payload["class_metrics"]],
        "best_miou": payload["best_val_miou"],
        "epoch": payload["epoch"],
        "checkpoint_sha256": expected,
    }


def _build_smp_model(model_name, encoder, num_classes):
    if model_name == "deeplabv3plus":
        return smp.DeepLabV3Plus(
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        )
    if model_name == "unet":
        return smp.Unet(
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        )
    if model_name == "pspnet":
        return smp.PSPNet(
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        )
    raise ValueError(f"未知 SMP 模型：{model_name}")


def _load_segformer(model_path):
    try:
        from transformers import (
            SegformerForSemanticSegmentation,
            SegformerImageProcessor,
        )
    except ImportError as exc:
        raise ImportError(
            "SegFormer 需要 transformers，請執行 "
            "python -m pip install -r requirements.txt"
        ) from exc

    if model_path.suffix.lower() == ".zip" or (model_path / "model/best.pt").is_file():
        from transformers import SegformerConfig

        prefix = "SegFormer_B0_Full_FLAIR_Web_Integration/"
        if model_path.is_dir():
            config = json.loads((model_path / "config.json").read_text(encoding="utf-8-sig"))
            raw = (model_path / "model/best.pt").read_bytes()
        else:
            with ZipFile(model_path) as archive:
                config = json.loads(archive.read(prefix + "config.json"))
                raw = archive.read(prefix + "model/best.pt")
        checksum = hashlib.sha256(raw).hexdigest()
        if checksum != "e273251ac35426bd2bd5b5bc3da0b46c0237752cdfba2db04b5a7736598c4e25":
            raise ValueError("SegFormer Full FLAIR 權重校驗失敗")
        checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(config["huggingface_config"]))
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(DEVICE).eval()
        _MODEL_META["segformer"] = {
            "encoder": "MiT-B0", "num_classes": NUM_CLASSES, "image_size": 512,
            "epoch": checkpoint["epoch"], "best_miou": float(checkpoint["best_mIoU"]),
            "checkpoint_path": str(model_path), "checkpoint_sha256": checksum,
            "preprocessing": "Full FLAIR RGB / 512 px windows / 256 px stride",
            "id2label": {int(i): name for i, name in model.config.id2label.items()},
        }
        _PROCESSORS["segformer"] = None
        return model

    if not model_path.is_dir():
        raise ValueError(
            "SegFormer 請使用 Hugging Face save_pretrained() 資料夾格式"
        )

    required = [
        model_path / "config.json",
        model_path / "preprocessor_config.json",
    ]
    if not all(p.exists() for p in required):
        raise FileNotFoundError(
            "SegFormer 資料夾缺少 config.json 或 preprocessor_config.json"
        )

    has_weights = (
        (model_path / "model.safetensors").exists()
        or (model_path / "pytorch_model.bin").exists()
    )
    if not has_weights:
        raise FileNotFoundError(
            "SegFormer 資料夾找不到 model.safetensors 或 pytorch_model.bin"
        )

    processor = SegformerImageProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    model = SegformerForSemanticSegmentation.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    if int(model.config.num_labels) != NUM_CLASSES:
        raise ValueError(
            f"SegFormer 必須是 {NUM_CLASSES} 類，"
            f"目前 config.json num_labels={model.config.num_labels}"
        )

    model.to(DEVICE)
    model.eval()

    raw_id2label = dict(model.config.id2label or {})
    id2label = {
        int(k): str(v)
        for k, v in raw_id2label.items()
    }
    if len(id2label) != NUM_CLASSES:
        id2label = {i: name for i, name in enumerate(CLASS_NAMES)}

    _PROCESSORS["segformer"] = processor
    _MODEL_META["segformer"] = {
        "encoder": getattr(model.config, "model_type", "segformer"),
        "num_classes": NUM_CLASSES,
        "image_size": None,
        "best_miou": None,
        "checkpoint_path": str(model_path),
        "id2label": id2label,
    }
    return model


def _infer_resnet_encoder_from_state_dict(state_dict, fallback):
    keys = set(state_dict.keys())

    # ResNet50/101/152 use Bottleneck blocks and therefore contain conv3.
    has_bottleneck = any(
        key.startswith("encoder.layer1.")
        and ".conv3.weight" in key
        for key in keys
    )

    if not has_bottleneck:
        return "resnet34" if fallback.startswith("resnet") else fallback

    def max_block_index(layer_name):
        prefix = f"encoder.{layer_name}."
        indexes = []
        for key in keys:
            if key.startswith(prefix):
                rest = key[len(prefix):]
                block = rest.split(".", 1)[0]
                if block.isdigit():
                    indexes.append(int(block))
        return max(indexes) if indexes else -1

    layer3_max = max_block_index("layer3")

    # layer3 blocks: ResNet50=6 (0..5), ResNet101=23 (0..22),
    # ResNet152=36 (0..35).
    if layer3_max >= 35:
        return "resnet152"
    if layer3_max >= 22:
        return "resnet101"
    return "resnet50"


def load_model(model_name):
    if model_name not in MODEL_CONFIG:
        raise ValueError(f"未知模型：{model_name}")

    model_path = _get_model_path(model_name)
    if model_path is None:
        raise FileNotFoundError(f"找不到 {model_name} 模型權重")

    mtime = (str(model_path.resolve()), _path_mtime(model_path))
    if model_name in _MODELS and _MODEL_MTIMES.get(model_name) == mtime:
        return _MODELS[model_name]

    if model_name == "segformer":
        model = _load_segformer(model_path)
        _MODELS[model_name] = model
        _MODEL_MTIMES[model_name] = mtime
        return model

    stage4_unet = model_name == "unet" and (model_path.suffix.lower() == ".zip" or model_path.name == 'BEST_THIS_RUN_unet_resnet50_stage4_finetune50.pth')
    checkpoint = _load_stage4_unet(model_path) if stage4_unet else _load_checkpoint(model_path)
    config = MODEL_CONFIG[model_name]

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        encoder = checkpoint.get("encoder", config["default_encoder"])

        if model_name == "unet" and "encoder" not in checkpoint:
            encoder = _infer_resnet_encoder_from_state_dict(
                state_dict,
                encoder,
            )

        num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
        image_size = int(checkpoint.get("image_size", 512))
        best_miou = checkpoint.get("best_miou")
        class_names = checkpoint.get("class_names", CLASS_NAMES)
    else:
        state_dict = checkpoint
        encoder = config["default_encoder"]

        if model_name == "unet":
            encoder = _infer_resnet_encoder_from_state_dict(
                state_dict,
                encoder,
            )

        num_classes = NUM_CLASSES
        image_size = 512
        best_miou = None
        class_names = CLASS_NAMES

    if num_classes != NUM_CLASSES:
        raise ValueError(
            f"{config['display_name']} checkpoint 是 {num_classes} 類，"
            f"目前網站需要 {NUM_CLASSES} 類，請換成重新訓練的模型。"
        )

    model = _build_smp_model(model_name, encoder, num_classes)
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()

    _MODELS[model_name] = model
    _MODEL_MTIMES[model_name] = mtime
    _MODEL_META[model_name] = {
        "encoder": encoder,
        "num_classes": num_classes,
        "image_size": image_size,
        "best_miou": float(best_miou) if best_miou is not None else None,
        "checkpoint_path": str(model_path),
        "id2label": {i: name for i, name in enumerate(class_names)},
    }
    if stage4_unet:
        _MODEL_META[model_name].update(
            epoch=checkpoint["epoch"],
            checkpoint_sha256=checkpoint["checkpoint_sha256"],
            preprocessing="RGB / ImageNet / 512 px windows / 256 px stride",
        )
    return model


def _prepare_tensor(rgb, image_size, normalize=True):
    image = Image.fromarray(rgb).resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

    if normalize:
        mean = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=tensor.dtype,
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=tensor.dtype,
        ).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std

    return tensor.to(DEVICE)


def _predict_segformer(rgb):
    model = load_model("segformer")
    processor = _PROCESSORS["segformer"]
    if processor is None:
        return _predict_full_flair(rgb, model)
    inputs = processor(
        images=Image.fromarray(rgb),
        return_tensors="pt",
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        logits = F.interpolate(
            outputs.logits,
            size=rgb.shape[:2],
            mode="bilinear",
            align_corners=False,
        )
        mask = torch.argmax(logits, dim=1)[0]

    return mask.cpu().numpy().astype(np.uint8)


def _tile_positions(length, tile_size, stride):
    if length <= tile_size:
        return [0]

    positions = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size

    if positions[-1] != last:
        positions.append(last)

    return positions


@torch.inference_mode()
def _predict_full_flair(rgb, model):
    height, width = rgb.shape[:2]
    if height * width > 20_000_000:
        raise ValueError("SegFormer Full FLAIR 支援最多 2,000 萬像素")
    size, stride = 512, 256
    sums = torch.zeros((NUM_CLASSES, height, width), dtype=torch.float32)
    hits = torch.zeros((height, width), dtype=torch.int32)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    boxes = [(y, x) for y in _tile_positions(height, size, stride)
            for x in _tile_positions(width, size, stride)]
    for start in range(0, len(boxes), 4):
        batch = boxes[start:start + 4]
        tiles = []
        for y, x in batch:
            crop = rgb[y:y + size, x:x + size]
            tile = np.zeros((size, size, 3), dtype=np.uint8)
            tile[:crop.shape[0], :crop.shape[1]] = crop
            tensor = torch.from_numpy(tile).permute(2, 0, 1).float().div_(255)
            tiles.append((tensor - mean) / std)
        with torch.autocast(device_type=DEVICE.type, enabled=False):
            logits = model(pixel_values=torch.stack(tiles).to(DEVICE)).logits.float().cpu()
        for i, (y, x) in enumerate(batch):
            h, w = min(size, height - y), min(size, width - x)
            tile = F.interpolate(logits[i:i+1], size=(size, size),
                                 mode="bilinear", align_corners=False)[0]
            sums[:, y:y+h, x:x+w] += tile[:, :h, :w]
            hits[y:y+h, x:x+w] += 1
    return sums.div_(hits).argmax(0).numpy().astype(np.uint8)


def _make_tile_weight(tile_size):
    window = np.hanning(tile_size).astype(np.float32)
    window = np.maximum(window, 0.05)
    weight = np.outer(window, window)
    return weight.astype(np.float32)


def _predict_tiled_smp(rgb, model_name, normalize=True):
    model = load_model(model_name)
    # Use a smaller fixed tile at native resolution to preserve tiny
    # vegetation and soil gaps, even when the checkpoint was trained with
    # a larger nominal input size.
    tile_size = INFERENCE_TILE_SIZE
    overlap = max(
        32,
        int(tile_size * TILE_OVERLAP_RATIO),
    )
    stride = max(1, tile_size - overlap)

    height, width = rgb.shape[:2]
    padded_h = max(height, tile_size)
    padded_w = max(width, tile_size)

    padded = np.zeros(
        (padded_h, padded_w, 3),
        dtype=np.uint8,
    )
    padded[:height, :width] = rgb

    if height < padded_h:
        padded[height:, :width] = rgb[height - 1:height, :width]

    if width < padded_w:
        padded[:, width:] = padded[:, width - 1:width]

    y_positions = _tile_positions(
        padded_h,
        tile_size,
        stride,
    )
    x_positions = _tile_positions(
        padded_w,
        tile_size,
        stride,
    )

    logits_sum = np.zeros(
        (NUM_CLASSES, padded_h, padded_w),
        dtype=np.float32,
    )
    weight_sum = np.zeros(
        (padded_h, padded_w),
        dtype=np.float32,
    )
    tile_weight = _make_tile_weight(tile_size)

    amp_enabled = DEVICE.type == "cuda"

    with torch.inference_mode():
        for y in y_positions:
            for x in x_positions:
                tile = padded[
                    y:y + tile_size,
                    x:x + tile_size,
                ]

                tensor = _prepare_tensor(
                    tile,
                    tile_size,
                    normalize=normalize,
                )

                with torch.amp.autocast(
                    "cuda",
                    enabled=amp_enabled,
                ):
                    logits = model(tensor)

                if logits.shape[-2:] != (
                    tile_size,
                    tile_size,
                ):
                    logits = F.interpolate(
                        logits,
                        size=(tile_size, tile_size),
                        mode="bilinear",
                        align_corners=False,
                    )

                tile_logits = (
                    logits[0]
                    .float()
                    .cpu()
                    .numpy()
                )

                logits_sum[
                    :,
                    y:y + tile_size,
                    x:x + tile_size,
                ] += tile_logits * tile_weight[None, :, :]

                weight_sum[
                    y:y + tile_size,
                    x:x + tile_size,
                ] += tile_weight

    logits_sum /= np.maximum(
        weight_sum[None, :, :],
        1e-6,
    )

    mask = np.argmax(
        logits_sum[:, :height, :width],
        axis=0,
    )

    return mask.astype(np.uint8)


def _predict_pspnet(rgb):
    # Epoch 46 best_pnet.pth was trained with ImageNet normalization.
    mask = _predict_tiled_smp(rgb, "pspnet", normalize=True)
    _MODEL_META["pspnet"]["preprocessing"] = "imagenet"
    return mask


def predict_with_model(rgb, model_name):
    if model_name == "segformer":
        return _predict_segformer(rgb)

    if model_name == "pspnet":
        return _predict_pspnet(
            rgb
        )

    return _predict_tiled_smp(
        rgb,
        model_name,
        normalize=True,
    )


def _save_visuals(rgb, mask, output_dir, job_id, model_name):
    if int(mask.max()) >= NUM_CLASSES:
        raise ValueError("模型輸出出現 0~5 以外的 class id")

    color_mask = CLASS_COLORS[mask]
    mask_filename = f"{job_id}_{model_name}_mask.png"
    overlay_filename = f"{job_id}_{model_name}_overlay.png"

    Image.fromarray(color_mask).save(output_dir / mask_filename)
    Image.fromarray(mask.astype(np.uint8)).save(output_dir / f'{job_id}_{model_name}_class_ids.png')

    overlay = (
        rgb.astype(np.float32) * 0.58
        + color_mask.astype(np.float32) * 0.42
    ).clip(0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(output_dir / overlay_filename)

    return mask_filename, overlay_filename


def _build_class_stats(mask, id2label):
    counts = np.bincount(mask.reshape(-1), minlength=NUM_CLASSES)
    total = int(mask.size)
    stats = []

    for class_id in range(NUM_CLASSES):
        color = CLASS_COLORS[class_id]
        pixels = int(counts[class_id])
        pct = pixels / total * 100.0 if total else 0.0
        stats.append({
            "id": class_id,
            "label": id2label.get(class_id, CLASS_NAMES[class_id]),
            "pixels": pixels,
            "pct": round(pct, 4),
            "color": "#{:02X}{:02X}{:02X}".format(*map(int, color)),
            "is_vegetation": class_id in VEGETATION_CLASS_IDS,
        })

    return stats, counts


def get_runtime_status():
    models = {}
    for name, config in MODEL_CONFIG.items():
        path = _get_model_path(name)
        models[name] = {
            "display_name": config["display_name"],
            "checkpoint_exists": path is not None,
            "checkpoint_path": str(path) if path else None,
            "loaded": name in _MODELS,
            "model_meta": _MODEL_META.get(name),
        }

    return {
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "class_names": CLASS_NAMES,
        "vegetation_class_ids": VEGETATION_CLASS_IDS,
        "inference_tile_size": INFERENCE_TILE_SIZE,
        "tile_overlap_ratio": TILE_OVERLAP_RATIO,
        "models": models,
    }


def analyze_image(
    image_path,
    output_dir,
    job_id,
    gsd_cm_per_pixel,
    carbon_coefficient,
    model_name="deeplabv3plus",
):
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_name not in MODEL_CONFIG:
        raise ValueError(f"未知模型：{model_name}")

    image = Image.open(image_path).convert("RGB")
    if image.width * image.height > 25_000_000:
        raise ValueError('影像上限為 2500 萬像素。')
    rgb = np.asarray(image)

    mask = predict_with_model(rgb, model_name)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("模型輸出的 mask 尺寸與原始影像不一致")

    meta = _MODEL_META.get(model_name, {})
    id2label = meta.get(
        "id2label",
        {i: name for i, name in enumerate(CLASS_NAMES)},
    )

    class_stats, counts = _build_class_stats(mask, id2label)

    total_pixels = int(mask.size)
    vegetation_pixels = int(
        sum(counts[i] for i in VEGETATION_CLASS_IDS)
    )
    vegetation_pct = (
        vegetation_pixels / total_pixels * 100.0
        if total_pixels
        else 0.0
    )

    scenario = calculate_scenario(vegetation_pixels, gsd_cm_per_pixel, carbon_coefficient)
    vegetation_area_m2 = scenario['vegetation_area_m2']
    carbon_sink = scenario['annual_scenario_estimate_kg_co2e']
    for row in class_stats:
        row['area_m2'] = round(row['pixels'] * scenario['pixel_area_m2'], 4)

    mask_filename, overlay_filename = _save_visuals(
        rgb,
        mask,
        output_dir,
        job_id,
        model_name,
    )

    config = MODEL_CONFIG[model_name]

    return {
        "mode": "model",
        "selected_model": model_name,
        "model": config["display_name"],
        "encoder": meta.get("encoder", config["default_encoder"]),
        "device": str(DEVICE),
        "num_classes": NUM_CLASSES,
        "validation_miou": meta.get("best_miou"),
        "preprocessing": meta.get("preprocessing"),
        "id2label": id2label,
        "class_stats": class_stats,
        "width": image.width,
        "height": image.height,
        "gsd_cm_per_pixel": gsd_cm_per_pixel,
        "carbon_coefficient": carbon_coefficient,
        "scenario_assumptions": scenario,
        "annual_scenario_estimate_kg_co2e": round(carbon_sink, 4),
        "carbon_coefficient_status": "假設情境係數；官方土壤碳匯區間之中點，非逐類實測係數",
        "class_id_mask_filename": f'{job_id}_{model_name}_class_ids.png',
        "vegetation_pixels": vegetation_pixels,
        "vegetation_pct": round(vegetation_pct, 4),
        "vegetation_area_m2": round(vegetation_area_m2, 4),
        "carbon_sink_kg_co2e": round(carbon_sink, 4),
        "carbon_sink_kg_co2e_per_year": round(carbon_sink, 4),
        "carbon_method": "area_times_annual_coefficient",
        "carbon_formula": "vegetation_area_m2 × carbon_coefficient_kg_co2e_m2_year",
        "mask_filename": mask_filename,
        "overlay_filename": overlay_filename,
    }
