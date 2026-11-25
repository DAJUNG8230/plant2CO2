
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
from pathlib import Path
import argparse
import hashlib
import json
import csv
import random

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import rasterio
except ImportError:
    rasterio = None

import torch

try:
    import pynvml
except ImportError:
    pynvml = None

from torch.utils.data import (
    Dataset,
    DataLoader,
    ConcatDataset,
    WeightedRandomSampler,
)
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

import segmentation_models_pytorch as smp
from tqdm import tqdm

NUM_CLASSES = 6
IGNORE_INDEX = 255

CLASS_NAMES = [
    "Bare Soil",
    "Other Non-Veg",
    "Herbaceous",
    "Shrub",
    "Trees",
    "Cultivated",
]
VEGETATION_CLASS_IDS = [2, 3, 4, 5]

IMAGE_SIZE = 512
EPOCHS = 30
LEARNING_RATE = 1e-5
EARLY_STOPPING_PATIENCE = 12

NUM_WORKERS = 4
PREFETCH_FACTOR = 2
PIN_MEMORY = True
VALIDATE_EVERY = 1
GRAD_NORM_EVERY = 100
USE_AMP = True
RESUME_FROM_BEST = True
BASELINE_MODEL_PATH = checkpoint_path(Path("models") / 'deeplabv3plus/deployed/deeplabv3plus_best.pth')
BASELINE_VEGETATION_MIOU = 0.0

GPU_TEMP_LIMIT_C = 80
GPU_TEMP_CHECK_EVERY_BATCHES = 50
TARGET_VEGETATION_MIOU = 0.80

USE_FLAIR = True
USE_LABEL_STUDIO = True

# 每個 training epoch 預期抽樣比例。
# 即使 Label Studio 圖片數遠少於 FLAIR，也讓自有場景有足夠影響力。
LABEL_STUDIO_TRAIN_SHARE = 0.15

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Stable native-detail training settings for Windows + rasterio + RTX 3070 Ti.
torch.set_num_threads(6)

if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True, choices=["control", "ignore_flair_shrub"])
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", type=Path)
parser.add_argument("--eval-only", action="store_true")
parser.add_argument("--class-weights", type=float, nargs=6,
                    default=[1.20, 0.80, 1.25, 1.45, 1.00, 0.90])
args = parser.parse_args()
if args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0:
    parser.error("epochs and lr must be positive")
EPOCHS = args.epochs
LEARNING_RATE = args.lr
BASELINE_MODEL_PATH = args.checkpoint
if not all(np.isfinite(w) and w > 0 for w in args.class_weights):
    parser.error("All six class weights must be finite and positive")
SHRUB_WEIGHT = args.class_weights[3]
OUTPUT_DIR = args.out or (Path('runs/deeplab/outputs_training_paper') / args.run)
PLOT_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
checkpoint_path(OUTPUT_DIR / "best_model.pth").parent.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


BATCH_SIZE = 4


def load_image(path):
    path = Path(path)

    if path.suffix.lower() in {".tif", ".tiff"}:
        if rasterio is None:
            raise ImportError(
                "讀取 FLAIR GeoTIFF 需要 rasterio。"
                "請執行 python -m pip install -r requirements.txt"
            )

        with rasterio.open(path) as src:
            if src.count < 3:
                raise ValueError(
                    f"{path} 只有 {src.count} 個 band，至少需要 RGB 3 bands"
                )

            rgb = src.read([1, 2, 3])
            rgb = np.transpose(rgb, (1, 2, 0))

        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        return Image.fromarray(rgb)

    return Image.open(path).convert("RGB")


class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, augment=False):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.augment = augment
        self.images = sorted([
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".tif", ".tiff"
            }
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.mask_dir / f"{image_path.stem}.png"
        return load_pair(image_path, mask_path, self.augment)


class ManifestDataset(Dataset):
    def __init__(self, manifest_path, augment=False, ignore_shrub=False):
        self.ignore_shrub = ignore_shrub
        self.augment = augment
        self.rows = []

        with open(manifest_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_path = Path(row["image"])
                mask_path = Path(row["mask"])
                if not image_path.is_file() or not mask_path.is_file():
                    raise FileNotFoundError(f"Missing manifest pair: {image_path}, {mask_path}")
                self.rows.append((image_path, mask_path))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_path, mask_path = self.rows[index]
        image, mask = load_pair(image_path, mask_path, self.augment)
        if self.ignore_shrub:
            mask[mask == 3] = IGNORE_INDEX
        return image, mask


def _pad_to_crop_size(image, mask):
    width, height = image.size
    pad_right = max(0, IMAGE_SIZE - width)
    pad_bottom = max(0, IMAGE_SIZE - height)

    if pad_right > 0 or pad_bottom > 0:
        image = TF.pad(
            image,
            [0, 0, pad_right, pad_bottom],
            fill=0,
        )
        mask = TF.pad(
            mask,
            [0, 0, pad_right, pad_bottom],
            fill=IGNORE_INDEX,
        )

    return image, mask


def _native_crop_pair(image, mask, augment):
    image, mask = _pad_to_crop_size(image, mask)
    width, height = image.size

    if augment:
        top = random.randint(0, height - IMAGE_SIZE)
        left = random.randint(0, width - IMAGE_SIZE)
    else:
        top = max(0, (height - IMAGE_SIZE) // 2)
        left = max(0, (width - IMAGE_SIZE) // 2)

    image = TF.crop(
        image,
        top,
        left,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )
    mask = TF.crop(
        mask,
        top,
        left,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    return image, mask


def load_pair(image_path, mask_path, augment):
    try:
        image = load_image(image_path)
        mask = Image.open(mask_path)
    except Exception as exc:
        raise RuntimeError(
            f"讀取資料失敗\nImage: {image_path}\nMask: {mask_path}\n"
            f"原因: {type(exc).__name__}: {exc}"
        ) from exc

    # Baseline continuation recipe: reproduce the preprocessing used
    # by the ~72.83% vegetation-mIoU DeepLabV3+ model.
    image = TF.resize(
        image,
        [IMAGE_SIZE, IMAGE_SIZE],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    mask = TF.resize(
        mask,
        [IMAGE_SIZE, IMAGE_SIZE],
        interpolation=InterpolationMode.NEAREST,
    )

    image = TF.to_tensor(image)
    mask = torch.from_numpy(
        np.asarray(mask, dtype=np.int64).copy()
    )

    unique = torch.unique(mask)
    valid_values = (
        ((unique >= 0) & (unique < NUM_CLASSES))
        | (unique == IGNORE_INDEX)
    )
    if not torch.all(valid_values):
        raise ValueError(
            f"{mask_path} 出現非法 class id: {unique.tolist()}，"
            "只允許 0~5 或 255(ignore)。"
        )

    if augment:
        if random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[1])
        if random.random() < 0.5:
            image = torch.flip(image, dims=[1])
            mask = torch.flip(mask, dims=[0])

        k = random.randint(0, 3)
        image = torch.rot90(image, k, dims=[1, 2])
        mask = torch.rot90(mask, k, dims=[0, 1])

        if random.random() < 0.4:
            image = TF.adjust_brightness(
                image,
                random.uniform(0.90, 1.10),
            )
        if random.random() < 0.4:
            image = TF.adjust_contrast(
                image,
                random.uniform(0.90, 1.10),
            )
        if random.random() < 0.3:
            image = TF.adjust_saturation(
                image,
                random.uniform(0.90, 1.10),
            )

    image = TF.normalize(
        image,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    return image, mask


def masked_dice_loss(logits, targets):
    probs = torch.softmax(logits, dim=1)
    valid = targets != IGNORE_INDEX

    safe_targets = targets.clone()
    safe_targets[~valid] = 0

    one_hot = torch.nn.functional.one_hot(
        safe_targets,
        NUM_CLASSES,
    ).permute(0, 3, 1, 2).float()

    valid_mask = valid.unsqueeze(1).float()
    probs = probs * valid_mask
    one_hot = one_hot * valid_mask

    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dims)
    denominator = probs.sum(dims) + one_hot.sum(dims)

    dice = (2.0 * intersection + 1e-6) / (
        denominator + 1e-6
    )

    class_weights = torch.tensor(
        [1.20, 0.80, 1.25, SHRUB_WEIGHT, 1.00, 0.90],
        device=logits.device,
        dtype=dice.dtype,
    )
    class_weights = class_weights / class_weights.sum()

    return 1.0 - (dice * class_weights).sum()

def boundary_loss(logits, targets):
    probs = torch.softmax(logits, dim=1)
    valid = targets != IGNORE_INDEX

    safe_targets = targets.clone()
    safe_targets[~valid] = 0

    one_hot = torch.nn.functional.one_hot(
        safe_targets,
        NUM_CLASSES,
    ).permute(0, 3, 1, 2).float()

    valid_mask = valid.unsqueeze(1).float()

    probs = probs * valid_mask
    one_hot = one_hot * valid_mask

    def morphological_gradient(x):
        dilated = torch.nn.functional.max_pool2d(
            x,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        eroded = -torch.nn.functional.max_pool2d(
            -x,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        return (dilated - eroded).clamp(0.0, 1.0)

    pred_edges = morphological_gradient(probs)
    target_edges = morphological_gradient(one_hot)

    diff = torch.abs(pred_edges - target_edges) * valid_mask
    denominator = valid_mask.sum() * NUM_CLASSES

    return diff.sum() / denominator.clamp_min(1.0)


def has_valid_pixels(targets):
    return bool((targets != IGNORE_INDEX).any().item())


def safe_segmentation_loss(
    outputs,
    masks,
    cross_entropy,
    lovasz_loss,
):
    if not has_valid_pixels(masks):
        return None

    ce = cross_entropy(outputs, masks)
    lovasz = lovasz_loss(outputs, masks)
    dice = masked_dice_loss(outputs, masks)

    if lovasz.numel() == 0:
        return (
            0.70 * ce
            + 0.30 * dice
        )

    return (
        0.35 * ce
        + 0.45 * lovasz
        + 0.20 * dice
    )


def calculate_iou(confusion_matrix):
    cm = confusion_matrix.float().cpu()
    intersection = torch.diag(cm)
    union = cm.sum(1) + cm.sum(0) - intersection
    iou = torch.full((NUM_CLASSES,), float("nan"))
    valid = union > 0
    iou[valid] = intersection[valid] / union[valid]
    return iou


def calculate_binary_vegetation_metrics(confusion_matrix):
    cm = confusion_matrix.float().cpu()
    veg = VEGETATION_CLASS_IDS
    non_veg = [0, 1]

    tp = cm[veg][:, veg].sum().item()
    fn = cm[veg][:, non_veg].sum().item()
    fp = cm[non_veg][:, veg].sum().item()
    tn = cm[non_veg][:, non_veg].sum().item()

    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    iou = tp / max(tp + fp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    return {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def safe_mean(values):
    valid = ~torch.isnan(values)
    return values[valid].mean().item() if valid.any() else 0.0


def iter_mask_paths(dataset):
    if isinstance(dataset, ConcatDataset):
        for sub_dataset in dataset.datasets:
            yield from iter_mask_paths(sub_dataset)
        return

    if isinstance(dataset, ManifestDataset):
        for _, mask_path in dataset.rows:
            yield mask_path
        return

    if isinstance(dataset, SegmentationDataset):
        for image_path in dataset.images:
            yield dataset.mask_dir / f"{image_path.stem}.png"
        return

    raise TypeError(
        f"不支援的 dataset 類型: {type(dataset).__name__}"
    )


def compute_class_weights(dataset):
    print("\nComputing automatic class weights from masks...")
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    mask_paths = list(iter_mask_paths(dataset))

    for mask_path in tqdm(
        mask_paths,
        desc="Class statistics",
    ):
        mask = np.asarray(Image.open(mask_path), dtype=np.int64)
        valid = (
            (mask >= 0)
            & (mask < NUM_CLASSES)
            & (mask != IGNORE_INDEX)
        )
        if np.any(valid):
            counts += np.bincount(
                mask[valid].reshape(-1),
                minlength=NUM_CLASSES,
            )

    counts = np.maximum(counts, 1)
    frequencies = counts / counts.sum()

    weights = np.sqrt(
        frequencies.mean() / frequencies
    )
    weights = np.clip(weights, 0.5, 3.0)
    weights = weights / weights.mean()

    print("Class pixel distribution / weights:")
    for i, name in enumerate(CLASS_NAMES):
        print(
            f"  {i} {name:<16} "
            f"{frequencies[i] * 100:6.2f}%  "
            f"weight={weights[i]:.3f}"
        )

    return torch.tensor(weights, dtype=torch.float32)


def save_confusion_matrix(cm, epoch):
    cm = cm.detach().cpu().numpy().astype(np.int64)
    path = OUTPUT_DIR / f"confusion_matrix_epoch_{epoch:03d}.csv"

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["GT / Pred", *CLASS_NAMES])
        for i, name in enumerate(CLASS_NAMES):
            writer.writerow([name, *cm[i].tolist()])

    latest = OUTPUT_DIR / "confusion_matrix_latest.csv"
    with open(latest, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["GT / Pred", *CLASS_NAMES])
        for i, name in enumerate(CLASS_NAMES):
            writer.writerow([name, *cm[i].tolist()])



def calculate_weight_norm(model):
    total = 0.0
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                total += parameter.detach().float().norm(2).item() ** 2
    return total ** 0.5


def calculate_grad_norm(model):
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            total += parameter.grad.detach().float().norm(2).item() ** 2
    return total ** 0.5


def save_class_weight_plot(class_weights):
    values = class_weights.detach().cpu().numpy()

    plt.figure(figsize=(9, 5))
    plt.bar(CLASS_NAMES, values)
    plt.title("Training Class Weights")
    plt.xlabel("Class")
    plt.ylabel("Weight")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "class_weights.png", dpi=160)
    plt.close()


def save_training_plots(history):
    if not history["epoch"]:
        return

    epochs = history["epoch"]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "loss_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    for class_index, class_name in enumerate(CLASS_NAMES):
        plt.plot(
            epochs,
            [row[class_index] * 100 for row in history["ious"]],
            marker="o",
            label=class_name,
        )
    plt.xlabel("Epoch")
    plt.ylabel("IoU (%)")
    plt.title("Per-Class IoU")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "class_iou_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        epochs,
        [v * 100 for v in history["miou_all"]],
        marker="o",
        label="mIoU All",
    )
    plt.plot(
        epochs,
        [v * 100 for v in history["miou_vegetation"]],
        marker="o",
        label="mIoU Vegetation",
    )
    plt.xlabel("Epoch")
    plt.ylabel("mIoU (%)")
    plt.title("mIoU Trend")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "miou_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        epochs,
        [v * 100 for v in history["binary_vegetation_iou"]],
        marker="o",
        label="IoU",
    )
    plt.plot(
        epochs,
        [v * 100 for v in history["binary_vegetation_f1"]],
        marker="o",
        label="F1",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Score (%)")
    plt.title("Binary Vegetation Metrics")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "binary_vegetation_metrics.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["learning_rate"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.yscale("log")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "learning_rate_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["weight_norm"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("L2 Norm")
    plt.title("Model Weight Norm")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "weight_norm_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["grad_norm"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Average L2 Norm")
    plt.title("Gradient Norm")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "gradient_norm_curve.png", dpi=160)
    plt.close()


def get_gpu_temperature_c():
    if DEVICE.type != "cuda":
        return None

    if pynvml is None:
        return None

    try:
        pynvml.nvmlInit()
        index = torch.cuda.current_device()
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        temp = pynvml.nvmlDeviceGetTemperature(
            handle,
            pynvml.NVML_TEMPERATURE_GPU,
        )
        return int(temp)
    except Exception:
        return None


def check_gpu_temperature_or_stop():
    temp = get_gpu_temperature_c()

    if temp is None:
        if DEVICE.type == "cuda":
            raise RuntimeError("GPU temperature monitoring became unavailable")
        return False, None

    if temp >= GPU_TEMP_LIMIT_C:
        print(
            f"\n[SAFETY STOP] GPU temperature reached "
            f"{temp}°C (limit {GPU_TEMP_LIMIT_C}°C)."
        )
        print(
            "Training will stop now. "
            "Previously saved best_model.pth is kept."
        )
        return True, temp

    return False, temp


def build_datasets():
    train_sets = []
    val_sets = []

    flair_train_dataset = None
    label_studio_train_dataset = None

    if USE_FLAIR:
        flair_train = Path('data/manifests/flair_manifests_paper/train.csv')
        flair_val = Path('data/manifests/flair_manifests_paper/val.csv')

        if not flair_train.exists() or not flair_val.exists():
            raise FileNotFoundError(
                "找不到 flair_manifests。請先執行 "
                "python training/deeplab/data_preparation/prepare_flair_6class.py"
            )

        flair_train_dataset = ManifestDataset(
            flair_train,
            augment=True,
            ignore_shrub=args.run == "ignore_flair_shrub",
        )
        train_sets.append(flair_train_dataset)
        val_sets.append(
            ManifestDataset(flair_val, augment=False)
        )

    if USE_LABEL_STUDIO:
        custom_train_images = Path('data/datasets/dataset/train/images')
        custom_train_masks = Path('data/datasets/dataset/train/masks')
        custom_val_images = Path('data/datasets/dataset/val/images')
        custom_val_masks = Path('data/datasets/dataset/val/masks')

        if (
            custom_train_images.exists()
            and custom_train_masks.exists()
        ):
            label_studio_train_dataset = SegmentationDataset(
                custom_train_images,
                custom_train_masks,
                augment=True,
            )
            if len(label_studio_train_dataset) > 0:
                train_sets.append(label_studio_train_dataset)

        if (
            custom_val_images.exists()
            and custom_val_masks.exists()
        ):
            custom_val_dataset = SegmentationDataset(
                custom_val_images,
                custom_val_masks,
                augment=False,
            )
            if len(custom_val_dataset) > 0:
                val_sets.append(custom_val_dataset)

    if not train_sets or not val_sets:
        raise RuntimeError("沒有可用的 train/val dataset")

    train_dataset = (
        train_sets[0]
        if len(train_sets) == 1
        else ConcatDataset(train_sets)
    )
    val_dataset = (
        val_sets[0]
        if len(val_sets) == 1
        else ConcatDataset(val_sets)
    )

    train_sampler = None

    if (
        flair_train_dataset is not None
        and label_studio_train_dataset is not None
        and len(flair_train_dataset) > 0
        and len(label_studio_train_dataset) > 0
    ):
        flair_share = 1.0 - LABEL_STUDIO_TRAIN_SHARE

        flair_weight = (
            flair_share / len(flair_train_dataset)
        )
        label_studio_weight = (
            LABEL_STUDIO_TRAIN_SHARE
            / len(label_studio_train_dataset)
        )

        sample_weights = (
            [flair_weight] * len(flair_train_dataset)
            + [label_studio_weight]
            * len(label_studio_train_dataset)
        )

        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_dataset),
            replacement=True,
        )

        print(
            "Training sampling target: "
            f"FLAIR {flair_share * 100:.0f}% / "
            f"Label Studio "
            f"{LABEL_STUDIO_TRAIN_SHARE * 100:.0f}%"
        )
        print(
            "Source samples: "
            f"FLAIR={len(flair_train_dataset):,}, "
            f"Label Studio="
            f"{len(label_studio_train_dataset):,}"
        )

    return train_dataset, val_dataset, train_sampler


def main():
    if not Path('data/manifests/flair_manifests_paper/train.csv').is_file():
        raise RuntimeError("Run prepare_flair_paper.py first.")
    if (OUTPUT_DIR / "history.csv").exists():
        raise FileExistsError(f"Existing run found: {OUTPUT_DIR}. Rename it before a new run.")
    if DEVICE.type == "cuda" and get_gpu_temperature_c() is None:
        raise RuntimeError("GPU temperature unavailable. Check nvidia-ml-py before training.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    with BASELINE_MODEL_PATH.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        checkpoint_hash = digest.hexdigest()
    (OUTPUT_DIR / "run_config.json").write_text(json.dumps({
        "ignore_flair_train_shrub": args.run == "ignore_flair_shrub",
        "ce_class_weights": args.class_weights,
        "run": args.run, "seed": args.seed, "epochs": EPOCHS,
        "lr": LEARNING_RATE, "shrub_ce_weight": SHRUB_WEIGHT,
        "checkpoint": str(BASELINE_MODEL_PATH), "sha256": checkpoint_hash,
        "mapping": "common_validation_lut", "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "validation": "fixed full-image resize 512; no random augmentation",
    }, indent=2), encoding="utf-8")
    print("Device:", DEVICE)
    print("Classes:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i}: {name}")

    train_dataset, val_dataset, train_sampler = build_datasets()

    if not args.eval_only and args.run == "control":
        audit = []
        for mask_path in iter_mask_paths(train_dataset):
            with Image.open(mask_path) as mask_image:
                pixels = int((np.asarray(mask_image) == 3).sum())
            if pixels:
                audit.append({"mask": str(mask_path), "shrub_pixels": pixels})
            if len(audit) == 16:
                break
        (OUTPUT_DIR / "train_shrub_audit.json").write_text(
            json.dumps(audit, indent=2), encoding="utf-8")
        if not audit:
            raise RuntimeError("No class-3 shrub pixels in training masks. Rebuild paper masks first.")

    print("Dataset source: FLAIR + Label Studio")
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Val samples: {len(val_dataset):,}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"DataLoader workers: {NUM_WORKERS}")
    print(f"Pin memory: {PIN_MEMORY and DEVICE.type == 'cuda'}")
    print(f"AMP: {USE_AMP and DEVICE.type == 'cuda'}")
    print(f"GPU temp limit: {GPU_TEMP_LIMIT_C} C")
    print(
        "GPU temp check every: "
        f"{GPU_TEMP_CHECK_EVERY_BATCHES} batches"
    )
    print(f"Validate every: {VALIDATE_EVERY} epoch(s)")
    print(f"Gradient norm every: {GRAD_NORM_EVERY} batch(es)")

    loader_kwargs = {
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY and DEVICE.type == "cuda",
    }
    if NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_kwargs,
    )

    model = smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
    ).to(DEVICE)

    resume_path = BASELINE_MODEL_PATH
    resumed_miou = BASELINE_VEGETATION_MIOU

    if RESUME_FROM_BEST:
        if not resume_path.exists():
            raise FileNotFoundError(
                "找不到 baseline 權重："
                f"{resume_path}\n"
                "請確認 models\\deeplabv3plus_best.pth "
                "就是 vegetation mIoU 約 72.83% 的模型。"
            )

        checkpoint = torch.load(
            resume_path,
            map_location=DEVICE,
            weights_only=False,
        )
        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint,
        )
        model.load_state_dict(state_dict)

        if isinstance(checkpoint, dict):
            checkpoint_miou = checkpoint.get("best_miou")
            if checkpoint_miou is not None:
                resumed_miou = max(
                    resumed_miou,
                    float(checkpoint_miou),
                )

        print(
            "\nResumed protected baseline from:",
            resume_path,
            f"(baseline vegetation mIoU="
            f"{resumed_miou * 100:.2f}%)",
        )
        print(
            "New checkpoints will be saved under:",
            OUTPUT_DIR,
        )

    class_weights = torch.tensor(
        args.class_weights,
        dtype=torch.float32,
        device=DEVICE,
    )
    print("\nManual class weights:")
    for i, name in enumerate(CLASS_NAMES):
        print(
            f"  {i} {name:<16} "
            f"weight={class_weights[i].item():.2f}"
        )
    save_class_weight_plot(class_weights)

    cross_entropy = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=IGNORE_INDEX,
        label_smoothing=0.02,
    )
    lovasz_loss = smp.losses.LovaszLoss(
        mode="multiclass",
        per_image=False,
        ignore_index=IGNORE_INDEX,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_vegetation_miou = float("-inf")
    epochs_without_improvement = 0
    history_path = OUTPUT_DIR / "history.csv"

    history_header = [
        "epoch",
        "train_loss",
        "val_loss",
        *[
            name.lower().replace(" ", "_") + "_iou"
            for name in CLASS_NAMES
        ],
        "miou_all",
        "miou_vegetation",
        "binary_vegetation_iou",
        "binary_vegetation_precision",
        "binary_vegetation_recall",
        "binary_vegetation_f1",
        "learning_rate",
        "weight_norm",
        "grad_norm",
    ]

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        csv.writer(f).writerow(history_header)

    plot_history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "ious": [],
        "miou_all": [],
        "miou_vegetation": [],
        "binary_vegetation_iou": [],
        "binary_vegetation_precision": [],
        "binary_vegetation_recall": [],
        "binary_vegetation_f1": [],
        "learning_rate": [],
        "weight_norm": [],
        "grad_norm": [],
    }

    stop_for_temperature = False

    for epoch in range(0, 1 if args.eval_only else EPOCHS + 1):
        model.train()
        train_loss = 0.0
        valid_train_batches = 0
        skipped_train_batches = 0
        grad_norm_sum = 0.0
        grad_norm_steps = 0

        train_progress = tqdm(
            train_loader if epoch > 0 else [],
            desc=f"Epoch {epoch:02d}/{EPOCHS} Train",
            dynamic_ncols=True,
            leave=True,
            mininterval=0.5,
        )

        for batch_index, (images, masks) in enumerate(
            train_progress,
            start=1,
        ):
            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                "cuda",
                enabled=amp_enabled,
            ):
                outputs = model(images)
                loss = safe_segmentation_loss(
                    outputs,
                    masks,
                    cross_entropy,
                    lovasz_loss,
                )

            if loss is None:
                skipped_train_batches += 1
                continue

            scaler.scale(loss).backward()

            should_measure_grad = (
                batch_index % GRAD_NORM_EVERY == 0
            )

            scaler.unscale_(optimizer)

            if should_measure_grad:
                grad_norm_sum += calculate_grad_norm(model)
                grad_norm_steps += 1

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            valid_train_batches += 1

            if (
                batch_index
                % GPU_TEMP_CHECK_EVERY_BATCHES
                == 0
            ):
                should_stop, gpu_temp = (
                    check_gpu_temperature_or_stop()
                )

                if gpu_temp is not None:
                    train_progress.set_postfix(
                        temp=f"{gpu_temp}C",
                        refresh=False,
                    )

                if should_stop:
                    train_progress.set_postfix(
                        temp=f"{gpu_temp}C",
                        status="THERMAL STOP",
                        refresh=True,
                    )
                    stop_for_temperature = True
                    break

        if stop_for_temperature:
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
            break

        train_loss /= max(valid_train_batches, 1)

        if skipped_train_batches > 0:
            print(
                f"Skipped all-ignore train batches: "
                f"{skipped_train_batches}"
            )

        should_validate = (
            epoch % VALIDATE_EVERY == 0
            or epoch == 1
            or epoch == EPOCHS
        )

        val_loss = float("nan")
        ious = torch.full((NUM_CLASSES,), float("nan"))
        miou_all = float("nan")
        miou_vegetation = float("nan")
        binary_metrics = {
            "iou": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
        }
        cm = None

        if should_validate:
            model.eval()
            val_loss = 0.0
            cm = torch.zeros(
                (NUM_CLASSES, NUM_CLASSES),
                dtype=torch.int64,
                device=DEVICE,
            )

            valid_val_batches = 0

            with torch.no_grad():
                for val_batch_index, (images, masks) in enumerate(tqdm(
                    val_loader,
                    desc=f"Epoch {epoch:02d}/{EPOCHS} Val",
                    dynamic_ncols=True,
                    leave=True,
                    mininterval=0.5,
                ), start=1):
                    if val_batch_index == 1 or val_batch_index % GPU_TEMP_CHECK_EVERY_BATCHES == 0:
                        too_hot, _ = check_gpu_temperature_or_stop()
                        if too_hot:
                            raise RuntimeError("GPU temperature limit reached during validation")
                    images = images.to(DEVICE, non_blocking=True)
                    masks = masks.to(DEVICE, non_blocking=True)

                    with torch.amp.autocast(
                        "cuda",
                        enabled=amp_enabled,
                    ):
                        outputs = model(images)
                        loss = safe_segmentation_loss(
                            outputs,
                            masks,
                            cross_entropy,
                            lovasz_loss,
                        )

                    if loss is None:
                        continue

                    val_loss += loss.item()
                    valid_val_batches += 1

                    predictions = torch.argmax(outputs, dim=1)
                    valid = (
                        (masks >= 0)
                        & (masks < NUM_CLASSES)
                        & (masks != IGNORE_INDEX)
                    )

                    indexes = (
                        NUM_CLASSES * masks[valid]
                        + predictions[valid]
                    )
                    cm += torch.bincount(
                        indexes,
                        minlength=NUM_CLASSES * NUM_CLASSES,
                    ).reshape(NUM_CLASSES, NUM_CLASSES)

            val_loss /= max(valid_val_batches, 1)
            if valid_val_batches == 0:
                raise RuntimeError("Validation contains no usable labeled batches")
            if epoch > 0:
                scheduler.step(val_loss)

            ious = calculate_iou(cm)
            miou_all = safe_mean(ious)
            miou_vegetation = safe_mean(
                ious[VEGETATION_CLASS_IDS]
            )
            binary_metrics = calculate_binary_vegetation_metrics(cm)

        print(f"\nEpoch {epoch}")
        print(f"Train Loss: {train_loss:.4f}")

        if should_validate:
            print(f"Val Loss: {val_loss:.4f}")

            for i, name in enumerate(CLASS_NAMES):
                print(
                    f"{name:<16}: "
                    f"{ious[i].item() * 100:.2f}%"
                )

            print(
                f"mIoU (all 6 classes): "
                f"{miou_all * 100:.2f}%"
            )
            print(
                f"mIoU (vegetation): "
                f"{miou_vegetation * 100:.2f}%"
            )
            print(
                "Binary vegetation IoU: "
                f"{binary_metrics['iou'] * 100:.2f}%"
            )
            print(
                "Binary vegetation Precision: "
                f"{binary_metrics['precision'] * 100:.2f}%"
            )
            print(
                "Binary vegetation Recall: "
                f"{binary_metrics['recall'] * 100:.2f}%"
            )
            print(
                "Binary vegetation F1: "
                f"{binary_metrics['f1'] * 100:.2f}%"
            )
        else:
            print("Validation: skipped this epoch")
        current_lr = optimizer.param_groups[0]["lr"]
        current_weight_norm = calculate_weight_norm(model)
        average_grad_norm = (
            grad_norm_sum / max(grad_norm_steps, 1)
        )

        print("Learning rate:", current_lr)
        print(f"Weight norm: {current_weight_norm:.4f}")
        print(f"Gradient norm: {average_grad_norm:.4f}")

        if should_validate:
            save_confusion_matrix(cm, epoch)
            shrub_gt = int(cm[3].sum().item())
            shrub_pred = int(cm[:, 3].sum().item())
            shrub_tp = int(cm[3, 3].item())
            print(f"Shrub GT={shrub_gt:,}, predicted={shrub_pred:,}, correct={shrub_tp:,}")
            print("Shrub GT by prediction:", cm[3].tolist())

        plot_history["epoch"].append(epoch)
        plot_history["train_loss"].append(train_loss)
        plot_history["val_loss"].append(val_loss)
        plot_history["ious"].append(
            [float(x.item()) for x in ious]
        )
        plot_history["miou_all"].append(miou_all)
        plot_history["miou_vegetation"].append(miou_vegetation)
        plot_history["binary_vegetation_iou"].append(binary_metrics["iou"])
        plot_history["binary_vegetation_precision"].append(binary_metrics["precision"])
        plot_history["binary_vegetation_recall"].append(binary_metrics["recall"])
        plot_history["binary_vegetation_f1"].append(binary_metrics["f1"])
        plot_history["learning_rate"].append(current_lr)
        plot_history["weight_norm"].append(current_weight_norm)
        plot_history["grad_norm"].append(average_grad_norm)

        save_training_plots(plot_history)

        with open(
            history_path,
            "a",
            newline="",
            encoding="utf-8",
        ) as f:
            csv.writer(f).writerow([
                epoch,
                train_loss,
                val_loss,
                *[x.item() for x in ious],
                miou_all,
                miou_vegetation,
                binary_metrics["iou"],
                binary_metrics["precision"],
                binary_metrics["recall"],
                binary_metrics["f1"],
                current_lr,
                current_weight_norm,
                average_grad_norm,
            ])

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        if should_validate:
            if miou_vegetation > best_vegetation_miou + 1e-4:
                best_vegetation_miou = miou_vegetation
                epochs_without_improvement = 0

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "encoder": "resnet50",
                        "num_classes": NUM_CLASSES,
                        "class_names": CLASS_NAMES,
                        "vegetation_class_ids": VEGETATION_CLASS_IDS,
                        "image_size": IMAGE_SIZE,
                        "crop_mode": "resize_512",
                        "batch_size": BATCH_SIZE,
                        "num_workers": NUM_WORKERS,
                        "gpu_temp_limit_c": GPU_TEMP_LIMIT_C,
                        "amp": amp_enabled,
                        "loss": "0.35 CE + 0.45 Lovasz + 0.20 Dice",
                        "class_weights": args.class_weights,
                        "label_studio_train_share": LABEL_STUDIO_TRAIN_SHARE,
                        "gradient_clip_max_norm": 5.0,
                        "baseline_source": str(BASELINE_MODEL_PATH),
                        "source_reported_miou": resumed_miou,
                        "lr_scheduler_patience": 3,
                        "flair_mapping_revision": "paper_common_validation_lut",
                        "epoch": epoch,
                        "best_miou": best_vegetation_miou,
                        "binary_vegetation_iou": binary_metrics["iou"],
                        "binary_vegetation_f1": binary_metrics["f1"],
                    },
                    checkpoint_path(OUTPUT_DIR / "best_model.pth"),
                )

                print("Saved best model.")

            else:
                epochs_without_improvement += 1
                print(
                    "No vegetation mIoU improvement: "
                    f"{epochs_without_improvement}/"
                    f"{EARLY_STOPPING_PATIENCE}"
                )


    if pynvml is not None:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    if stop_for_temperature:
        raise RuntimeError("Training stopped at GPU temperature limit")
    print("\nEvaluation finished." if args.eval_only else "\nTraining finished.")
    print(
        "Best vegetation mIoU:",
        f"{best_vegetation_miou * 100:.2f}%",
    )


if __name__ == "__main__":
    main()
