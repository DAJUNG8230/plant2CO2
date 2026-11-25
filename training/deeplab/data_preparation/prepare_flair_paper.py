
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
import csv
import random

import numpy as np
from PIL import Image
from tqdm import tqdm

IMAGE_ROOT = Path(r"D:\FLAIR\flair_aerial_train\flair_aerial_train")
LABEL_ROOT = Path(r"D:\FLAIR\flair_labels_train\flair_labels_train")
OUTPUT_MASK_ROOT = Path(r"D:\FLAIR\flair_6class_masks_paper")
MANIFEST_DIR = Path('data/manifests/flair_manifests_paper')

SEED = 42

CLASS_NAMES = [
    "Bare Soil",
    "Other Non-Veg",
    "Herbaceous",
    "Shrub",
    "Trees",
    "Cultivated",
]

# FLAIR #1 original label values:
# 1 building
# 2 pervious surface
# 3 impervious surface
# 4 bare soil
# 5 water
# 6 coniferous
# 7 deciduous
# 8 brushwood
# 9 vineyard
# 10 herbaceous vegetation
# 11 agricultural land
# 12 plowed land
# 13 swimming pool
# 14 snow
# 15 clear cut
# 16 mixed
# 17 ligneous
# 18 greenhouse
# 19 other
#
# New 6-class mapping:
# 0 Bare Soil
# 1 Other Non-Veg
# 2 Herbaceous
# 3 Shrub
# 4 Trees
# 5 Cultivated
# 255 Ignore
FLAIR_TO_6 = {
    # Match the common-validation six-class LUT exactly.
    1: 1,   # building -> Other Non-Veg
    3: 1,   # impervious surface -> Other Non-Veg
    4: 0,   # bare soil -> Bare Soil
    5: 1,   # water -> Other Non-Veg
    6: 4,   # coniferous -> Trees
    7: 4,   # deciduous -> Trees
    8: 3,   # brushwood -> Shrub
    9: 5,   # vineyard -> Cultivated
    10: 2,  # herbaceous vegetation -> Herbaceous
    11: 5,  # agricultural land -> Cultivated
    13: 1,  # swimming pool -> Other Non-Veg
    18: 1,  # greenhouse -> Other Non-Veg
}


def build_image_index():
    images = list(IMAGE_ROOT.rglob("IMG_*.tif"))
    index = {p.stem.replace("IMG_", ""): p for p in images}
    return images, index


def get_domain(path: Path):
    rel = path.relative_to(LABEL_ROOT)
    return rel.parts[0]


def split_domains(domains):
    domains = sorted(domains)
    rng = random.Random(SEED)
    rng.shuffle(domains)

    n = len(domains)
    if n < 3:
        raise RuntimeError("至少需要 3 個 domain 才能分 train/val/test")

    n_val = max(1, round(n * 0.10))
    n_test = max(1, round(n * 0.10))
    n_train = n - n_val - n_test

    return {
        "train": set(domains[:n_train]),
        "val": set(domains[n_train:n_train + n_val]),
        "test": set(domains[n_train + n_val:]),
    }


def convert_mask(label_path: Path, output_path: Path):
    raw = np.asarray(Image.open(label_path), dtype=np.uint8)

    lut = np.full(256, 255, dtype=np.uint8)
    for old_id, new_id in FLAIR_TO_6.items():
        lut[old_id] = new_id

    converted = lut[raw]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(converted).save(output_path)

    counts = np.bincount(converted[converted != 255], minlength=len(CLASS_NAMES))
    return counts


def main():
    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(f"找不到影像資料夾: {IMAGE_ROOT}")
    if not LABEL_ROOT.exists():
        raise FileNotFoundError(f"找不到標記資料夾: {LABEL_ROOT}")

    labels = sorted(LABEL_ROOT.rglob("MSK_*.tif"))
    images, image_index = build_image_index()

    print(f"Images found: {len(images):,}")
    print(f"Labels found: {len(labels):,}")
    print("Mapping revision: v5_shared_validation_lut")
    print("  8 brushwood -> Shrub")
    print("  17 ligneous -> Ignore")
    print("  unmapped source IDs -> Ignore (255)")

    if len(images) != len(labels):
        print("[WARNING] 影像與標記數量不同，會依檔名實際配對。")

    domains = sorted({get_domain(p) for p in labels})
    splits = split_domains(domains)

    print("\nDomain split:")
    for split, values in splits.items():
        print(f"  {split}: {sorted(values)}")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    writers = {}
    files = {}

    for split in ["train", "val", "test"]:
        f = open(
            MANIFEST_DIR / f"{split}.csv",
            "w",
            newline="",
            encoding="utf-8-sig",
        )
        writer = csv.writer(f)
        writer.writerow(["image", "mask", "domain"])
        files[split] = f
        writers[split] = writer

    matched = 0
    missing = 0
    split_counts = {"train": 0, "val": 0, "test": 0}
    pixel_counts = {
        split: np.zeros(len(CLASS_NAMES), dtype=np.int64)
        for split in split_counts
    }

    try:
        for label_path in tqdm(labels, desc="Converting FLAIR masks"):
            key = label_path.stem.replace("MSK_", "")
            image_path = image_index.get(key)

            if image_path is None:
                missing += 1
                continue

            domain = get_domain(label_path)
            split = next(
                name
                for name, ds in splits.items()
                if domain in ds
            )

            rel = label_path.relative_to(LABEL_ROOT)
            out_path = (
                OUTPUT_MASK_ROOT
                / rel.parent
                / f"{label_path.stem}.png"
            )

            mask_class_counts = convert_mask(label_path, out_path)
            pixel_counts[split] += mask_class_counts

            writers[split].writerow([
                str(image_path),
                str(out_path),
                domain,
            ])

            matched += 1
            split_counts[split] += 1

    finally:
        for f in files.values():
            f.close()

    print("\nFinished")
    print(f"Matched: {matched:,}")
    print(f"Missing image: {missing:,}")
    print(f"Output masks: {OUTPUT_MASK_ROOT}")
    print(f"Manifests: {MANIFEST_DIR.resolve()}")

    for split, count in split_counts.items():
        counts = pixel_counts[split]
        total = int(counts.sum())
        shrub_count = int(counts[3])
        shrub_pct = 100.0 * shrub_count / total if total else 0.0
        print(f"{split}: {count:,} images")
        print(f"  class pixels: {counts.tolist()}")
        print(f"  Shrub pixels: {shrub_count:,} ({shrub_pct:.4f}% of mapped pixels)")
        if split in {"train", "val"} and shrub_count == 0:
            raise RuntimeError(
                f"{split} split has no Shrub pixels after mapping. "
                "Do not start training until the class mapping/data is corrected."
            )


if __name__ == "__main__":
    main()
