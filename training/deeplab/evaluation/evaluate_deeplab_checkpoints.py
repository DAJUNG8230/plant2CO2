"""Evaluate existing DeepLabV3+ ResNet50 6-class checkpoints on ONE manifest.

Example (project root):
  python training/deeplab/evaluation/evaluate_deeplab_checkpoints.py ^
    --manifest flair_manifests_paper\val.csv ^
    --weights models\deeplabv3plus_best.pth outputs_training_v5_level2\best_model.pth ^
    --output outputs_training_paper\deeplab_common_eval

Requires: torch, segmentation_models_pytorch, Pillow, numpy; rasterio for TIFF.
Only load checkpoints you trust. Does not modify checkpoints or masks.
"""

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
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

NAMES = ["Bare Soil", "Other Non-Veg", "Herbaceous", "Shrub", "Trees", "Cultivated"]
VEG = (2, 3, 4, 5)
N = 6
IGNORE = 255


def csv_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"image", "mask"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must have image,mask columns: {path}")
        data = []
        for idx, row in enumerate(reader, start=2):
            image, mask = Path(row["image"]), Path(row["mask"])
            if not image.is_absolute():
                image = Path.cwd() / image
            if not mask.is_absolute():
                mask = Path.cwd() / mask
            if not image.is_file() or not mask.is_file():
                raise FileNotFoundError(f"Manifest row {idx}: {image} | {mask}")
            data.append((image, mask))
    if not data:
        raise ValueError("Manifest contains no images")
    return data


def load_rgb(path):
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio
        except ImportError as exc:
            raise RuntimeError("TIFF requires rasterio: pip install rasterio") from exc
        with rasterio.open(path) as src:
            if src.count < 3:
                raise ValueError(f"Expected RGB bands: {path}")
            rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        return Image.fromarray(rgb, "RGB")
    with Image.open(path) as im:
        return im.convert("RGB")


def read_pair(image_path, mask_path, size, torch):
    # Matches train_paper.py validation: independent 512x512 BILINEAR RGB,
    # nearest-neighbor label resize, to_tensor RGB in [0,1], no normalization.
    im = load_rgb(image_path).resize((size, size), Image.Resampling.BILINEAR)
    with Image.open(mask_path) as raw_mask:
        labels = np.asarray(raw_mask.resize((size, size), Image.Resampling.NEAREST), dtype=np.int64).copy()
    unique = np.unique(labels)
    invalid = unique[~(((unique >= 0) & (unique < N)) | (unique == IGNORE))]
    if len(invalid):
        raise ValueError(f"Invalid mask IDs {invalid.tolist()} in {mask_path}")
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    inp = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0)
    return inp, labels


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_from_file(path, torch, smp, device):
    # --weights are user-controlled trusted local files. Some legacy checkpoints
    # store numpy/scalars beyond tensors; use weights_only fallback only locally.
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Checkpoint cannot be loaded safely: {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Not a state_dict or checkpoint dict: {path}")
    state = obj.get("model_state_dict", obj.get("state_dict", obj))
    if not isinstance(state, dict):
        raise ValueError("Invalid state dict")
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    for metadata_key in ("num_classes",):
        if metadata_key in obj and int(obj[metadata_key]) != N:
            raise ValueError(f"{metadata_key}={obj[metadata_key]}, expected 6")
    model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=N)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    meta = {k: obj.get(k) for k in ("epoch", "best_miou", "encoder", "num_classes", "image_size", "loss", "class_names")
            if k in obj and isinstance(obj[k], (str, int, float, list))}
    return model, meta


def metrics(cm):
    cm = cm.astype(np.float64)
    gt, pred, tp = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    union = gt + pred - tp
    iou = np.divide(tp, union, out=np.full(N, np.nan), where=union > 0)
    dice = np.divide(2 * tp, gt + pred, out=np.full(N, np.nan), where=(gt + pred) > 0)
    precision = np.divide(tp, pred, out=np.full(N, np.nan), where=pred > 0)
    recall = np.divide(tp, gt, out=np.full(N, np.nan), where=gt > 0)
    # NaN means absent class, not a true zero.
    safe_avg = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
    vegtp = cm[np.ix_(VEG, VEG)].sum()
    vegfp = cm[np.ix_((0, 1), VEG)].sum()
    vegfn = cm[np.ix_(VEG, (0, 1))].sum()
    vgt = gt[list(VEG)].sum()
    vpred = pred[list(VEG)].sum()
    total = cm.sum()
    bden = vegtp + vegfp + vegfn
    r = {
        "miou_all": safe_avg(iou),
        "miou_vegetation": safe_avg(iou[list(VEG)]),
        "macro_dice": safe_avg(dice),
        "overall_accuracy": float(tp.sum()/total) if total else float("nan"),
        "binary_vegetation_iou": float(vegtp/bden) if bden else float("nan"),
        "binary_vegetation_f1": float(2*vegtp/(2*vegtp+vegfp+vegfn)) if (2*vegtp+vegfp+vegfn) else float("nan"),
        "vegetation_coverage_gt": float(vgt/total) if total else float("nan"),
        "vegetation_coverage_pred": float(vpred/total) if total else float("nan"),
        "vegetation_coverage_bias_pp": float((vpred-vgt)/total*100) if total else float("nan"),
        "evaluated_pixels": int(total),
    }
    for i, name in enumerate(NAMES):
        key = name.lower().replace(" ", "_").replace("-", "_")
        r[key+"_iou"] = float(iou[i])
        r[key+"_dice"] = float(dice[i])
        r[key+"_precision"] = float(precision[i])
        r[key+"_recall"] = float(recall[i])
        r[key+"_gt_pixels"] = int(gt[i])
        r[key+"_pred_pixels"] = int(pred[i])
        r[key+"_fp_pixels"] = int(pred[i]-tp[i])
        r[key+"_fn_pixels"] = int(gt[i]-tp[i])
        r[key+"_area_bias_pct"] = float((pred[i]-gt[i])/gt[i]*100) if gt[i] else float("nan")
    return r


def write_dicts(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for record in records for k in record)))
        writer.writeheader()
        writer.writerows(records)



def make_word_tables(records, destination):
    good = [r for r in records if r.get("status") == "ok"]
    if not good:
        return
    fields = [("裸地", "bare_soil_iou"), ("其他非植被", "other_non_veg_iou"),
              ("草本", "herbaceous_iou"), ("灌木", "shrub_iou"),
              ("樹木", "trees_iou"), ("栽培植被", "cultivated_iou")]
    cols1 = fields
    cols2 = [("六類 mIoU", "miou_all"), ("Macro Dice/F1", "macro_dice"),
             ("OA", "overall_accuracy"), ("植被四類 mIoU", "miou_vegetation"),
             ("二元植被 IoU", "binary_vegetation_iou")]
    def table(cols):
        lines = ["| 權重 | " + " | ".join(t for t, _ in cols) + " |",
                 "|---|" + "---:|" * len(cols)]
        tops = {k: max(r[k] for r in good if math.isfinite(r[k]))
                for _, k in cols if any(math.isfinite(r[k]) for r in good)}
        for r in good:
            values = []
            for _, key in cols:
                v = r[key]
                txt = f"{v*100:.2f}" if math.isfinite(v) else "—"
                if math.isfinite(v) and math.isclose(v, tops.get(key, float('inf')), rel_tol=1e-10):
                    txt = f"**{txt}**"
                values.append(txt)
            lines.append("| " + Path(r["checkpoint"]).parent.name + "/" + Path(r["checkpoint"]).name + " | " + " | ".join(values) + " |")
        return "\n".join(lines)
    body = ("# DeepLabV3+ 同資料重評結果（百分比 %）\n\n"
            "注意：所有權重均使用本次指定的同一 Manifest 評估；僅代表該資料上的比較，"
            "若曾參與權重選擇，不能當作獨立測試集。粗體是同一評估資料中該欄最高值。\n\n"
            "## 表一　六類 IoU\n\n" + table(cols1) + "\n\n"
            "## 表二　整體指標\n\n" + table(cols2) + "\n\n"
            "Macro Dice 為六類各自 Dice 取平均，OA 為正確像素/有效像素。\n")
    (destination / "論文表格_重評結果.md").write_text(body, encoding="utf-8")

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True, help="CSV with image,mask paths, e.g. flair_manifests_paper/val.csv")
    p.add_argument("--weights", type=Path, nargs="+", required=True, help="One or more local .pth files")
    p.add_argument("--output", type=Path, default=Path('runs/deeplab/outputs_training_paper/deeplab_common_eval'))
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = p.parse_args(argv)
    if args.size != 512:
        p.error("Only the project's documented 512x512 validation transform is supported here")
    import torch
    import segmentation_models_pytorch as smp
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA was requested but is unavailable")
    pairs = csv_rows(args.manifest)
    weights = list(dict.fromkeys(x.resolve() for x in args.weights))
    missing = [str(x) for x in weights if not x.is_file()]
    if missing:
        p.error("Missing checkpoint files: " + ", ".join(missing))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "eval_config.json").write_text(json.dumps({
        "manifest": str(args.manifest.resolve()), "manifest_sha256": hash_file(args.manifest),
        "pairs": len(pairs), "size": args.size, "device": str(device),
        "ignore_index": IGNORE, "class_names": NAMES,
        "preprocessing": "train_paper.py val: RGB bilinear resize 512; mask nearest resize 512; no RGB normalization",
        "warning": "Validation set results only; not an independent test unless held out of all training and checkpoint selection",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    results = []
    for weight in weights:
        print(f"\n[MODEL] {weight}", flush=True)
        record = {"checkpoint": str(weight), "sha256": hash_file(weight)}
        try:
            model, meta = model_from_file(weight, torch, smp, device)
            cm = np.zeros((N, N), dtype=np.int64)
            with torch.inference_mode():
                for i, (image_path, mask_path) in enumerate(pairs, 1):
                    x, y = read_pair(image_path, mask_path, args.size, torch)
                    out = model(x.to(device)).argmax(dim=1)[0].cpu().numpy()
                    keep = (y != IGNORE)
                    values = N * y[keep] + out[keep]
                    cm += np.bincount(values, minlength=N * N).reshape(N, N)
                    if i % 250 == 0 or i == len(pairs):
                        print(f"  {i}/{len(pairs)}", flush=True)
            record.update({"status": "ok", "epoch": meta.get("epoch", ""), **metrics(cm)})
            name = f"checkpoint_{len(results)+1:02d}_confusion_matrix.csv"
            with (args.output / name).open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["GT / Pred", *NAMES])
                for i, classname in enumerate(NAMES):
                    writer.writerow([classname, *cm[i].tolist()])
            record["confusion_matrix_path"] = name
            (args.output / f"checkpoint_{len(results)+1:02d}_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            del model
            if device.type == "cuda": torch.cuda.empty_cache()
        except Exception as exc:
            record.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            print(f"  FAILED: {record['error']}", file=sys.stderr)
        results.append(record)
        write_dicts(args.output / "deeplab_metrics_all.csv", results)
    make_word_tables(results, args.output)
    print("\nSaved:", (args.output / "deeplab_metrics_all.csv").resolve(), flush=True)
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
