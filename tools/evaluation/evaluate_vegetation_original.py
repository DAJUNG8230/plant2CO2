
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
import sys
import argparse
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description="依植被／非植被人工標註評估網站模型")
parser.add_argument("project", type=Path)
parser.add_argument('data/datasets/dataset', type=Path, help="images/ 與 masks/；遮罩採網站六類 ID，255 忽略")
parser.add_argument("--model", default="segformer")
parser.add_argument("--loveda", action="store_true", help="6 森林、7 農地；排除未標註與混合背景")
args = parser.parse_args()
sys.path.insert(0, str(args.project.resolve()))
from inference import predict_with_model, VEGETATION_CLASS_IDS

counts = np.zeros(4, dtype=np.int64)
images = sorted((args.dataset / "images").glob("*"))
if not images:
    raise ValueError("無測試影像")
used = 0
for path in images:
    truth = np.asarray(Image.open(args.dataset / "masks" / (path.stem + ".png")))
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if args.loveda:
        if truth.ndim != 2 or truth.max() > 7:
            raise ValueError(f"LoveDA 標註格式錯誤 {path.name}")
        truth = np.array([255, 255, 1, 1, 1, 0, 4, 5], dtype=np.uint8)[truth]
    if truth.shape != rgb.shape[:2] or not np.isin(truth, [0,1,2,3,4,5,255]).all():
        raise ValueError(f"標註尺寸或類別不符 {path.name}")
    valid = truth != 255
    if not valid.any():
        continue
    pred = predict_with_model(rgb, args.model)
    expected = np.isin(truth[valid], VEGETATION_CLASS_IDS)
    actual = np.isin(pred[valid], VEGETATION_CLASS_IDS)
    counts += np.bincount(expected.astype(int)*2 + actual, minlength=4)
    used += 1
tn, fp, fn, tp = counts
print(f"{args.model} images={used}/{len(images)} TN={tn} FP={fp} FN={fn} TP={tp}")
for key, numerator, denominator in [
    ("Accuracy", tp+tn, sum(counts)), ("IoU", tp, tp+fp+fn),
    ("Precision", tp, tp+fp), ("Recall", tp, tp+fn)]:
    print(key, numerator / denominator if denominator else "N/A")
