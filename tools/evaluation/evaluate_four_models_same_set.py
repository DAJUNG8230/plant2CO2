"""Score four sets of full-resolution class-ID PNGs on the same GT (NumPy, Pillow)."""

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
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("Bare Soil", "Other Non-Veg", "Herbaceous", "Shrub", "Trees", "Cultivated")
MODELS = ("unet", "deeplab", "pspnet", "segformer")
RAW_IDS = ((4,), (1, 3, 5, 13, 18), (10,), (8,), (6, 7), (9, 11))


def six_class_mask(path):
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim != 2 or mask.dtype.kind not in "ui":
        raise ValueError(f"Expected a single-channel indexed mask: {path}")
    return mask


def ratio(n, d):
    return np.divide(n, d, out=np.full(np.shape(n), np.nan), where=d != 0)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in MODELS:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--pred", action="append", default=[], metavar="NAME=DIR",
                        help="Additional or individual model, repeatable")
    parser.add_argument("--raw-pred", action="append", default=[], metavar="NAME",
                        help="Prediction contains original FLAIR IDs 1..19, not logits indices")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gt-encoding", choices=("six-class", "raw-flair"), default="six-class")
    parser.add_argument("--gsd-cm", type=float, help="Optional uniform GSD of original-resolution masks")
    args = parser.parse_args()
    if args.gsd_cm is not None and not (np.isfinite(args.gsd_cm) and args.gsd_cm > 0):
        parser.error("--gsd-cm must be positive and finite")
    models = {name: getattr(args, name) for name in MODELS if getattr(args, name) is not None}
    for spec in args.pred:
        name, separator, directory = spec.partition("=")
        if not separator or not name or name in models:
            parser.error("--pred requires unique NAME=DIR")
        models[name] = Path(directory)
    if not models or not set(args.raw_pred).issubset(models):
        parser.error("Supply models, and ensure every --raw-pred name exists")
    if args.cases < 0:
        parser.error("--cases must be nonnegative")
    gt_files = sorted(p for p in args.gt.iterdir() if p.is_file() and p.suffix.lower()==".png")
    expected = {p.name for p in gt_files}
    if not expected:
        parser.error("No GT PNGs")
    for name in models:
        files = {p.name for p in models[name].iterdir() if p.is_file() and p.suffix.lower()==".png"}
        if files != expected:
            raise ValueError(f"{name}: missing={sorted(expected-files)}, extra={sorted(files-expected)}")
    cms = {name: np.zeros((6, 7), dtype=np.int64) for name in models}
    audit, areas, prediction_audit = [], [], []
    for path in gt_files:
        gt = six_class_mask(path)
        if args.gt_encoding=="raw-flair":
            mapped = np.full(gt.shape, 255, dtype=np.uint8)
            for index, codes in enumerate(RAW_IDS):
                mapped[np.isin(gt,codes)] = index
            gt = mapped
        if not np.isin(gt, (0,1,2,3,4,5,255)).all():
            raise ValueError(f"Unexpected GT ID: {path}")
        valid = gt != 255
        truth = gt[valid].astype(np.int64)
        audit.append(dict(image=path.name,valid_pixels=truth.size,gt_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for name, matrix in cms.items():
            pred = prediction(models[name]/path.name, name in args.raw_pred)
            if pred.shape != gt.shape or pred.max() > 6:
                raise ValueError(f"Unexpected prediction size or class ID: {name}/{path.name}")
            prediction_audit.append(dict(model=name, image=path.name,
                sha256=hashlib.sha256((models[name]/path.name).read_bytes()).hexdigest()))
            if not truth.size:
                continue
            labels = pred[valid]
            matrix += np.bincount(7*truth + labels,minlength=42).reshape(6,7)
            ref, est = int((truth>=2).sum()), int(((labels>=2)&(labels<6)).sum())
            error = est-ref
            row = dict(model=name,image=path.name,valid_pixels=truth.size,gt_veg_px=ref,
                       pred_veg_px=est,error_px=error,coverage_error_pp=100*error/truth.size)
            if args.gsd_cm is not None:
                row["error_m2"] = error*(args.gsd_cm/100)**2
            areas.append(row)
    if not areas:
        raise ValueError("All GT pixels are Ignore")
    per_class, summary = [], []
    for name, cm in cms.items():
        tp, support, predicted = cm.diagonal(), cm.sum(1), cm.sum(0)[:6]
        values = dict(IoU=ratio(tp,support+predicted-tp),Dice=ratio(2*tp,support+predicted),
                      Precision=ratio(tp,predicted),Recall=ratio(tp,support))
        for i, label in enumerate(CLASSES):
            row = {"model":name,"class_id":i,"class":label,"gt_px":support[i],"pred_px":predicted[i], "TP":tp[i],"FP":predicted[i]-tp[i],"FN":support[i]-tp[i]}
            row.update({key:v[i] for key,v in values.items()})
            per_class.append(row)
        # Macro average over GT-supported classes. No predicted positives => precision 0 for the macro.
        supported = support > 0
        row = {"model":name}
        for key, v in values.items():
            row["macro_"+key] = float(np.nan_to_num(v[supported]).mean())
        veg_tp = cm[2:,2:6].sum()
        rows = [r for r in areas if r["model"]==name]
        row.update(pixel_accuracy=tp.sum()/cm.sum(),vegetation_mIoU=np.nanmean(values["IoU"][2:]),
                   binary_vegetation_IoU=ratio(veg_tp,veg_tp+cm[:2,2:6].sum()+(cm[2:,:2].sum()+cm[2:,6].sum())).item(),
                   coverage_MAE_pp=np.mean([abs(r["coverage_error_pp"]) for r in rows]),
                   mean_abs_area_error_px=np.mean([abs(r["error_px"]) for r in rows]),
                   net_area_error_px=sum(r["error_px"] for r in rows))
        if args.gsd_cm is not None:
            row["mean_abs_area_error_m2"] = row["mean_abs_area_error_px"]*(args.gsd_cm/100)**2
        summary.append(row)
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/"model_summary.csv",summary)
    write_csv(args.out/"per_class_metrics.csv",per_class)
    write_csv(args.out/"area_errors.csv",areas)
    write_csv(args.out/"image_manifest.csv",audit)
    write_csv(args.out/"prediction_manifest.csv",prediction_audit)
    for filename, data in [
        ("confusion_matrices.json",{"rows":"GT","columns":"prediction","classes":CLASSES,"prediction_columns":list(CLASSES)+["Unmapped"],
                                   "models":{k:v.tolist() for k,v in cms.items()}}),
        ("evaluation_config.json",{"split":"common validation","images":len(audit),
          "valid_images":sum(r["valid_pixels"]>0 for r in audit),"valid_pixels":sum(r["valid_pixels"] for r in audit),
          "case_count":args.cases if args.images else 0,"case_seed":args.seed,"case_selection":"GT-only round-robin Shrub,Herbaceous,Trees,Cultivated without replacement","gt_encoding":args.gt_encoding,"models":{k:str(v.resolve()) for k,v in models.items()},"raw_prediction_models":args.raw_pred,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"raw_flair_ids_by_target_class":RAW_IDS,"ignore":255,"gsd_cm":args.gsd_cm,
          "macro":"GT-supported classes; undefined precision counted as zero in macro, NaN per class",
          "rate_units":"0 to 1; coverage_error_pp is percentage points"})]:
        (args.out/filename).write_text(json.dumps(data,indent=2),encoding="utf-8")
    if args.images and args.cases:
        make_cases(args, gt_files, models)
    print(f"Scored {len(summary)} models. Results: {args.out}")



PALETTE = np.array([[192,157,108],[140,145,151],[168,207,84],[235,165,55],
                    [39,112,68],[167,123,193],[230,40,180]], dtype=np.uint8)

def mapped_gt(path, encoding):
    mask = six_class_mask(path)
    if encoding == "six-class":
        return mask
    mapped = np.full(mask.shape, 255, dtype=np.uint8)
    for index, codes in enumerate(RAW_IDS):
        mapped[np.isin(mask, codes)] = index
    return mapped


def prediction(path, raw=False):
    mask = six_class_mask(path)
    if not raw:
        if not np.isin(mask, [0,1,2,3,4,5,6]).all():
            raise ValueError(f"Prediction must use IDs 0..6: {path}")
        return mask
    if not np.isin(mask, np.arange(1,20)).all():
        raise ValueError(f"Raw prediction must contain original FLAIR IDs 1..19: {path}")
    mapped = np.full(mask.shape, 6, dtype=np.uint8)
    for index, codes in enumerate(RAW_IDS):
        mapped[np.isin(mask,codes)] = index
    return mapped


def color_mask(mask):
    result = np.full((*mask.shape,3), 80, dtype=np.uint8)
    valid = mask != 255
    result[valid] = PALETTE[mask[valid]]
    return result


def make_cases(args, gt_files, models):
    from PIL import ImageDraw, ImageFont
    rng = np.random.default_rng(args.seed)
    candidates = []
    for path in gt_files:
        gt = mapped_gt(path,args.gt_encoding)
        if (gt != 255).any():
            candidates.append((path, set(np.unique(gt))))
    if len(candidates) < args.cases:
        raise ValueError(f"Need {args.cases} valid images; found {len(candidates)}")
    # GT-only selection, round-robin vegetation classes, seeded and without duplicates.
    selected, used = [], set()
    for index in range(args.cases):
        target = (3,2,4,5)[index % 4]
        pool = [(p,ids) for p,ids in candidates if p.name not in used and target in ids]
        reason = f"GT contains {CLASSES[target]}"
        if not pool:
            pool = [(p,ids) for p,ids in candidates if p.name not in used]
            reason = "fallback: remaining valid GT"
        path, _ = pool[int(rng.integers(len(pool)))]
        selected.append((path,reason))
        used.add(path.name)
    destination = args.out/"error_comparisons_20"
    destination.mkdir(exist_ok=False)
    font = ImageFont.truetype("DejaVuSans.ttf",17)
    small = ImageFont.truetype("DejaVuSans.ttf",14)
    manifest = []
    thumbs = []
    for number,(path,reason) in enumerate(selected,1):
        gt = mapped_gt(path,args.gt_encoding)
        valid = gt != 255
        with Image.open(args.images/path.name) as image:
            rgb = np.asarray(image.convert("RGB"))
        if rgb.shape[:2] != gt.shape:
            raise ValueError(f"RGB/GT shape mismatch: {path.name}")
        base = (rgb.astype(float)*0.55).astype(np.uint8)
        base[~valid] = 80
        width, height, heading = 420,420,52
        canvas = Image.new("RGB",(3*width,(len(models)+1)*(height+heading)+65),"white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10,8),f"Case {number:02d} | {path.stem}",font=font,fill="black")
        draw.text((10,33),reason+" | GT-only selection | seed="+str(args.seed),font=small,fill="black")
        def panel(array,row,col,title):
            x,y = col*width,65+row*(height+heading)
            draw.text((x+8,y+6),title,font=small,fill="black")
            image = Image.fromarray(array).resize((width,height),Image.Resampling.NEAREST)
            canvas.paste(image,(x,y+heading))
        panel(rgb,0,0,"Original RGB")
        panel(color_mask(gt),0,1,"GT | gray = ignore")
        legend = Image.new("RGB",(width,height),"white")
        ld = ImageDraw.Draw(legend)
        lines = ["Six-class GT / prediction palette"]
        for i,name in enumerate(CLASSES):
            ld.rectangle((12,42+i*27,32,60+i*27),fill=tuple(PALETTE[i]))
            ld.text((42,42+i*27),str(i)+" "+name,font=small,fill="black")
        lines += ["Full-class error: red = wrong", "Shrub: green = TP, orange = FP", "blue = FN, gray = GT ignore", "Unmapped prediction ID 6 counts as error"]
        ld.text((12,12),lines[0],font=small,fill="black")
        for i,line in enumerate(lines[1:]):
            ld.text((12,230+i*28),line,font=small,fill="black")
        panel(np.asarray(legend),0,2,"Shared legend")
        for row,(name,directory) in enumerate(models.items(),1):
            pred = prediction(directory/path.name,name in args.raw_pred)
            displayed = pred.copy(); displayed[~valid] = 255
            error = base.copy(); error[valid & (pred != gt)] = [225,45,55]
            shrub = base.copy()
            tp = valid & (gt==3) & (pred==3)
            fp = valid & (gt!=3) & (pred==3)
            fn = valid & (gt==3) & (pred!=3)
            shrub[tp] = [30,190,90]; shrub[fp] = [250,150,25]; shrub[fn] = [35,120,245]
            union = int((tp|fp|fn).sum())
            iou = float(tp.sum()/union) if union else float("nan")
            panel(color_mask(displayed),row,0,name+" | Prediction")
            panel(error,row,1,"Full-class error | wrong="+str(int((valid & (pred!=gt)).sum())))
            panel(shrub,row,2,f"Shrub IoU={iou:.3f} | TP {tp.sum()} FP {fp.sum()} FN {fn.sum()}")
            manifest.append(dict(case=number,image=path.name,reason=reason,model=name,
                                 shrub_TP=int(tp.sum()),shrub_FP=int(fp.sum()),shrub_FN=int(fn.sum()),shrub_IoU=iou))
        filename = f"case_{number:02d}.png"
        canvas.save(destination/filename)
        thumb = canvas.copy(); thumb.thumbnail((252,590)); thumbs.append(thumb)
    write_csv(args.out/"selected_cases.csv",manifest)
    contact = Image.new("RGB",(5*252,4*590),"#dddddd")
    for i,thumb in enumerate(thumbs):
        contact.paste(thumb,((i%5)*252,(i//5)*590))
    contact.save(args.out/"contact_sheet.jpg",quality=90)


if __name__=="__main__":
    main()
