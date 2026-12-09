"""Shared-valid-pixel evaluation and controlled GT scenario comparison.

Requires an explicit manifest; never selects a new subset to match old scores.
Use --pred MODEL=DIR for existing single-channel ID masks, or --infer for the
four currently deployed weights. A run directory must not already exist.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from project_paths import configure_imports
configure_imports()
from carbon_calculation import calculate_scenario
from evaluate_four_models_same_set import mapped_gt, six_class_mask, ratio

NAMES = ('Bare Soil', 'Other Non-Veg', 'Herbaceous', 'Shrub', 'Trees', 'Cultivated')
MODELS = ('unet', 'deeplabv3plus', 'pspnet', 'segformer')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def confusion(gt, pred):
    if gt.ndim != 2 or gt.shape != pred.shape:
        raise ValueError('GT/Prediction dimensions must match at original resolution')
    if not np.isin(gt, [0, 1, 2, 3, 4, 5, 255]).all():
        raise ValueError('GT must be six-class IDs 0..5 or Ignore=255')
    if not np.isin(pred, range(7)).all():
        raise ValueError('Prediction must be IDs 0..5; optional ID6 is unmapped/error, never Ignore')
    valid = gt != 255
    return np.bincount(7 * gt[valid].astype(np.int64) + pred[valid], minlength=42).reshape(6, 7)


def scores(cm, policy='gt_supported'):
    tp = np.diag(cm)
    gt, pred = cm.sum(1), cm.sum(0)[:6]
    union = gt + pred - tp
    per_class = dict(iou=ratio(tp, union), dice=ratio(2 * tp, gt + pred),
                     precision=ratio(tp, pred), recall=ratio(tp, gt))
    included = gt > 0 if policy == 'gt_supported' else union > 0
    summary = {f'macro_{key}': float(np.nan_to_num(value[included]).mean()) if included.any() else None
               for key, value in per_class.items()}
    binary_tp = cm[2:, 2:6].sum()
    binary_fp = cm[:2, 2:6].sum()
    binary_fn = cm[2:, :2].sum() + cm[2:, 6].sum()
    summary.update(pixel_accuracy=float(tp.sum()/cm.sum()) if cm.sum() else None,
                   binary_vegetation_iou=float(ratio(binary_tp, binary_tp + binary_fp + binary_fn)),
                   valid_pixels=int(cm.sum()), macro_policy=policy,
                   gt_supported_classes=int((gt > 0).sum()))
    return per_class, summary


def error_summary(errors):
    errors = np.asarray(errors, dtype=float)
    return dict(mae=float(np.abs(errors).mean()), rmse=float(np.sqrt((errors ** 2).mean())),
                median_absolute_error=float(np.median(np.abs(errors))),
                mean_bias=float(errors.mean()), total_bias=float(errors.sum()))


def path_from(value, parent):
    path = Path(value)
    return path if path.is_absolute() else parent / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True, help='CSV: image,mask; optional gsd_m,gsd_source,scale_verified')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pred', action='append', default=[], help='MODEL=directory of ID masks with same basename as GT')
    parser.add_argument('--infer', action='store_true', help='Run all four existing deployed models; does not train')
    parser.add_argument('--gt-encoding', choices=['six-class', 'raw-flair'], required=True)
    parser.add_argument('--macro-policy', choices=['gt_supported', 'union'], default='gt_supported')
    parser.add_argument('--coefficient', type=float, default=.4, help='Hypothetical scenario coefficient, not measured carbon')
    args = parser.parse_args()
    with args.manifest.open(encoding='utf-8-sig') as stream:
        manifest = list(csv.DictReader(stream))
    if not manifest or any(not r.get('image') or not r.get('mask') for r in manifest):
        parser.error('Manifest needs image and mask paths')
    pairs = [(path_from(r['image'], args.manifest.parent), path_from(r['mask'], args.manifest.parent)) for r in manifest]
    if len({str(mask.resolve()) for _, mask in pairs}) != len(pairs):
        parser.error('Duplicate GT entries are not allowed')
    if args.infer and args.pred:
        parser.error('Choose --infer or --pred, not both')
    predictions = {}
    for spec in args.pred:
        name, sep, folder = spec.partition('=')
        if not sep or not name or name in predictions:
            parser.error('Use unique MODEL=DIR')
        predictions[name] = Path(folder)
    if not args.infer and not predictions:
        parser.error('Supply predictions or --infer')
    for image, mask in pairs:
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f'Missing image or GT: {image}, {mask}')
    metadata = {}
    if args.infer:
        import inference
        for model in MODELS:
            path = inference._get_model_path(model)
            if path is None:
                raise FileNotFoundError(f'Missing complete deployed checkpoint: {model}')
            files = [path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file())
            metadata[model] = dict(version='best', files={str(p): sha256(p) for p in files})
            predictions[model] = None
    args.out.mkdir(parents=True, exist_ok=False)
    matrices = {name: np.zeros((6, 7), dtype=np.int64) for name in predictions}
    per_image, counts_rows, audit = [], [], []
    scale_errors = []
    for i, (row, (image, mask)) in enumerate(zip(manifest, pairs)):
        gt = mapped_gt(mask, args.gt_encoding)
        with Image.open(image) as source:
            if (source.height, source.width) != gt.shape:
                raise ValueError(f'Image/GT size mismatch: {image}')
        scaled = row.get('scale_verified', '').lower() in ('true', '1', 'yes') and bool(row.get('gsd_source'))
        gsd = float(row['gsd_m']) if scaled and row.get('gsd_m') else None
        if gsd is not None and (not np.isfinite(gsd) or gsd <= 0):
            raise ValueError('Invalid GSD')
        if gsd is None:
            scale_errors.append(str(mask))
        truth_count = np.bincount(gt[gt != 255], minlength=6)
        audit.append(dict(image=str(image), mask=str(mask), image_sha256=sha256(image), gt_sha256=sha256(mask),
                          valid_pixels=int(truth_count.sum()), gsd_m=gsd, gsd_source=row.get('gsd_source', ''), scale_verified=gsd is not None))
        for name, folder in predictions.items():
            if args.infer:
                result = inference.analyze_image(image, args.out, f'{i:06d}', (gsd or .2)*100, args.coefficient, name)
                pred_path = args.out / result['class_id_mask_filename']
            else:
                pred_path = folder / mask.name
            pred = six_class_mask(pred_path)
            cm = confusion(gt, pred)
            matrices[name] += cm
            valid_n = int(cm.sum())
            estimated = cm.sum(0)[:6]
            ref_veg, est_veg = int(truth_count[2:].sum()), int(estimated[2:].sum())
            entry = dict(model=name, image=str(image), gt_path=str(mask), prediction_path=str(pred_path), valid_pixels=valid_n, gt_veg_px=ref_veg, pred_veg_px=est_veg,
                         error_px=est_veg-ref_veg, coverage_error_pp=100*(est_veg-ref_veg)/valid_n if valid_n else None,
                         gt_area_m2=None, pred_area_m2=None, area_error_m2=None, abs_area_error_m2=None, relative_area_bias=None,
                         gt_scenario_kg_co2e_year=None, pred_scenario_kg_co2e_year=None, scenario_error_kg_co2e_year=None,
                         relative_scenario_bias=None, abs_scenario_error_kg_co2e_year=None, coefficient=args.coefficient, coefficient_status='hypothetical',
                         prediction_sha256=sha256(pred_path))
            if gsd is not None:
                gt_scenario = calculate_scenario(ref_veg, gsd*100, args.coefficient)
                pred_scenario = calculate_scenario(est_veg, gsd*100, args.coefficient)
                a, b = gt_scenario['vegetation_area_m2'], pred_scenario['vegetation_area_m2']
                c, d = gt_scenario['annual_scenario_estimate_kg_co2e'], pred_scenario['annual_scenario_estimate_kg_co2e']
                entry.update(gt_area_m2=a, pred_area_m2=b, area_error_m2=b-a, abs_area_error_m2=abs(b-a),
                             relative_area_bias=(b-a)/a if a else None,
                             gt_scenario_kg_co2e_year=c, pred_scenario_kg_co2e_year=d,
                             scenario_error_kg_co2e_year=d-c, relative_scenario_bias=(d-c)/c if c else None,
                             abs_scenario_error_kg_co2e_year=abs(d-c))
            for class_id in range(6):
                counts_rows.append(dict(model=name, image=str(image), class_id=class_id, class_name=NAMES[class_id],
                                        gt_pixels=int(truth_count[class_id]), pred_pixels=int(estimated[class_id]),
                                        pixel_bias=int(estimated[class_id]-truth_count[class_id]),
                                        gt_area_m2=float(truth_count[class_id]*gsd**2) if gsd else None,
                                        pred_area_m2=float(estimated[class_id]*gsd**2) if gsd else None))
            per_image.append(entry)
    per_class, summaries, carbon_summary = [], [], []
    for name, cm in matrices.items():
        values, summary = scores(cm, args.macro_policy)
        rows = [r for r in per_image if r['model'] == name and r['valid_pixels']]
        if not rows:
            raise ValueError('All images have Ignore-only GT')
        gt_veg_total, pred_veg_total = int(cm[2:].sum()), int(cm[:, 2:6].sum())
        summary.update(model=name, total_gt_vegetation_pixels=gt_veg_total, total_pred_vegetation_pixels=pred_veg_total,
                       net_vegetation_bias_pixels=pred_veg_total-gt_veg_total,
                       net_vegetation_relative_bias=(pred_veg_total-gt_veg_total)/gt_veg_total if gt_veg_total else None,
                       **{'coverage_'+key+'_pp': value for key, value in error_summary([r['coverage_error_pp'] for r in rows]).items()})
        # Summing per-image percentage-point errors is not a dataset coverage
        # bias. Keep that diagnostic explicitly named and pool pixel counts.
        summary['coverage_sum_image_errors_pp'] = summary.pop('coverage_total_bias_pp')
        summary['coverage_total_bias_pp'] = 100 * summary['net_vegetation_bias_pixels'] / summary['valid_pixels'] if summary['valid_pixels'] else None
        summaries.append(summary)
        for k in range(6):
            per_class.append(dict(model=name, class_id=k, class_name=NAMES[k], gt_pixels=int(cm[k].sum()),
                                  pred_pixels=int(cm[:, k].sum()), area_bias_px=int(cm[:, k].sum()-cm[k].sum()),
                                  **{key:float(v[k]) if np.isfinite(v[k]) else None for key, v in values.items()}))
        complete_scale = all(r['area_error_m2'] is not None for r in rows)
        if complete_scale:
            total_gt = sum(r['gt_area_m2'] for r in rows)
            total_error = sum(r['area_error_m2'] for r in rows)
            cs = dict(model=name, valid_images=len(rows), coefficient=args.coefficient, coefficient_status='hypothetical',
                      total_gt_area_m2=total_gt, total_pred_area_m2=sum(r['pred_area_m2'] for r in rows),
                      dataset_relative_bias=total_error/total_gt if total_gt else None,
                      mean_per_image_relative_bias=float(np.mean([r['relative_area_bias'] for r in rows if r['relative_area_bias'] is not None])) if any(r['gt_area_m2'] for r in rows) else None,
                      zero_gt_images=sum(not r['gt_veg_px'] for r in rows))
            cs.update({'area_'+key+'_m2':value for key,value in error_summary([r['area_error_m2'] for r in rows]).items()})
            cs.update({'scenario_'+key+'_kg_co2e_year':value for key,value in error_summary([r['scenario_error_kg_co2e_year'] for r in rows]).items()})
            carbon_summary.append(cs)
    write_csv(args.out/'common_validation_metrics.csv', summaries)
    write_csv(args.out/'per_class_metrics.csv', per_class)
    write_csv(args.out/'per_image_metrics.csv', per_image)
    write_csv(args.out/'gt_carbon_per_image.csv', per_image)
    write_csv(args.out/'gt_carbon_comparison.csv', counts_rows)
    write_csv(args.out/'gt_carbon_summary.csv', carbon_summary)
    write_csv(args.out/'image_manifest.csv', audit)
    (args.out/'confusion_matrices.json').write_text(json.dumps({name:cm.tolist() for name,cm in matrices.items()}, indent=2))
    (args.out/'run_provenance.json').write_text(json.dumps(dict(manifest_sha256=sha256(args.manifest),
        script_sha256=sha256(__file__), gt_encoding=args.gt_encoding, macro_policy=args.macro_policy,
        images=len(manifest), valid_images=sum(r['valid_pixels']>0 for r in audit),
        valid_pixels=sum(r['valid_pixels'] for r in audit), models=metadata,
        predictions_provenance='checkpoint hashes recorded' if args.infer else 'provided masks; checkpoint provenance must be supplied separately',
        missing_scale_evidence=scale_errors, carbon='GT-based hypothetical scenario, not measured carbon',
        relative_error='NA where GT=0; absolute errors retained; ignore-only images excluded from averages'), ensure_ascii=False, indent=2))
    print(args.out)


if __name__ == '__main__':
    main()
