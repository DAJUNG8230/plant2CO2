"""Original-image confusion matrices, accumulated across images (never tile means).

Rows=GT, columns=prediction. Ignore GT=255 is excluded before any prediction
validation. Absent-both classes have undefined IoU/Dice (None), not 100%, and
are excluded from macro means. GT-absent but predicted classes score 0 for
IoU/Dice and ARE included in macro means. Precision is None if pred count=0;
recall is None if GT count=0. Empty/all-ignore sets have None aggregate metrics.
This implementation policy matches config and is returned with every report.
"""

from __future__ import annotations

import torch


class SegmentationMetrics:
    def __init__(self, num_classes: int = 6, ignore_index: int = 255):
        if num_classes != 6 or ignore_index != 255:
            raise ValueError("This project requires 6 classes and ignore_index=255")
        self.num_classes, self.ignore_index = num_classes, ignore_index
        self.matrices = {source: torch.zeros((num_classes, num_classes), dtype=torch.int64)
                         for source in ("FLAIR", "Our_Data", "Combined")}
        self.image_counts = {source: 0 for source in self.matrices}
        self._seen = set()

    @torch.inference_mode()
    def update_image(self, prediction, target, *, source: str, image_id: str, split: str):
        """Update ONCE per reconstructed original, accepting CPU or CUDA labels."""
        if source not in {"FLAIR", "Our_Data"} or split not in {"validation", "test"} or not image_id:
            raise ValueError("Require known source, validation/test split and nonempty image_id")
        key = (split, source, image_id)
        if key in self._seen:
            raise ValueError(f"Original image already counted: {key}")
        prediction, target = torch.as_tensor(prediction), torch.as_tensor(target)
        if (prediction.ndim != 2 or target.ndim != 2 or prediction.shape != target.shape
                or prediction.is_floating_point() or target.is_floating_point()
                or prediction.is_complex() or target.is_complex()
                or prediction.dtype == torch.bool or target.dtype == torch.bool):
            raise ValueError("Prediction and GT must be same-sized 2D integer label masks")
        target = target.detach().to(device="cpu", dtype=torch.long)
        prediction = prediction.detach().to(device="cpu", dtype=torch.long)
        valid = target != self.ignore_index
        gt, pred = target[valid], prediction[valid]
        if ((gt < 0) | (gt >= self.num_classes)).any():
            raise ValueError("GT contains illegal class values outside 0..5 or 255")
        if ((pred < 0) | (pred >= self.num_classes)).any():
            raise ValueError("Prediction contains illegal classes at valid GT pixels")
        delta = torch.bincount(gt * self.num_classes + pred, minlength=self.num_classes**2).reshape(
            self.num_classes, self.num_classes)
        self.matrices[source] += delta
        self.matrices["Combined"] += delta
        self.image_counts[source] += 1
        self.image_counts["Combined"] += 1
        self._seen.add(key)

    def compute(self):
        report = {"policy": {
            "confusion_matrix_axes": "rows=GT, columns=prediction",
            "aggregation": "sum_valid_original_image_pixels_before_computing_metrics",
            "macro_classes": "GT_or_prediction_present",
            "absent_both": "None; excluded from mIoU/mDice",
            "GT_absent_pred_present": "IoU=Dice=0; included in mIoU/mDice",
            "precision_zero_pred_count": "None",
            "recall_zero_GT_count": "None",
            "ignore_index": self.ignore_index,
            "empty_evaluation": "None aggregate metrics",
        }}
        for source, matrix in self.matrices.items():
            cm = matrix.to(torch.float64)
            tp = cm.diagonal()
            gt_count, pred_count = cm.sum(1), cm.sum(0)
            union = gt_count + pred_count - tp
            class_rows, ious, dices = [], [], []
            for c in range(self.num_classes):
                iou = float(tp[c]/union[c]) if union[c] > 0 else None
                dice = float(2*tp[c]/(gt_count[c]+pred_count[c])) if gt_count[c]+pred_count[c] > 0 else None
                if iou is not None:
                    ious.append(iou)
                    dices.append(dice)
                class_rows.append({
                    "class_id": c, "gt_pixel_count": int(gt_count[c]),
                    "pred_pixel_count": int(pred_count[c]), "true_positive_count": int(tp[c]),
                    "IoU": iou, "Dice": dice,
                    "Precision": float(tp[c]/pred_count[c]) if pred_count[c] > 0 else None,
                    "Recall": float(tp[c]/gt_count[c]) if gt_count[c] > 0 else None,
                })
            report[source] = {
                "confusion_matrix": matrix.tolist(), "per_class": class_rows,
                "mIoU": sum(ious)/len(ious) if ious else None,
                "mDice": sum(dices)/len(dices) if dices else None,
                "PixelAccuracy": float(tp.sum()/cm.sum()) if cm.sum() > 0 else None,
                "valid_pixel_count": int(cm.sum()), "image_count": self.image_counts[source],
                "macro_class_ids": [r["class_id"] for r in class_rows if r["IoU"] is not None],
            }
        return report
