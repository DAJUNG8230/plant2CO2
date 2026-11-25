"""CPU streaming reconstruction of the EXISTING Dataset's evaluation tiles.

No grid is regenerated here: expected boxes are taken directly from samples.
Keys include explicit split+source+image_id, since Dataset metadata has no split.
All tensors retained by the merger are CPU tensors. Complete images are emitted
and removed immediately; unfinished-image count is bounded. No tile metrics.
align_corners=False matches the configured logits interpolation policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import SequentialSampler, Subset

from .segmentation_metrics import SegmentationMetrics


@dataclass(frozen=True)
class ImageKey:
    split: str
    source: str
    image_id: str


@dataclass(frozen=True)
class ImageSpec:
    key: ImageKey
    original_size: tuple[int, int]  # H,W
    tile_coordinates: tuple[tuple[int, int, int, int], ...]  # y,x,y2,x2
    mask_path: Path | None = None  # Dataset's already mapped official mask path


@dataclass
class ReconstructedImage:
    key: ImageKey
    prediction: torch.Tensor  # CPU long, original H,W
    mean_logits: torch.Tensor | None = None  # Opt-in diagnostics only


class SlidingWindowMerger:
    def __init__(self, specs, *, num_classes=6, tile_size=512,
                 max_pending_images=8, return_logits=False):
        if num_classes != 6 or tile_size != 512 or max_pending_images < 1:
            raise ValueError("Require 6 classes, 512 tiles, positive pending-image limit")
        self.num_classes, self.tile_size = num_classes, tile_size
        self.max_pending_images, self.return_logits = max_pending_images, return_logits
        self.specs, self.expected = {}, {}
        for spec in specs:
            if spec.key in self.specs:
                raise ValueError(f"Duplicate original-image identity: {spec.key}")
            if (spec.key.split not in {"validation", "test"}
                    or spec.key.source not in {"FLAIR", "Our_Data"} or not spec.key.image_id
                    or len(spec.original_size) != 2 or min(spec.original_size) < 1):
                raise ValueError(f"Invalid image specification: {spec}")
            if not spec.tile_coordinates or len(set(spec.tile_coordinates)) != len(spec.tile_coordinates):
                raise ValueError(f"Empty or duplicate expected tile coordinates: {spec.key}")
            for box in spec.tile_coordinates:
                self._check_bounds(box, spec.original_size)
            self.specs[spec.key] = spec
            self.expected[spec.key] = set(spec.tile_coordinates)
        self._pending = {}
        self._completed = set()

    @classmethod
    def from_dataset(cls, dataset, *, record_indices=None, **kwargs):
        if dataset.split not in {"validation", "test"}:
            raise ValueError("Cannot reconstruct random training crops for evaluation")
        selected = set(range(len(dataset.records))) if record_indices is None else set(record_indices)
        if not selected <= set(range(len(dataset.records))):
            raise ValueError("Invalid original-image record index")
        boxes = {i: [] for i in selected}
        for ri, box in dataset.samples:
            if ri in boxes:
                if box is None:
                    raise ValueError("Evaluation Dataset has random/undefined coordinates")
                boxes[ri].append(tuple(box))
        specs = [ImageSpec(
            ImageKey(dataset.split, dataset.records[i].source, dataset.records[i].image_id),
            dataset.records[i].original_size, tuple(boxes[i]), dataset.records[i].mask_path,
        ) for i in sorted(selected)]
        return cls(specs, num_classes=dataset.config["model"]["num_classes"],
                   tile_size=dataset.tile_size, **kwargs)

    def _check_bounds(self, box, size):
        h, w = size
        if (len(box) != 4 or any(not isinstance(v, int) or isinstance(v, bool) for v in box)):
            raise ValueError("Tile coordinates must be four integers")
        y, x, y2, x2 = box
        if (y < 0 or x < 0 or y2-y != self.tile_size or x2-x != self.tile_size
                or y2 > max(h, self.tile_size) or x2 > max(w, self.tile_size)):
            raise ValueError(f"Tile coordinates out of bounds: {box}, original={size}")

    @staticmethod
    def _integer_row(metadata, name, index, batch, width):
        value = metadata.get(name)
        if (not isinstance(value, torch.Tensor) or value.shape != (batch, width)
                or value.is_floating_point() or value.is_complex() or value.dtype == torch.bool):
            raise ValueError(f"Incomplete/invalid metadata {name}: expected integer [{batch},{width}]")
        return tuple(value[index].detach().cpu().tolist())

    @torch.inference_mode()
    def add_batch(self, logits: torch.Tensor, metadata: Mapping, *, split: str):
        """Consume collated Dataset metadata and emit newly completed originals.

        Validation of the whole batch precedes accumulation, so a bad tile in a
        batch cannot partially add otherwise valid tiles from that same batch.
        finish() must be called to catch incomplete images/entirely missing ones.
        """
        if (logits.ndim != 4 or logits.shape[1] != self.num_classes
                or min(logits.shape) < 1 or not logits.is_floating_point()):
            raise ValueError("Expected floating logits [B,6,h,w]")
        batch = logits.shape[0]
        for name in ("source", "image_id"):
            if (name not in metadata or not isinstance(metadata[name], (list, tuple))
                    or len(metadata[name]) != batch or not all(isinstance(s, str) for s in metadata[name])):
                raise ValueError(f"Incomplete/invalid metadata: {name}")
        regions = metadata.get("valid_region")
        if (not isinstance(regions, torch.Tensor) or regions.dtype != torch.bool
                or regions.shape != (batch, self.tile_size, self.tile_size)):
            raise ValueError("Incomplete/invalid metadata: valid_region")
        entries, within_batch = [], set()
        for i in range(batch):
            key = ImageKey(split, metadata["source"][i], metadata["image_id"][i])
            if key not in self.specs:
                raise ValueError(f"Unknown original-image identity: {key}")
            size = self._integer_row(metadata, "original_size", i, batch, 2)
            if size != self.specs[key].original_size:
                raise ValueError(f"Inconsistent original_size: {key}")
            h, w = size
            ph, pw = max(h, self.tile_size), max(w, self.tile_size)
            if self._integer_row(metadata, "padded_size", i, batch, 2) != (ph, pw):
                raise ValueError("Inconsistent padded_size")
            if self._integer_row(metadata, "padding", i, batch, 4) != (0, 0, ph-h, pw-w):
                raise ValueError("Padding metadata differs from Dataset bottom/right convention")
            box = self._integer_row(metadata, "tile_coords", i, batch, 4)
            self._check_bounds(box, size)
            if box not in self.expected[key]:
                raise ValueError(f"Unexpected tile coordinates: {key}: {box}")
            if (key in self._completed or (key, box) in within_batch
                    or (key in self._pending and box in self._pending[key][2])):
                raise ValueError(f"Duplicate tile: {key}: {box}")
            y, x, y2, x2 = box
            vh, vw = min(y2, h)-y, min(x2, w)-x
            if self._integer_row(metadata, "valid_size", i, batch, 2) != (vh, vw):
                raise ValueError("Inconsistent valid_size")
            expected_region = torch.zeros((self.tile_size, self.tile_size), dtype=torch.bool)
            expected_region[:vh, :vw] = True
            if not torch.equal(regions[i].detach().cpu(), expected_region):
                raise ValueError("Invalid effective region: missing original pixels or includes padding")
            within_batch.add((key, box))
            entries.append((key, box, vh, vw))
        # Copy before interpolation: retain no GPU tensors/graphs and only this
        # batch's small raw logits on CPU. Upsample one tile at a time.
        cpu_logits = logits.detach().to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(cpu_logits).all():
            raise ValueError("Nonfinite tile logits")
        completed = []
        for i, (key, box, vh, vw) in enumerate(entries):
            if key not in self._pending:
                if len(self._pending) >= self.max_pending_images:
                    raise RuntimeError("Too many unfinished originals; use ordered evaluation DataLoader")
                h, w = self.specs[key].original_size
                self._pending[key] = (
                    torch.zeros((self.num_classes, h, w), dtype=torch.float32),
                    torch.zeros((h, w), dtype=torch.int32), set(),
                )
            sums, coverage, seen = self._pending[key]
            tile = F.interpolate(cpu_logits[i:i+1], size=(self.tile_size, self.tile_size),
                                 mode="bilinear", align_corners=False)[0]
            y, x, _, _ = box
            sums[:, y:y+vh, x:x+vw] += tile[:, :vh, :vw]
            coverage[y:y+vh, x:x+vw] += 1
            seen.add(box)
            if seen == self.expected[key]:
                if not (coverage > 0).all():
                    raise ValueError(f"Uncovered original pixels: {key}")
                sums.div_(coverage[None])
                if not torch.isfinite(sums).all():
                    raise FloatingPointError(f"Merged logits overflowed: {key}")
                completed.append(ReconstructedImage(key, sums.argmax(0), sums if self.return_logits else None))
                del self._pending[key]
                self._completed.add(key)
        return completed

    def finish(self):
        missing = set(self.specs) - self._completed
        if missing:
            detail = {str(k): len(self.expected[k] - self._pending[k][2])
                      if k in self._pending else len(self.expected[k]) for k in missing}
            raise ValueError(f"Missing tiles/incomplete images: {detail}")


def read_original_mask(spec: ImageSpec, *, num_classes=6, ignore_index=255):
    """Read only Dataset's CSV-mapped official Mask, without resizing/conversion."""
    if spec.mask_path is None:
        raise ValueError(f"No official Mask path for {spec.key}")
    with Image.open(spec.mask_path) as image:
        labels = np.array(image)
        if len(image.getbands()) != 1 or labels.ndim != 2 or labels.dtype.kind not in "uib":
            raise ValueError(f"Official Mask is not single-channel integer: {spec.mask_path}")
    if tuple(labels.shape) != spec.original_size:
        raise ValueError(f"Official Mask size mismatch: {spec.mask_path}")
    if np.setdiff1d(np.unique(labels), [*range(num_classes), ignore_index]).size:
        raise ValueError(f"Illegal official Mask class values: {spec.mask_path}")
    return torch.from_numpy(labels.astype(np.int64))


@torch.inference_mode()
def evaluate(model, loader, *, device=None):
    """Future caller API: streaming original-image metrics, no loss/optimizer.

    A Subset may select complete originals for independent tests. Expected
    coordinates still come from the base Dataset, so partial originals fail.
    Only a sequential, non-drop-last evaluation loader is accepted. The model
    is temporarily eval() and its prior train/eval mode is restored on exit.
    No predictions or GPU logits for the entire dataset are retained.
    """
    if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last:
        raise ValueError("Evaluation requires sequential sampling and drop_last=False")
    dataset = loader.dataset
    indices = None
    if isinstance(dataset, Subset):
        base = dataset.dataset
        if isinstance(base, Subset):
            raise ValueError("Nested subsets are unsupported")
        indices = {base.samples[i][0] for i in dataset.indices}
        dataset = base
    merger = SlidingWindowMerger.from_dataset(dataset, record_indices=indices)
    metrics = SegmentationMetrics(dataset.config["model"]["num_classes"], dataset.ignore_index)
    if device is None:
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
    was_training = model.training
    model.eval()
    try:
        for batch in loader:
            output = model(pixel_values=batch["image"].to(device))
            logits = output if isinstance(output, torch.Tensor) else output.logits
            images = merger.add_batch(logits, batch, split=dataset.split)
            del logits, output
            for image in images:
                gt = read_original_mask(merger.specs[image.key])
                metrics.update_image(image.prediction, gt, source=image.key.source,
                                     image_id=image.key.image_id, split=image.key.split)
        merger.finish()
        return metrics.compute()
    finally:
        model.train(was_training)
