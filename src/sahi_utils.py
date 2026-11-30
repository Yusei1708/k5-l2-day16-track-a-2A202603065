"""Label-free SAHI tiled self-consistency inference and feature extraction."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

from metrics import box_height, compute_iou, nms_xyxy


def compute_slice_boxes(
    img_w: int,
    img_h: int,
    grid: int = 2,
    overlap: float = 0.20,
) -> List[Tuple[int, int, int, int]]:
    """Compute deterministic overlapping (x1, y1, x2, y2) tiles covering an image."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image dimensions: {img_w}x{img_h}")
    if grid <= 1:
        return [(0, 0, img_w, img_h)]

    def axis_intervals(length: int) -> List[Tuple[int, int]]:
        # tile_len * (grid - (grid - 1) * overlap) == length
        denom = grid - (grid - 1) * overlap
        tile = max(1, int(math.ceil(length / denom)))
        tile = min(tile, length)
        if grid == 1 or tile == length:
            return [(0, length)]
        stride = max(1, (length - tile) // (grid - 1))
        intervals: List[Tuple[int, int]] = []
        for idx in range(grid):
            if idx == grid - 1:
                start = max(0, length - tile)
                end = length
            else:
                start = min(idx * stride, max(0, length - tile))
                end = min(length, start + tile)
            intervals.append((int(start), int(end)))
        return intervals

    xs = axis_intervals(img_w)
    ys = axis_intervals(img_h)
    boxes: List[Tuple[int, int, int, int]] = []
    for y1, y2 in ys:
        for x1, x2 in xs:
            boxes.append((x1, y1, x2, y2))
    return boxes


def run_sahi_on_image(
    model: Any,
    img_pil: Any,
    base_preds_conf030: Sequence[Dict[str, Any]],
    grid: int = 2,
    overlap: float = 0.20,
    conf_min: float = 0.10,
    imgsz: int = 640,
    nms_iou: float = 0.50,
    match_iou: float = 0.50,
    small_height_px: float = 32.0,
    near_small_max_px: float = 42.0,
    device: str = "cpu",
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Run batched SAHI inference using the SAME YOLOv8n detector and measure disagreement.

    Strictly label-free: uses only RGB pixels and full-image predictions >= 0.30.
    """
    img_w, img_h = img_pil.size
    slice_coords = compute_slice_boxes(img_w, img_h, grid=grid, overlap=overlap)
    crops = [img_pil.crop(box) for box in slice_coords]

    results = model.predict(
        crops,
        imgsz=imgsz,
        conf=conf_min,
        iou=0.70,
        classes=[0],
        device=device,
        verbose=False,
    )

    raw_sahi_preds: List[Dict[str, Any]] = []
    for (sx1, sy1, _, _), res in zip(slice_coords, results):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy_arr = res.boxes.xyxy.detach().cpu().tolist()
        conf_arr = res.boxes.conf.detach().cpu().tolist()
        for b, c in zip(xyxy_arr, conf_arr):
            raw_sahi_preds.append(
                {
                    "bbox": [
                        float(b[0]) + sx1,
                        float(b[1]) + sy1,
                        float(b[2]) + sx1,
                        float(b[3]) + sy1,
                    ],
                    "conf": float(c),
                }
            )

    merged_sahi = nms_xyxy(raw_sahi_preds, iou_thresh=nms_iou)

    features = extract_sahi_disagreement_features(
        merged_sahi=merged_sahi,
        base_preds_conf030=base_preds_conf030,
        match_iou=match_iou,
        small_height_px=small_height_px,
        near_small_max_px=near_small_max_px,
    )
    return features, merged_sahi


def extract_sahi_disagreement_features(
    merged_sahi: Sequence[Dict[str, Any]],
    base_preds_conf030: Sequence[Dict[str, Any]],
    match_iou: float = 0.50,
    small_height_px: float = 32.0,
    near_small_max_px: float = 42.0,
) -> Dict[str, float]:
    """Compute label-free self-consistency disagreement features between SAHI and base preds."""
    unmatched_small_confs: List[float] = []
    unmatched_near_small_confs: List[float] = []
    total_small_count = 0
    total_small_conf_025 = 0

    for pred in merged_sahi:
        pbox = pred["bbox"]
        pconf = float(pred["conf"])
        h = box_height(pbox)
        if 0.0 < h < small_height_px:
            total_small_count += 1
            if pconf >= 0.25:
                total_small_conf_025 += 1

        is_matched_to_base = any(
            compute_iou(pbox, bp["bbox"]) >= match_iou for bp in base_preds_conf030
        )
        if is_matched_to_base:
            continue

        if 0.0 < h < small_height_px:
            unmatched_small_confs.append(pconf)
        elif small_height_px <= h < near_small_max_px:
            unmatched_near_small_confs.append(pconf)

    unmatched_small_confs_025 = [c for c in unmatched_small_confs if c >= 0.25]
    return {
        "sahi_unmatched_small_count": float(len(unmatched_small_confs)),
        "sahi_unmatched_small_count_025": float(len(unmatched_small_confs_025)),
        "sahi_unmatched_small_max_conf": float(max(unmatched_small_confs, default=0.0)),
        "sahi_unmatched_small_sum_conf": float(sum(unmatched_small_confs)),
        "sahi_unmatched_near_small_max_conf": float(max(unmatched_near_small_confs, default=0.0)),
        "sahi_total_small_count": float(total_small_count),
        "sahi_total_small_conf_025": float(total_small_conf_025),
    }
