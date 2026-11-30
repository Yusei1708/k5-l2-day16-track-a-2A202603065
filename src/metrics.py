"""Evaluation metrics, greedy COCO 1-to-1 matching, and statistical tests.

Implemented with pure Python standard library so smoke tests run in <1s without ML deps.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple


Box = Sequence[float]


def coco_xywh_to_xyxy(bbox: Sequence[float]) -> List[float]:
    """Convert COCO [x, y, w, h] box to [x1, y1, x2, y2]."""
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return [x, y, x + max(0.0, w), y + max(0.0, h)]


def box_height(box_xyxy: Box) -> float:
    """Return pixel height of an [x1, y1, x2, y2] box."""
    return max(0.0, float(box_xyxy[3]) - float(box_xyxy[1]))


def compute_iou(box_a: Box, box_b: Box) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def greedy_match_coco(
    gt_boxes: Sequence[Box],
    pred_boxes: Sequence[Dict[str, Any]],
    iou_thresh: float = 0.50,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """Perform COCO-style 1-to-1 greedy matching sorted by prediction confidence descending.

    Returns:
        matches: list of (pred_orig_idx, gt_idx, iou)
        unmatched_gt_indices: list of gt indices not matched by any prediction
        unmatched_pred_indices: list of original pred indices not matched by any GT
    """
    indexed_preds = sorted(
        enumerate(pred_boxes),
        key=lambda item: float(item[1].get("conf", 0.0)),
        reverse=True,
    )
    matched_gt = set()
    matches: List[Tuple[int, int, float]] = []
    unmatched_preds: List[int] = []

    for orig_idx, pred in indexed_preds:
        pbox = pred["bbox"]
        best_gt_idx = -1
        best_iou = 0.0
        for gt_idx, gbox in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            iou = compute_iou(pbox, gbox)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            matches.append((orig_idx, best_gt_idx, best_iou))
        else:
            unmatched_preds.append(orig_idx)

    unmatched_gt = [i for i in range(len(gt_boxes)) if i not in matched_gt]
    return matches, unmatched_gt, unmatched_preds


def evaluate_image_target_failure(
    gt_persons: Sequence[Dict[str, Any]],
    pred_persons: Sequence[Dict[str, Any]],
    conf_thresh: float = 0.30,
    iou_thresh: float = 0.50,
    small_height_px: float = 32.0,
) -> Dict[str, Any]:
    """Verify whether an image contains at least one missed small non-crowd person.

    Args:
        gt_persons: COCO annotations for category person on one image.
            Each item has {"bbox_xyxy": [x1,y1,x2,y2], "iscrowd": 0|1} (or COCO "bbox" xywh).
        pred_persons: Detector predictions with {"bbox": [x1,y1,x2,y2], "conf": float}.
    """
    noncrowd_gt: List[List[float]] = []
    gt_heights: List[float] = []
    crowd_gt: List[List[float]] = []

    for ann in gt_persons:
        if "bbox_xyxy" in ann:
            xyxy = [float(v) for v in ann["bbox_xyxy"]]
        else:
            xyxy = coco_xywh_to_xyxy(ann["bbox"])
        h = box_height(xyxy)
        if int(ann.get("iscrowd", 0)) == 1:
            crowd_gt.append(xyxy)
        elif h > 0.0:
            noncrowd_gt.append(xyxy)
            gt_heights.append(h)

    active_preds = [
        {"bbox": [float(v) for v in p["bbox"]], "conf": float(p["conf"])}
        for p in pred_persons
        if float(p.get("conf", 0.0)) >= conf_thresh
    ]

    matches, unmatched_gt_indices, unmatched_pred_indices = greedy_match_coco(
        noncrowd_gt, active_preds, iou_thresh=iou_thresh
    )

    small_gt_indices = [i for i, h in enumerate(gt_heights) if 0.0 < h < small_height_px]
    unmatched_gt_set = set(unmatched_gt_indices)

    missed_small_boxes = [
        {"bbox": noncrowd_gt[i], "height_px": round(gt_heights[i], 2)}
        for i in small_gt_indices
        if i in unmatched_gt_set
    ]
    matched_small_boxes = [
        {"bbox": noncrowd_gt[i], "height_px": round(gt_heights[i], 2)}
        for i in small_gt_indices
        if i not in unmatched_gt_set
    ]

    return {
        "has_target_failure": len(missed_small_boxes) > 0,
        "num_gt_noncrowd": len(noncrowd_gt),
        "num_gt_crowd": len(crowd_gt),
        "num_gt_small": len(small_gt_indices),
        "num_missed_small": len(missed_small_boxes),
        "missed_small_boxes": missed_small_boxes,
        "matched_small_boxes": matched_small_boxes,
        "num_preds_above_thresh": len(active_preds),
        "matched_pairs": matches,
        "unmatched_pred_indices": unmatched_pred_indices,
        "noncrowd_gt_boxes": noncrowd_gt,
        "noncrowd_gt_heights": gt_heights,
        "crowd_gt_boxes": crowd_gt,
        "active_preds": active_preds,
    }


def nms_xyxy(preds: Sequence[Dict[str, Any]], iou_thresh: float = 0.50) -> List[Dict[str, Any]]:
    """Class-agnostic greedy Non-Maximum Suppression on [x1, y1, x2, y2] predictions."""
    ordered = sorted(preds, key=lambda p: float(p["conf"]), reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        cbox = cand["bbox"]
        if any(compute_iou(cbox, k["bbox"]) >= iou_thresh for k in kept):
            continue
        kept.append(cand)
    return kept


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Compute Wilson score 95% confidence interval for proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fisher_exact_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Compute exact two-sided Fisher test p-value for two proportions k1/n1 vs k2/n2."""
    a, b = k1, n1 - k1
    c, d = k2, n2 - k2
    if min(a, b, c, d) < 0:
        raise ValueError("Invalid contingency table counts for Fisher exact test")

    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    if total == 0:
        return 1.0

    def hypergeom_prob(x: int) -> float:
        return (math.comb(col1, x) * math.comb(total - col1, row1 - x)) / math.comb(total, row1)

    p_obs = hypergeom_prob(a)
    lo = max(0, row1 - (total - col1))
    hi = min(row1, col1)
    p_val = sum(p for x in range(lo, hi + 1) if (p := hypergeom_prob(x)) <= p_obs + 1e-12)
    return min(1.0, p_val)


def hash_selection_list(items: Sequence[Dict[str, Any]]) -> str:
    """Compute canonical SHA-256 hash of a ranked [(rank, sample_id), ...] selection list."""
    canonical = json.dumps(
        [{"rank": int(x["rank"]), "sample_id": str(x["sample_id"])} for x in items],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
