"""Step 2: Run YOLOv8n across all images, extract Stage-1 features, and run 5-fold GroupKFold ablation ONLY on dev."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from tqdm import tqdm

from config import (
    ARTIFACTS_DIR,
    CONF_THRESH,
    IOU_THRESH,
    LOW_CONF_MIN,
    NEAR_SMALL_MAX_PX,
    NMS_IOU,
    PERSON_CLASS_ID_COCO,
    PERSON_CLASS_ID_YOLO,
    SAHI_CONF_MIN,
    SAHI_GRID,
    SAHI_NMS_IOU,
    SAHI_OVERLAP,
    SMALL_HEIGHT_PX,
    YOLO_IMGSZ,
    YOLO_WEIGHTS,
    ensure_output_dirs,
    get_cache_dir,
    get_torch_device,
)
from metrics import box_height, compute_iou, evaluate_image_target_failure
from sahi_utils import run_sahi_on_image
from scoring import (
    SAHI_FEATURE_KEYS,
    STAGE1_TABULAR_KEYS,
    fit_clip_branch,
    fit_tabular_branch,
    score_clip_branch,
    score_tabular_branch,
)


def extract_stage1_tabular_vector(
    preds: Sequence[Dict[str, Any]],
    width: int,
    height: int,
) -> List[float]:
    """Compute label-free detector sub-threshold & context features for one image."""
    base_above = [p for p in preds if float(p["conf"]) >= CONF_THRESH]
    sub_preds = [p for p in preds if LOW_CONF_MIN <= float(p["conf"]) < CONF_THRESH]

    sub_small_confs: List[float] = []
    sub_near_confs: List[float] = []
    for p in sub_preds:
        pbox = p["bbox"]
        if any(compute_iou(pbox, bp["bbox"]) >= IOU_THRESH for bp in base_above):
            continue
        h = box_height(pbox)
        if 0.0 < h < SMALL_HEIGHT_PX:
            sub_small_confs.append(float(p["conf"]))
        elif SMALL_HEIGHT_PX <= h < NEAR_SMALL_MAX_PX:
            sub_near_confs.append(float(p["conf"]))

    base_small_count = sum(1 for p in base_above if 0.0 < box_height(p["bbox"]) < SMALL_HEIGHT_PX)
    area_log = math.log(max(1.0, float(width) * float(height)))

    return [
        float(len(sub_small_confs)),
        float(max(sub_small_confs, default=0.0)),
        float(sum(sub_small_confs)),
        float(max(sub_near_confs, default=0.0)),
        float(base_small_count),
        float(len(base_above)),
        area_log,
    ]


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    if len(y_true) == 0 or k <= 0:
        return 0.0
    k_eff = min(k, len(y_true))
    top_idx = np.argsort(-scores, kind="mergesort")[:k_eff]
    return float(np.mean(y_true[top_idx]))


def run_base_detector(
    records: List[Dict[str, Any]],
    val_dir: Path,
    cache_dir: Path,
    device: str,
    batch_size: int = 32,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run YOLOv8n once at low threshold (0.05) across all valid images with caching."""
    from ultralytics import YOLO

    preds_cache = cache_dir / "yolov8n_base_preds.json"
    if preds_cache.exists():
        with open(preds_cache, "r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if len(cached) >= len([r for r in records if r["is_readable"]]):
            print(f"[cache hit] YOLOv8n predictions for {len(cached)} images")
            return cached

    model = YOLO(YOLO_WEIGHTS)
    valid_records = [r for r in records if r["is_readable"]]
    preds_by_id: Dict[str, List[Dict[str, Any]]] = {}

    eff_batch = batch_size if device.startswith("cuda") else min(batch_size, 8)
    print(f"[YOLOv8n] Running full-image inference on {len(valid_records)} images ({device}, bs={eff_batch}) ...")
    for start in tqdm(range(0, len(valid_records), eff_batch), desc="YOLOv8n base"):
        batch_recs = valid_records[start : start + eff_batch]
        paths = [str(val_dir / r["file_name"]) for r in batch_recs]
        results = model.predict(
            paths,
            imgsz=YOLO_IMGSZ,
            conf=LOW_CONF_MIN,
            iou=NMS_IOU,
            classes=[PERSON_CLASS_ID_YOLO],
            device=device,
            verbose=False,
        )
        for rec, res in zip(batch_recs, results):
            items: List[Dict[str, Any]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy_list = res.boxes.xyxy.detach().cpu().tolist()
                conf_list = res.boxes.conf.detach().cpu().tolist()
                for b, c in zip(xyxy_list, conf_list):
                    items.append(
                        {
                            "bbox": [round(float(v), 2) for v in b],
                            "conf": round(float(c), 5),
                        }
                    )
            preds_by_id[rec["sample_id"]] = items

    with open(preds_cache, "w", encoding="utf-8") as fh:
        json.dump(preds_by_id, fh)
    return preds_by_id


def run_dev_sahi(
    dev_records: List[Dict[str, Any]],
    preds_by_id: Dict[str, List[Dict[str, Any]]],
    val_dir: Path,
    cache_dir: Path,
    device: str,
) -> Dict[str, Dict[str, float]]:
    """Run SAHI 2x2 on dev split only for ablation & Stage-2 weight calibration."""
    from ultralytics import YOLO

    sahi_cache = cache_dir / "dev_sahi2x2_features.json"
    if sahi_cache.exists():
        with open(sahi_cache, "r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if all(r["sample_id"] in cached for r in dev_records):
            print(f"[cache hit] Dev SAHI 2x2 features for {len(cached)} images")
            return cached

    model = YOLO(YOLO_WEIGHTS)
    out: Dict[str, Dict[str, float]] = {}
    print(f"[SAHI 2x2] Running on {len(dev_records)} dev images ({device}) ...")
    for rec in tqdm(dev_records, desc="Dev SAHI 2x2"):
        sid = rec["sample_id"]
        base_030 = [p for p in preds_by_id[sid] if float(p["conf"]) >= CONF_THRESH]
        with Image.open(val_dir / rec["file_name"]) as im:
            rgb = im.convert("RGB")
            feats, _ = run_sahi_on_image(
                model=model,
                img_pil=rgb,
                base_preds_conf030=base_030,
                grid=SAHI_GRID,
                overlap=SAHI_OVERLAP,
                conf_min=SAHI_CONF_MIN,
                imgsz=YOLO_IMGSZ,
                nms_iou=SAHI_NMS_IOU,
                match_iou=IOU_THRESH,
                small_height_px=SMALL_HEIGHT_PX,
                near_small_max_px=NEAR_SMALL_MAX_PX,
                device=device,
            )
        out[sid] = feats

    with open(sahi_cache, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out


def record_environment_info(device_desc: str) -> None:
    import matplotlib
    import open_clip
    import PIL
    import scipy
    import sklearn
    import torch
    import ultralytics

    weights_path = Path(YOLO_WEIGHTS)
    weights_sha256 = ""
    if weights_path.exists():
        h = hashlib.sha256()
        with open(weights_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        weights_sha256 = h.hexdigest()

    info = {
        "device": device_desc,
        "versions": {
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "open_clip": getattr(open_clip, "__version__", "installed"),
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "yolo_weights": YOLO_WEIGHTS,
        "yolo_weights_sha256": weights_sha256,
    }
    with open(ARTIFACTS_DIR / "environment_info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)


def main() -> None:
    ensure_output_dirs()
    cache_dir = get_cache_dir()
    val_dir = cache_dir / "val2017"
    ann_file = cache_dir / "annotations" / "instances_val2017.json"

    with open(cache_dir / "sample_index.json", "r", encoding="utf-8") as fh:
        records: List[Dict[str, Any]] = json.load(fh)

    clip_emb = np.load(cache_dir / "clip_val2017_aligned.npy")
    device, device_desc = get_torch_device()
    print(f"[runtime] Device: {device_desc}")

    preds_by_id = run_base_detector(records, val_dir, cache_dir, device=device)
    record_environment_info(device_desc)

    # Label-free Stage-1 tabular features for ALL images
    X_tab_all = np.zeros((len(records), len(STAGE1_TABULAR_KEYS)), dtype=np.float32)
    for idx, rec in enumerate(records):
        sid = rec["sample_id"]
        preds = preds_by_id.get(sid, [])
        X_tab_all[idx] = extract_stage1_tabular_vector(preds, rec["width"], rec["height"])
    np.save(cache_dir / "stage1_tabular_all.npy", X_tab_all)

    # ONLY read annotations for DEV samples! Pool labels remain strictly locked.
    dev_indices = [i for i, r in enumerate(records) if r["role"] == "dev"]
    dev_records = [records[i] for i in dev_indices]
    dev_coco_ids = {int(r["coco_image_id"]) for r in dev_records}

    print(f"[dev labels] Loading GT person boxes ONLY for {len(dev_records)} dev images ...")
    with open(ann_file, "r", encoding="utf-8") as fh:
        ann_data = json.load(fh)
    gt_dev_by_cid: Dict[int, List[Dict[str, Any]]] = {cid: [] for cid in dev_coco_ids}
    for ann in ann_data["annotations"]:
        cid = int(ann["image_id"])
        if cid in gt_dev_by_cid and int(ann["category_id"]) == PERSON_CLASS_ID_COCO:
            gt_dev_by_cid[cid].append(
                {"bbox": ann["bbox"], "iscrowd": int(ann.get("iscrowd", 0))}
            )
    del ann_data

    y_dev = np.zeros(len(dev_records), dtype=np.int32)
    for local_i, rec in enumerate(dev_records):
        cid = int(rec["coco_image_id"])
        eval_res = evaluate_image_target_failure(
            gt_persons=gt_dev_by_cid[cid],
            pred_persons=preds_by_id[rec["sample_id"]],
            conf_thresh=CONF_THRESH,
            iou_thresh=IOU_THRESH,
            small_height_px=SMALL_HEIGHT_PX,
        )
        y_dev[local_i] = 1 if eval_res["has_target_failure"] else 0

    dev_sahi_dict = run_dev_sahi(dev_records, preds_by_id, val_dir, cache_dir, device=device)
    X_clip_dev = clip_emb[dev_indices]
    X_tab_dev = X_tab_all[dev_indices]
    X_sahi_dev = np.array(
        [[dev_sahi_dict[r["sample_id"]][k] for k in SAHI_FEATURE_KEYS] for r in dev_records],
        dtype=np.float32,
    )
    groups_dev = np.array([r["group_id"] for r in dev_records])

    # 5-fold GroupKFold ablation on DEV
    gkf = GroupKFold(n_splits=5)
    oof_scores = {
        "A1_clip_only": np.zeros(len(dev_records), dtype=np.float64),
        "A2_subthreshold_only": np.zeros(len(dev_records), dtype=np.float64),
        "A3_stage1_combined": np.zeros(len(dev_records), dtype=np.float64),
        "A4_two_stage_hybrid": np.full(len(dev_records), -1e9, dtype=np.float64),
    }
    fold_p12 = {k: [] for k in oof_scores}
    fold_p20 = {k: [] for k in oof_scores}
    fold_prauc = {k: [] for k in oof_scores}

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_tab_dev, y_dev, groups_dev), start=1):
        # Train CLIP & Sub-threshold branches
        clip_m = fit_clip_branch(X_clip_dev[tr_idx], y_dev[tr_idx])
        tab_m = fit_tabular_branch(X_tab_dev[tr_idx], y_dev[tr_idx])

        s_clip_tr = score_clip_branch(clip_m, X_clip_dev[tr_idx])
        s_tab_tr = score_tabular_branch(tab_m, X_tab_dev[tr_idx])
        s_clip_va = score_clip_branch(clip_m, X_clip_dev[va_idx])
        s_tab_va = score_tabular_branch(tab_m, X_tab_dev[va_idx])

        # Stage-1 combiner (2 inputs: clip_logit, tab_logit)
        X_s1_tr = np.column_stack([s_clip_tr, s_tab_tr])
        X_s1_va = np.column_stack([s_clip_va, s_tab_va])
        s1_m = fit_tabular_branch(X_s1_tr, y_dev[tr_idx])
        s_s1_tr = score_tabular_branch(s1_m, X_s1_tr)
        s_s1_va = score_tabular_branch(s1_m, X_s1_va)

        # Stage-2 reranker trained on dev fold train (stage1_logit + SAHI features)
        X_s2_tr = np.column_stack([s_s1_tr, X_sahi_dev[tr_idx]])
        X_s2_va = np.column_stack([s_s1_va, X_sahi_dev[va_idx]])
        s2_m = fit_tabular_branch(X_s2_tr, y_dev[tr_idx])
        s_s2_va_all = score_tabular_branch(s2_m, X_s2_va)

        # Mimic exact 2-stage shortlist budget (top ~15% of validation fold -> Stage 2 rerank)
        shortlist_n = max(25, int(round(len(va_idx) * 0.15)))
        top_short_local = np.argsort(-s_s1_va, kind="mergesort")[:shortlist_n]
        hybrid_va = s_s1_va - 100.0
        # Shift Stage-2 shortlisted scores above non-shortlisted so top ranking uses Stage-2
        hybrid_va[top_short_local] = s_s2_va_all[top_short_local] + 100.0

        fold_preds = {
            "A1_clip_only": s_clip_va,
            "A2_subthreshold_only": s_tab_va,
            "A3_stage1_combined": s_s1_va,
            "A4_two_stage_hybrid": hybrid_va,
        }
        for name, sc in fold_preds.items():
            oof_scores[name][va_idx] = sc
            fold_p12[name].append(precision_at_k(y_dev[va_idx], sc, 12))
            fold_p20[name].append(precision_at_k(y_dev[va_idx], sc, 20))
            fold_prauc[name].append(float(average_precision_score(y_dev[va_idx], sc)))

    dev_prevalence = float(np.mean(y_dev))
    ablation_summary: Dict[str, Any] = {
        "dev_total": int(len(dev_records)),
        "dev_positives": int(np.sum(y_dev)),
        "dev_prevalence": dev_prevalence,
        "methods": {
            "A0_random_expected": {
                "oof_precision_at_50": dev_prevalence,
                "fold_mean_precision_at_12": dev_prevalence,
                "fold_mean_precision_at_20": dev_prevalence,
                "oof_pr_auc": dev_prevalence,
                "oof_roc_auc": 0.50,
            }
        },
    }
    for name, sc in oof_scores.items():
        ablation_summary["methods"][name] = {
            "oof_precision_at_50": precision_at_k(y_dev, sc, 50),
            "fold_mean_precision_at_12": float(np.mean(fold_p12[name])),
            "fold_mean_precision_at_20": float(np.mean(fold_p20[name])),
            "oof_pr_auc": float(average_precision_score(y_dev, sc)),
            "oof_roc_auc": float(roc_auc_score(y_dev, sc)),
        }

    # Fit final frozen scorer on ALL dev data
    clip_final = fit_clip_branch(X_clip_dev, y_dev)
    tab_final = fit_tabular_branch(X_tab_dev, y_dev)
    s_clip_all_dev = score_clip_branch(clip_final, X_clip_dev)
    s_tab_all_dev = score_tabular_branch(tab_final, X_tab_dev)
    X_s1_all_dev = np.column_stack([s_clip_all_dev, s_tab_all_dev])
    s1_final = fit_tabular_branch(X_s1_all_dev, y_dev)
    s_s1_all_dev = score_tabular_branch(s1_final, X_s1_all_dev)

    X_s2_all_dev = np.column_stack([s_s1_all_dev, X_sahi_dev])
    s2_final = fit_tabular_branch(X_s2_all_dev, y_dev)

    scorer_bundle = {
        "clip_final": clip_final,
        "tab_final": tab_final,
        "s1_final": s1_final,
        "s2_final": s2_final,
        "stage1_tabular_keys": STAGE1_TABULAR_KEYS,
        "sahi_feature_keys": SAHI_FEATURE_KEYS,
    }
    with open(ARTIFACTS_DIR / "dev_scorer.pkl", "wb") as fh:
        pickle.dump(scorer_bundle, fh)

    with open(ARTIFACTS_DIR / "dev_ablation_results.json", "w", encoding="utf-8") as fh:
        json.dump(ablation_summary, fh, indent=2)

    print(f"[dev summary] Dev positives={int(np.sum(y_dev))}/{len(y_dev)} ({dev_prevalence*100:.2f}%)")
    for mname, mstats in ablation_summary["methods"].items():
        print(
            f"  - {mname:22s}: OOF P@50={mstats['oof_precision_at_50']*100:5.1f}% | "
            f"Fold P@12={mstats['fold_mean_precision_at_12']*100:5.1f}% | "
            f"PR-AUC={mstats['oof_pr_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
