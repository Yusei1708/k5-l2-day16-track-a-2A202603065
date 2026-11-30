"""Step 3: Select Baseline (random seed=16) & Proposed (2-stage deterministic) from pool and lock SHA-256.

STRICT ANTI-LEAKAGE CONTRACT:
This script NEVER accesses ground-truth labels or any annotation JSON file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import random
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from tqdm import tqdm

from config import (
    ARTIFACTS_DIR,
    BASELINE_SEED,
    CONF_THRESH,
    DATA_MANIFEST_PATH,
    IOU_THRESH,
    K,
    NEAR_SMALL_MAX_PX,
    SAHI_CONF_MIN,
    SAHI_GRID,
    SAHI_NMS_IOU,
    SAHI_OVERLAP,
    SMALL_HEIGHT_PX,
    STAGE1_SHORTLIST,
    YOLO_IMGSZ,
    YOLO_WEIGHTS,
    ensure_output_dirs,
    get_cache_dir,
    get_torch_device,
)
from metrics import hash_selection_list
from sahi_utils import run_sahi_on_image
from scoring import SAHI_FEATURE_KEYS, score_stage1, score_stage2


def main() -> None:
    ensure_output_dirs()
    cache_dir = get_cache_dir()
    val_dir = cache_dir / "val2017"

    with open(DATA_MANIFEST_PATH, "r", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))

    with open(cache_dir / "sample_index.json", "r", encoding="utf-8") as fh:
        records: List[Dict[str, Any]] = json.load(fh)
    idx_by_sid = {r["sample_id"]: i for i, r in enumerate(records)}

    pool_rows = sorted(
        [
            row
            for row in manifest_rows
            if row["role"] == "pool" and row["rights_status"] == "allowed"
        ],
        key=lambda r: r["sample_id"],
    )
    pool_sids = [r["sample_id"] for r in pool_rows]
    pool_indices = [idx_by_sid[sid] for sid in pool_sids]

    if len(pool_sids) < K:
        raise RuntimeError(f"Pool has only {len(pool_sids)} samples, fewer than K={K}")

    # 1. Baseline: uniform random sampling with fixed seed=16
    rng = random.Random(BASELINE_SEED)
    baseline_picked = rng.sample(pool_sids, K)
    baseline_list = [
        {"rank": rank, "sample_id": sid}
        for rank, sid in enumerate(baseline_picked, start=1)
    ]

    # 2. Proposed Stage 1: CLIP + Sub-threshold scoring across entire pool (deterministic, seed=null)
    clip_emb = np.load(cache_dir / "clip_val2017_aligned.npy")
    X_tab_all = np.load(cache_dir / "stage1_tabular_all.npy")
    with open(ARTIFACTS_DIR / "dev_scorer.pkl", "rb") as fh:
        scorer_bundle = pickle.load(fh)

    with open(cache_dir / "yolov8n_base_preds.json", "r", encoding="utf-8") as fh:
        preds_by_id = json.load(fh)

    t0 = time.perf_counter()
    stage1_scores = score_stage1(scorer_bundle, clip_emb[pool_indices], X_tab_all[pool_indices])
    np.save(cache_dir / "pool_stage1_scores.npy", stage1_scores)

    # Deterministic tie-breaking by sample_id ascending
    stage1_ranked = sorted(
        zip(pool_sids, stage1_scores.tolist()),
        key=lambda item: (-item[1], item[0]),
    )
    shortlist_n = min(STAGE1_SHORTLIST, len(stage1_ranked))
    shortlist = stage1_ranked[:shortlist_n]
    shortlist_sids = [sid for sid, _ in shortlist]
    shortlist_s1_map = {sid: sc for sid, sc in shortlist}

    # 3. Proposed Stage 2: SAHI 2x2 self-consistency ONLY on Stage-1 Top-300 shortlist
    from ultralytics import YOLO

    device, device_desc = get_torch_device()
    sahi_cache_path = cache_dir / "pool_top300_sahi2x2.json"
    sahi_boxes_cache_path = cache_dir / "pool_top300_sahi2x2_boxes.json"

    sahi_feats_map: Dict[str, Dict[str, float]] = {}
    sahi_boxes_map: Dict[str, List[Dict[str, Any]]] = {}
    if sahi_cache_path.exists() and sahi_boxes_cache_path.exists():
        with open(sahi_cache_path, "r", encoding="utf-8") as fh:
            cached_feats = json.load(fh)
        with open(sahi_boxes_cache_path, "r", encoding="utf-8") as fh:
            cached_boxes = json.load(fh)
        if all(sid in cached_feats and sid in cached_boxes for sid in shortlist_sids):
            sahi_feats_map = cached_feats
            sahi_boxes_map = cached_boxes
            print(f"[cache hit] Pool Top-{shortlist_n} SAHI 2x2 features")

    if not sahi_feats_map:
        model = YOLO(YOLO_WEIGHTS)
        print(f"[SAHI 2x2] Reranking Top-{shortlist_n} pool candidates on {device_desc} ...")
        for sid in tqdm(shortlist_sids, desc="Pool Top-300 SAHI 2x2"):
            rec = records[idx_by_sid[sid]]
            base_030 = [p for p in preds_by_id[sid] if float(p["conf"]) >= CONF_THRESH]
            with Image.open(val_dir / rec["file_name"]) as im:
                rgb = im.convert("RGB")
                feats, merged_boxes = run_sahi_on_image(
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
            sahi_feats_map[sid] = feats
            sahi_boxes_map[sid] = [
                {"bbox": [round(float(v), 2) for v in b["bbox"]], "conf": round(float(b["conf"]), 5)}
                for b in merged_boxes
            ]

        with open(sahi_cache_path, "w", encoding="utf-8") as fh:
            json.dump(sahi_feats_map, fh, indent=2)
        with open(sahi_boxes_cache_path, "w", encoding="utf-8") as fh:
            json.dump(sahi_boxes_map, fh)

    X_sahi_short = np.array(
        [[sahi_feats_map[sid][k] for k in SAHI_FEATURE_KEYS] for sid in shortlist_sids],
        dtype=np.float32,
    )
    s1_short_arr = np.array([shortlist_s1_map[sid] for sid in shortlist_sids], dtype=np.float64)
    s2_short_arr = score_stage2(scorer_bundle, s1_short_arr, X_sahi_short)

    reranked = sorted(
        zip(shortlist_sids, s2_short_arr.tolist(), s1_short_arr.tolist()),
        key=lambda item: (-item[1], -item[2], item[0]),
    )
    elapsed_sec = time.perf_counter() - t0

    proposed_list = []
    for rank, (sid, s2_score, s1_score) in enumerate(reranked[:K], start=1):
        feats = sahi_feats_map[sid]
        proposed_list.append(
            {
                "rank": rank,
                "sample_id": sid,
                "stage1_score": round(float(s1_score), 6),
                "stage2_score": round(float(s2_score), 6),
                "sahi_unmatched_small_count": int(feats["sahi_unmatched_small_count"]),
                "sahi_unmatched_small_max_conf": round(float(feats["sahi_unmatched_small_max_conf"]), 4),
            }
        )

    baseline_sha256 = hash_selection_list(baseline_list)
    proposed_sha256 = hash_selection_list(proposed_list)
    combined_sha256 = hashlib.sha256(
        f"{baseline_sha256}:{proposed_sha256}".encode("utf-8")
    ).hexdigest()

    lock_payload = {
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pool_count": len(pool_sids),
        "k": K,
        "shortlist_n": shortlist_n,
        "proposed_runtime_sec": round(elapsed_sec, 2),
        "baseline_seed": BASELINE_SEED,
        "proposed_seed": None,
        "baseline_sha256": baseline_sha256,
        "proposed_sha256": proposed_sha256,
        "selection_sha256": combined_sha256,
        "baseline": baseline_list,
        "proposed": proposed_list,
        "shortlist_reranked_ids": [sid for sid, _, _ in reranked],
        "stage1_top_ids": [sid for sid, _ in stage1_ranked[:100]],
    }

    lock_path = ARTIFACTS_DIR / "locked_selection.json"
    with open(lock_path, "w", encoding="utf-8") as fh:
        json.dump(lock_payload, fh, indent=2)

    print(
        f"[locked] Pool={len(pool_sids)} | K={K} | Runtime={elapsed_sec:.1f}s\n"
        f"  baseline_sha256 = {baseline_sha256[:16]}...\n"
        f"  proposed_sha256 = {proposed_sha256[:16]}...\n"
        f"  Saved to {lock_path}"
    )


if __name__ == "__main__":
    main()
