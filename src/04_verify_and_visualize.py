"""Step 4: Verify locked selection blindly against COCO GT, run bonus SAHI 3x3 & P@K, and render legal figures."""

from __future__ import annotations

import csv
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from tqdm import tqdm

from config import (
    ARTIFACTS_DIR,
    BASELINE_SEED,
    CONF_THRESH,
    DATA_MANIFEST_PATH,
    EVALUATION_UNIT,
    FIGURES_DIR,
    GROUP_ID,
    IOU_THRESH,
    K,
    NEAR_SMALL_MAX_PX,
    NMS_IOU,
    PERSON_CLASS_ID_COCO,
    POOL_NAME,
    SAHI_BONUS_GRID,
    SAHI_CONF_MIN,
    SAHI_GRID,
    SAHI_NMS_IOU,
    SAHI_OVERLAP,
    SCHEMA_VERSION,
    SELECTED_CSV_COLUMNS,
    SELECTED_CSV_PATH,
    SMALL_HEIGHT_PX,
    SUBMISSION_JSON_PATH,
    TRACK,
    YOLO_IMGSZ,
    YOLO_WEIGHTS,
    ensure_output_dirs,
    get_cache_dir,
    get_torch_device,
)
from metrics import (
    box_height,
    coco_xywh_to_xyxy,
    compute_iou,
    evaluate_image_target_failure,
    fisher_exact_two_sided,
    hash_selection_list,
    wilson_ci,
)
from sahi_utils import run_sahi_on_image
from scoring import SAHI_FEATURE_KEYS, score_stage2


def classify_false_positive(
    eval_res: Dict[str, Any],
    sahi_boxes: Sequence[Dict[str, Any]],
) -> str:
    """Categorize why a top-ranked proposed image has verified=false."""
    unmatched_gt_indices = [
        i
        for i, gbox in enumerate(eval_res["noncrowd_gt_boxes"])
        if all(m[1] != i for m in eval_res["matched_pairs"])
    ]
    for gi in unmatched_gt_indices:
        h = eval_res["noncrowd_gt_heights"][gi]
        if SMALL_HEIGHT_PX <= h < NEAR_SMALL_MAX_PX + 6.0:
            return "near_boundary_height (>=32px)"

    # Check if SAHI unmatched small detections overlap crowd annotations (iscrowd=1)
    unmatched_sahi_small = [
        b
        for b in sahi_boxes
        if 0.0 < box_height(b["bbox"]) < SMALL_HEIGHT_PX
        and all(compute_iou(b["bbox"], ap["bbox"]) < IOU_THRESH for ap in eval_res["active_preds"])
    ]
    for sb in unmatched_sahi_small:
        if any(compute_iou(sb["bbox"], cb) >= 0.25 for cb in eval_res["crowd_gt_boxes"]):
            return "crowd_region (iscrowd=1)"

    for sb in unmatched_sahi_small:
        if any(compute_iou(sb["bbox"], gb) >= 0.20 for gb in eval_res["noncrowd_gt_boxes"]):
            return "low_iou_or_already_matched_gt"

    if eval_res["num_gt_small"] > 0 and eval_res["num_missed_small"] == 0:
        return "small_person_already_detected"

    return "sahi_false_alarm_or_missing_gt"


def render_case_figure(
    out_path: Path,
    img_path: Path,
    manifest_row: Dict[str, str],
    method_rank: int,
    verified: bool,
    eval_res: Dict[str, Any],
    sahi_boxes: Sequence[Dict[str, Any]],
    subtitle_note: str,
) -> None:
    """Render a crisp 2-panel (Full Image + Zoomed Inset) annotated visual evidence figure."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
    img_w, img_h = rgb.size

    # Choose zoom center: missed small person -> matched small -> top SAHI small box -> center
    focus_box = None
    if eval_res["missed_small_boxes"]:
        focus_box = eval_res["missed_small_boxes"][0]["bbox"]
    elif sahi_boxes:
        small_sahi = sorted(
            [b for b in sahi_boxes if box_height(b["bbox"]) < NEAR_SMALL_MAX_PX],
            key=lambda b: float(b["conf"]),
            reverse=True,
        )
        focus_box = (small_sahi[0]["bbox"] if small_sahi else sahi_boxes[0]["bbox"])
    elif eval_res["noncrowd_gt_boxes"]:
        focus_box = eval_res["noncrowd_gt_boxes"][0]
    else:
        focus_box = [img_w * 0.25, img_h * 0.25, img_w * 0.75, img_h * 0.75]

    cx = 0.5 * (focus_box[0] + focus_box[2])
    cy = 0.5 * (focus_box[1] + focus_box[3])
    half_crop = max(64.0, min(img_w, img_h) * 0.18)
    zx1 = max(0.0, cx - half_crop)
    zy1 = max(0.0, cy - half_crop)
    zx2 = min(float(img_w), cx + half_crop)
    zy2 = min(float(img_h), cy + half_crop)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=150)
    status_label = "VERIFIED TRUE (Missed Small Person)" if verified else "VERIFIED FALSE"
    status_color = "#15803d" if verified else "#b91c1c"

    fig.suptitle(
        f"Proposed Rank #{method_rank} | {manifest_row['sample_id']} ({manifest_row['group_id']}) — {status_label}",
        fontsize=12,
        fontweight="bold",
        color=status_color,
        y=0.98,
    )

    for panel_idx, ax in enumerate(axes):
        ax.imshow(rgb)
        if panel_idx == 1:
            ax.set_xlim(zx1, zx2)
            ax.set_ylim(zy2, zy1)
            ax.set_title("Zoomed Target Region (4x Context)", fontsize=10)
        else:
            ax.set_title("Full Image Overview", fontsize=10)
            zoom_rect = patches.Rectangle(
                (zx1, zy1),
                zx2 - zx1,
                zy2 - zy1,
                linewidth=1.4,
                edgecolor="#facc15",
                facecolor="none",
                linestyle=":",
            )
            ax.add_patch(zoom_rect)

        # Crowd GT (orange dotted)
        for cb in eval_res["crowd_gt_boxes"]:
            ax.add_patch(
                patches.Rectangle(
                    (cb[0], cb[1]), cb[2] - cb[0], cb[3] - cb[1],
                    linewidth=1.5, edgecolor="#ea580c", facecolor="none", linestyle=":"
                )
            )

        # Base YOLOv8n >= 0.30 (blue solid)
        for bp in eval_res["active_preds"]:
            b = bp["bbox"]
            ax.add_patch(
                patches.Rectangle(
                    (b[0], b[1]), b[2] - b[0], b[3] - b[1],
                    linewidth=1.7, edgecolor="#2563eb", facecolor="none"
                )
            )

        # SAHI 2x2 >= 0.25 (green solid)
        for sb in sahi_boxes:
            if float(sb["conf"]) < 0.25:
                continue
            b = sb["bbox"]
            ax.add_patch(
                patches.Rectangle(
                    (b[0], b[1]), b[2] - b[0], b[3] - b[1],
                    linewidth=1.6, edgecolor="#16a34a", facecolor="none"
                )
            )

        # Missed small GT (red dashed)
        for ms in eval_res["missed_small_boxes"]:
            b = ms["bbox"]
            ax.add_patch(
                patches.Rectangle(
                    (b[0], b[1]), b[2] - b[0], b[3] - b[1],
                    linewidth=2.1, edgecolor="#e11d48", facecolor="none", linestyle="--"
                )
            )
            if panel_idx == 1:
                ax.text(
                    b[0], max(4, b[1] - 4),
                    f"Missed GT h={ms['height_px']:.1f}px",
                    color="white", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor="#e11d48", alpha=0.85, pad=1.5, edgecolor="none"),
                )

        ax.axis("off")

    legend_handles = [
        patches.Patch(edgecolor="#e11d48", facecolor="none", linestyle="--", linewidth=2, label="Missed GT person (<32px)"),
        patches.Patch(edgecolor="#2563eb", facecolor="none", linewidth=2, label="Base YOLOv8n (>=0.30)"),
        patches.Patch(edgecolor="#16a34a", facecolor="none", linewidth=2, label="SAHI 2x2 YOLOv8n (>=0.25)"),
        patches.Patch(edgecolor="#ea580c", facecolor="none", linestyle=":", linewidth=2, label="COCO iscrowd=1"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.06))
    fig.text(
        0.5,
        0.01,
        f"{subtitle_note} | License: {manifest_row['license_ref']} (share_allowed={manifest_row['share_allowed']}) | {manifest_row['source_url']}",
        ha="center",
        fontsize=8,
        color="#334155",
    )
    plt.tight_layout(rect=[0.0, 0.11, 1.0, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_summary_charts(
    ablation_data: Dict[str, Any],
    summary_data: Dict[str, Any],
    bonus_data: Dict[str, Any],
) -> None:
    # Chart 1: Dev 5-fold GroupKFold ablation
    methods_order = [
        ("A0_random_expected", "Random\n(Expected)"),
        ("A1_clip_only", "A1: CLIP\nOnly"),
        ("A2_subthreshold_only", "A2: Sub-thresh\n(0.05-0.30)"),
        ("A3_stage1_combined", "A3: Stage 1\n(CLIP+Sub)"),
        ("A4_two_stage_hybrid", "A4: 2-Stage\n(+SAHI 2x2)"),
    ]
    labels = [lbl for _, lbl in methods_order]
    p50_vals = [ablation_data["methods"][key]["oof_precision_at_50"] * 100.0 for key, _ in methods_order]
    prauc_vals = [ablation_data["methods"][key]["oof_pr_auc"] for key, _ in methods_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    colors = ["#94a3b8", "#3b82f6", "#0ea5e9", "#6366f1", "#16a34a"]
    bars1 = ax1.bar(labels, p50_vals, color=colors, width=0.58)
    ax1.set_ylabel("Precision@50 (%)")
    ax1.set_title("Dev 5-Fold GroupKFold: OOF Precision@50")
    ax1.set_ylim(0, max(p50_vals) * 1.18 + 5)
    for b, val in zip(bars1, p50_vals):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    bars2 = ax2.bar(labels, prauc_vals, color=colors, width=0.58)
    ax2.set_ylabel("PR-AUC")
    ax2.set_title("Dev 5-Fold GroupKFold: OOF PR-AUC")
    ax2.set_ylim(0, max(prauc_vals) * 1.18 + 0.05)
    for b, val in zip(bars2, prauc_vals):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle(f"Ablation Study on Dev Split (n={ablation_data['dev_total']} images, prevalence={ablation_data['dev_prevalence']*100:.1f}%)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "dev_ablation.png", dpi=150)
    plt.close(fig)

    # Chart 2: Pool Comparison + Precision@K Bonus Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=150)
    base_pct = summary_data["baseline"]["rate"] * 100.0
    prop_pct = summary_data["proposed"]["rate"] * 100.0
    base_ci = [v * 100.0 for v in summary_data["baseline"]["wilson_ci95"]]
    prop_ci = [v * 100.0 for v in summary_data["proposed"]["wilson_ci95"]]

    y_err = [
        [base_pct - base_ci[0], prop_pct - prop_ci[0]],
        [base_ci[1] - base_pct, prop_ci[1] - prop_pct],
    ]
    bars = ax1.bar(
        [f"Baseline\n(Random, seed={BASELINE_SEED})", "Proposed\n(2-Stage + SAHI 2x2)"],
        [base_pct, prop_pct],
        yerr=y_err,
        capsize=6,
        color=["#64748b", "#16a34a"],
        width=0.50,
    )
    ax1.set_ylabel("Target Failure Discovery Rate (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title(
        f"Pool Evaluation (K={K}) | +{summary_data['diff_pp']:.1f} pp "
        f"(Fisher p={summary_data['fisher_p_value']:.2e})"
    )
    for bar, cnt, pct in zip(
        bars,
        [summary_data["baseline"]["hits"], summary_data["proposed"]["hits"]],
        [base_pct, prop_pct],
    ):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            min(96.0, pct + 8.5),
            f"{cnt}/{K} ({pct:.1f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    ks = bonus_data["ks"]
    ax2.plot(ks, [v * 100 for v in bonus_data["stage1_precision_at_k"]], marker="o", label="Stage 1 (CLIP + Sub-thresh)", color="#3b82f6")
    ax2.plot(ks, [v * 100 for v in bonus_data["stage2_sahi2x2_precision_at_k"]], marker="s", linewidth=2.2, label="Stage 2 (SAHI 2x2 Rerank)", color="#16a34a")
    ax2.plot(ks, [v * 100 for v in bonus_data["stage2_sahi3x3_precision_at_k"]], marker="^", linestyle="--", label="Bonus: SAHI 3x3 Rerank", color="#9333ea")
    ax2.axhline(summary_data["pool_prevalence"] * 100, color="#64748b", linestyle=":", label=f"Pool Prevalence ({summary_data['pool_prevalence']*100:.1f}%)")
    ax2.set_xlabel("Top-K Budget")
    ax2.set_ylabel("Precision@K (%)")
    ax2.set_title("Bonus: Precision@K Curve & SAHI 2x2 vs 3x3")
    ax2.set_ylim(0, 105)
    ax2.set_xticks(ks)
    ax2.legend(fontsize=8.2, loc="lower left")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "pool_results_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ensure_output_dirs()
    cache_dir = get_cache_dir()
    val_dir = cache_dir / "val2017"
    ann_file = cache_dir / "annotations" / "instances_val2017.json"

    with open(ARTIFACTS_DIR / "locked_selection.json", "r", encoding="utf-8") as fh:
        locked = json.load(fh)

    # Verify cryptographic integrity of locked selection before opening pool labels
    if hash_selection_list(locked["baseline"]) != locked["baseline_sha256"]:
        raise RuntimeError("Baseline selection hash mismatch!")
    if hash_selection_list(locked["proposed"]) != locked["proposed_sha256"]:
        raise RuntimeError("Proposed selection hash mismatch!")
    print("[verified lock] SHA-256 integrity confirmed. Opening ground-truth annotations for blind evaluation...")

    with open(DATA_MANIFEST_PATH, "r", encoding="utf-8") as fh:
        manifest_by_sid = {row["sample_id"]: row for row in csv.DictReader(fh)}

    with open(cache_dir / "sample_index.json", "r", encoding="utf-8") as fh:
        records = json.load(fh)
    rec_by_sid = {r["sample_id"]: r for r in records}

    with open(cache_dir / "yolov8n_base_preds.json", "r", encoding="utf-8") as fh:
        preds_by_id = json.load(fh)

    with open(cache_dir / "pool_top300_sahi2x2_boxes.json", "r", encoding="utf-8") as fh:
        sahi2x2_boxes_map = json.load(fh)

    with open(ann_file, "r", encoding="utf-8") as fh:
        ann_data = json.load(fh)

    pool_sids = [sid for sid, row in manifest_by_sid.items() if row["role"] == "pool"]
    pool_cids = {int(rec_by_sid[sid]["coco_image_id"]) for sid in pool_sids}
    gt_pool_by_cid: Dict[int, List[Dict[str, Any]]] = {cid: [] for cid in pool_cids}
    for ann in ann_data["annotations"]:
        cid = int(ann["image_id"])
        if cid in gt_pool_by_cid and int(ann["category_id"]) == PERSON_CLASS_ID_COCO:
            gt_pool_by_cid[cid].append({"bbox": ann["bbox"], "iscrowd": int(ann.get("iscrowd", 0))})
    del ann_data

    # Evaluate pool prevalence (reported transparently after unlocking)
    pool_eval_cache: Dict[str, Dict[str, Any]] = {}
    for sid in pool_sids:
        cid = int(rec_by_sid[sid]["coco_image_id"])
        pool_eval_cache[sid] = evaluate_image_target_failure(
            gt_persons=gt_pool_by_cid[cid],
            pred_persons=preds_by_id[sid],
            conf_thresh=CONF_THRESH,
            iou_thresh=IOU_THRESH,
            small_height_px=SMALL_HEIGHT_PX,
        )
    pool_positives = sum(1 for v in pool_eval_cache.values() if v["has_target_failure"])
    pool_prevalence = pool_positives / max(1, len(pool_sids))

    # Clear old sample figures so stale figures never linger
    for old_png in FIGURES_DIR.glob("*.png"):
        old_png.unlink()

    # Select up to 3 TP and 3 FP images strictly with share_allowed == "yes", prioritizing CC BY / PD
    def share_sort_key(sid: str, rank: int) -> Tuple[int, int]:
        prio = int(rec_by_sid[sid].get("share_priority", 2))
        return (prio if prio > 0 else 9, rank)

    proposed_items = locked["proposed"]
    tp_candidates = []
    fp_candidates = []
    fp_breakdown: Dict[str, int] = {}

    for item in proposed_items:
        sid = item["sample_id"]
        eval_res = pool_eval_cache[sid]
        verified = bool(eval_res["has_target_failure"])
        m_row = manifest_by_sid[sid]
        if not verified:
            cat = classify_false_positive(eval_res, sahi2x2_boxes_map.get(sid, []))
            fp_breakdown[cat] = fp_breakdown.get(cat, 0) + 1
        if m_row["share_allowed"] == "yes":
            if verified:
                tp_candidates.append((share_sort_key(sid, item["rank"]), item, eval_res))
            else:
                cat = classify_false_positive(eval_res, sahi2x2_boxes_map.get(sid, []))
                fp_candidates.append((share_sort_key(sid, item["rank"]), item, eval_res, cat))

    tp_candidates.sort(key=lambda x: x[0])
    fp_candidates.sort(key=lambda x: x[0])

    ref_by_proposed_sid: Dict[str, str] = {}
    visualized_cases: List[Dict[str, Any]] = []

    for idx, (_, item, eval_res) in enumerate(tp_candidates[:3], start=1):
        sid = item["sample_id"]
        fname = f"tp_{idx:02d}_{sid}.png"
        rel_ref = f"evidence/figures/{fname}"
        render_case_figure(
            out_path=FIGURES_DIR / fname,
            img_path=val_dir / rec_by_sid[sid]["file_name"],
            manifest_row=manifest_by_sid[sid],
            method_rank=item["rank"],
            verified=True,
            eval_res=eval_res,
            sahi_boxes=sahi2x2_boxes_map.get(sid, []),
            subtitle_note=f"Missed small person count={eval_res['num_missed_small']} | Stage2={item['stage2_score']:.2f}",
        )
        ref_by_proposed_sid[sid] = rel_ref
        visualized_cases.append({"kind": "TP", "rank": item["rank"], "sample_id": sid, "file": rel_ref, "license": manifest_by_sid[sid]["license_ref"]})

    # Pick diverse FP categories first when available
    chosen_fps = []
    seen_cats = set()
    for cand in fp_candidates:
        if cand[3] not in seen_cats:
            chosen_fps.append(cand)
            seen_cats.add(cand[3])
        if len(chosen_fps) >= 3:
            break
    for cand in fp_candidates:
        if len(chosen_fps) >= 3:
            break
        if cand not in chosen_fps:
            chosen_fps.append(cand)

    for idx, (_, item, eval_res, cat) in enumerate(chosen_fps, start=1):
        sid = item["sample_id"]
        fname = f"fp_{idx:02d}_{sid}.png"
        rel_ref = f"evidence/figures/{fname}"
        render_case_figure(
            out_path=FIGURES_DIR / fname,
            img_path=val_dir / rec_by_sid[sid]["file_name"],
            manifest_row=manifest_by_sid[sid],
            method_rank=item["rank"],
            verified=False,
            eval_res=eval_res,
            sahi_boxes=sahi2x2_boxes_map.get(sid, []),
            subtitle_note=f"Error mode: {cat} | Stage2={item['stage2_score']:.2f}",
        )
        ref_by_proposed_sid[sid] = rel_ref
        visualized_cases.append({"kind": "FP", "rank": item["rank"], "sample_id": sid, "error_mode": cat, "file": rel_ref, "license": manifest_by_sid[sid]["license_ref"]})

    # Write evidence/selected.csv (exact 5 columns, 100 rows)
    csv_rows = []
    base_hits = 0
    for item in locked["baseline"]:
        sid = item["sample_id"]
        verified = bool(pool_eval_cache[sid]["has_target_failure"])
        base_hits += int(verified)
        csv_rows.append(
            {
                "method": "baseline",
                "rank": item["rank"],
                "sample_id": sid,
                "verified": "true" if verified else "false",
                "reference": "README.md#doi-chung-va-ket-qua",
            }
        )

    prop_hits = 0
    for item in locked["proposed"]:
        sid = item["sample_id"]
        verified = bool(pool_eval_cache[sid]["has_target_failure"])
        prop_hits += int(verified)
        csv_rows.append(
            {
                "method": "proposed",
                "rank": item["rank"],
                "sample_id": sid,
                "verified": "true" if verified else "false",
                "reference": ref_by_proposed_sid.get(sid, "README.md#doi-chung-va-ket-qua"),
            }
        )

    with open(SELECTED_CSV_PATH, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SELECTED_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)

    base_rate = base_hits / K
    prop_rate = prop_hits / K
    diff_pp = (prop_rate - base_rate) * 100.0
    p_val = fisher_exact_two_sided(prop_hits, K, base_hits, K)

    # Bonus: SAHI 3x3 on same Stage-1 Top-300 shortlist + Precision@K curve
    shortlist_sids = locked["shortlist_reranked_ids"]
    import pickle as _pickle
    from ultralytics import YOLO

    device, _ = get_torch_device()
    with open(ARTIFACTS_DIR / "dev_scorer.pkl", "rb") as fh:
        scorer_bundle = _pickle.load(fh)
    pool_sids_sorted = sorted([sid for sid, r in manifest_by_sid.items() if r["role"] == "pool" and r["rights_status"] == "allowed"])
    pool_idx_map = {sid: i for i, sid in enumerate(pool_sids_sorted)}
    s1_all = np.load(cache_dir / "pool_stage1_scores.npy")

    sahi3_cache = cache_dir / "pool_top300_sahi3x3.json"
    t3_start = time.perf_counter()
    if sahi3_cache.exists():
        with open(sahi3_cache, "r", encoding="utf-8") as fh:
            sahi3_feats_map = json.load(fh)
    else:
        model = YOLO(YOLO_WEIGHTS)
        sahi3_feats_map = {}
        print(f"[Bonus] Running SAHI {SAHI_BONUS_GRID}x{SAHI_BONUS_GRID} on Top-{len(shortlist_sids)} candidates ...")
        for sid in tqdm(shortlist_sids, desc="Bonus SAHI 3x3"):
            rec = rec_by_sid[sid]
            base_030 = [p for p in preds_by_id[sid] if float(p["conf"]) >= CONF_THRESH]
            with Image.open(val_dir / rec["file_name"]) as im:
                feats3, _ = run_sahi_on_image(
                    model=model,
                    img_pil=im.convert("RGB"),
                    base_preds_conf030=base_030,
                    grid=SAHI_BONUS_GRID,
                    overlap=SAHI_OVERLAP,
                    conf_min=SAHI_CONF_MIN,
                    imgsz=YOLO_IMGSZ,
                    nms_iou=SAHI_NMS_IOU,
                    match_iou=IOU_THRESH,
                    small_height_px=SMALL_HEIGHT_PX,
                    near_small_max_px=NEAR_SMALL_MAX_PX,
                    device=device,
                )
            sahi3_feats_map[sid] = feats3
        with open(sahi3_cache, "w", encoding="utf-8") as fh:
            json.dump(sahi3_feats_map, fh, indent=2)
    t3_sec = time.perf_counter() - t3_start

    s1_short = np.array([float(s1_all[pool_idx_map[sid]]) for sid in shortlist_sids], dtype=np.float64)
    X_sahi3_short = np.array([[sahi3_feats_map[sid][k] for k in SAHI_FEATURE_KEYS] for sid in shortlist_sids], dtype=np.float32)
    s2_sahi3_scores = score_stage2(scorer_bundle, s1_short, X_sahi3_short)
    sahi3_ranked_ids = [
        sid for sid, _, _ in sorted(
            zip(shortlist_sids, s2_sahi3_scores.tolist(), s1_short.tolist()),
            key=lambda x: (-x[1], -x[2], x[0]),
        )
    ]

    stage1_ranked_all = [
        sid for sid, _ in sorted(
            zip(pool_sids_sorted, s1_all.tolist()),
            key=lambda x: (-x[1], x[0]),
        )
    ]

    ks = [10, 20, 30, 50, 100]
    bonus_data = {
        "ks": ks,
        "stage1_precision_at_k": [sum(pool_eval_cache[s]["has_target_failure"] for s in stage1_ranked_all[:kv]) / kv for kv in ks],
        "stage2_sahi2x2_precision_at_k": [sum(pool_eval_cache[s]["has_target_failure"] for s in shortlist_sids[:kv]) / kv for kv in ks],
        "stage2_sahi3x3_precision_at_k": [sum(pool_eval_cache[s]["has_target_failure"] for s in sahi3_ranked_ids[:kv]) / kv for kv in ks],
        "sahi3x3_runtime_sec": round(t3_sec, 2),
    }

    summary_data = {
        "pool_total": len(pool_sids),
        "pool_positives": pool_positives,
        "pool_prevalence": round(pool_prevalence, 6),
        "k": K,
        "baseline": {
            "hits": base_hits,
            "rate": round(base_rate, 6),
            "wilson_ci95": [round(v, 6) for v in wilson_ci(base_hits, K)],
        },
        "proposed": {
            "hits": prop_hits,
            "rate": round(prop_rate, 6),
            "wilson_ci95": [round(v, 6) for v in wilson_ci(prop_hits, K)],
        },
        "diff_pp": round(diff_pp, 2),
        "fisher_p_value": p_val,
        "fp_error_breakdown": fp_breakdown,
        "visualized_cases": visualized_cases,
    }

    with open(ARTIFACTS_DIR / "verification_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary_data, fh, indent=2, ensure_ascii=False)
    with open(ARTIFACTS_DIR / "bonus_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(bonus_data, fh, indent=2, ensure_ascii=False)

    with open(ARTIFACTS_DIR / "dev_ablation_results.json", "r", encoding="utf-8") as fh:
        ablation_data = json.load(fh)
    render_summary_charts(ablation_data, summary_data, bonus_data)

    # Update submission.json with verified protocol details
    submission_payload = {
        "schema": SCHEMA_VERSION,
        "group_id": GROUP_ID,
        "track": TRACK,
        "status": "completed",
        "protocol": {
            "pool": POOL_NAME,
            "evaluation_unit": EVALUATION_UNIT,
            "baseline": {
                "name": "Lấy mẫu ngẫu nhiên đồng đều trên kho ứng viên pool",
                "seed": BASELINE_SEED,
            },
            "proposed": {
                "name": "Khai thác lỗi 2 tầng (CLIP ViT-B-32 + Sub-threshold YOLOv8n -> SAHI 2x2 Self-Consistency Reranking)",
                "seed": None,
            },
            "split_rule": "Gom cụm ảnh cùng cảnh/gần trùng lặp bằng cosine similarity >= 0.88 trên CLIP ViT-B-32 (Union-Find -> group_id scene-XXXX), sau đó chia ngẫu nhiên theo cụm (seed=42): 20% cụm vào dev, 80% cụm vào pool (0% trùng cảnh).",
            "verification_rule": "Khóa danh sách Top-50 (SHA-256) trước khi mở annotations/instances_val2017.json cho pool. Dùng YOLOv8n (imgsz=640, conf>=0.30, NMS iou=0.70) khớp 1-1 tham lam theo độ tin cậy giảm dần với toàn bộ GT person (iscrowd==0) ở ngưỡng IoU >= 0.50.",
            "k": K,
            "target_failure": "Ảnh có ít nhất một người nhỏ (nhãn GT person với iscrowd==0 và chiều cao 0 < h < 32 px trên ảnh gốc) không được ghép khớp với bất kỳ dự đoán nào của YOLOv8n (conf >= 0.30, IoU >= 0.50).",
        },
    }
    with open(SUBMISSION_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(submission_payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(
        f"[verification complete]\n"
        f"  Pool prevalence: {pool_positives}/{len(pool_sids)} ({pool_prevalence*100:.2f}%)\n"
        f"  Baseline: {base_hits}/{K} ({base_rate*100:.1f}%)\n"
        f"  Proposed: {prop_hits}/{K} ({prop_rate*100:.1f}%)\n"
        f"  Diff: +{diff_pp:.1f} pp | Fisher p = {p_val:.3e}\n"
        f"  Rendered {len(visualized_cases)} case figures + 2 summary charts in {FIGURES_DIR}"
    )


if __name__ == "__main__":
    main()
