"""Fast (<10s) deterministic reproduction & audit demo for Day 16 Track A."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
from typing import Any, Dict, List

from config import (
    ARTIFACTS_DIR,
    BASELINE_SEED,
    DATA_MANIFEST_PATH,
    K,
    SELECTED_CSV_PATH,
    STAGE1_SHORTLIST,
    get_cache_dir,
)
from metrics import fisher_exact_two_sided, hash_selection_list, wilson_ci


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Top-K selection and verify summary.")
    parser.add_argument(
        "--verify-lock-only",
        action="store_true",
        help="Verify locked hashes & selected.csv without requiring full local cache.",
    )
    args = parser.parse_args()

    with open(ARTIFACTS_DIR / "locked_selection.json", "r", encoding="utf-8") as fh:
        locked = json.load(fh)

    if hash_selection_list(locked["baseline"]) != locked["baseline_sha256"]:
        raise RuntimeError("Baseline SHA-256 mismatch in locked_selection.json")
    if hash_selection_list(locked["proposed"]) != locked["proposed_sha256"]:
        raise RuntimeError("Proposed SHA-256 mismatch in locked_selection.json")

    with open(SELECTED_CSV_PATH, "r", encoding="utf-8") as fh:
        sel_rows = list(csv.DictReader(fh))

    csv_base = [{"rank": int(r["rank"]), "sample_id": r["sample_id"]} for r in sel_rows if r["method"] == "baseline"]
    csv_prop = [{"rank": int(r["rank"]), "sample_id": r["sample_id"]} for r in sel_rows if r["method"] == "proposed"]

    if hash_selection_list(csv_base) != locked["baseline_sha256"]:
        raise RuntimeError("selected.csv baseline does not match locked_selection.json")
    if hash_selection_list(csv_prop) != locked["proposed_sha256"]:
        raise RuntimeError("selected.csv proposed does not match locked_selection.json")

    cache_dir = get_cache_dir()
    if not args.verify_lock_only and (cache_dir / "clip_val2017_aligned.npy").exists():
        import numpy as np
        from scoring import SAHI_FEATURE_KEYS, score_stage1, score_stage2

        # Full deterministic recomputation from cached features + frozen dev_scorer.pkl
        with open(DATA_MANIFEST_PATH, "r", encoding="utf-8") as fh:
            manifest_rows = list(csv.DictReader(fh))
        with open(cache_dir / "sample_index.json", "r", encoding="utf-8") as fh:
            records = json.load(fh)
        idx_by_sid = {r["sample_id"]: i for i, r in enumerate(records)}

        pool_sids = sorted(
            r["sample_id"]
            for r in manifest_rows
            if r["role"] == "pool" and r["rights_status"] == "allowed"
        )
        repro_base = [
            {"rank": r, "sample_id": sid}
            for r, sid in enumerate(random.Random(BASELINE_SEED).sample(pool_sids, K), start=1)
        ]
        assert hash_selection_list(repro_base) == locked["baseline_sha256"], "Baseline recomputation mismatch!"

        clip_emb = np.load(cache_dir / "clip_val2017_aligned.npy")
        X_tab_all = np.load(cache_dir / "stage1_tabular_all.npy")
        with open(ARTIFACTS_DIR / "dev_scorer.pkl", "rb") as fh:
            scorer_bundle = pickle.load(fh)
        with open(cache_dir / "pool_top300_sahi2x2.json", "r", encoding="utf-8") as fh:
            sahi_feats_map = json.load(fh)

        pool_indices = [idx_by_sid[s] for s in pool_sids]
        s1_scores = score_stage1(scorer_bundle, clip_emb[pool_indices], X_tab_all[pool_indices])
        shortlist = sorted(
            zip(pool_sids, s1_scores.tolist()),
            key=lambda item: (-item[1], item[0]),
        )[: min(STAGE1_SHORTLIST, len(pool_sids))]
        short_sids = [s for s, _ in shortlist]
        short_s1 = np.array([sc for _, sc in shortlist], dtype=np.float64)
        X_sahi = np.array([[sahi_feats_map[s][k] for k in SAHI_FEATURE_KEYS] for s in short_sids], dtype=np.float32)
        s2_scores = score_stage2(scorer_bundle, short_s1, X_sahi)
        reranked = sorted(
            zip(short_sids, s2_scores.tolist(), short_s1.tolist()),
            key=lambda item: (-item[1], -item[2], item[0]),
        )[:K]
        repro_prop = [{"rank": r, "sample_id": s} for r, (s, _, _) in enumerate(reranked, start=1)]
        assert hash_selection_list(repro_prop) == locked["proposed_sha256"], "Proposed recomputation mismatch!"
        print("[recomputed] Full deterministic Stage-1 & Stage-2 Top-50 matched SHA-256 byte-for-byte.")

    base_hits = sum(1 for r in sel_rows if r["method"] == "baseline" and r["verified"] == "true")
    prop_hits = sum(1 for r in sel_rows if r["method"] == "proposed" and r["verified"] == "true")
    base_ci = wilson_ci(base_hits, K)
    prop_ci = wilson_ci(prop_hits, K)
    diff_pp = (prop_hits / K - base_hits / K) * 100.0
    p_val = fisher_exact_two_sided(prop_hits, K, base_hits, K)

    print(
        f"Lock verified: baseline_sha256={locked['baseline_sha256'][:12]}... | "
        f"proposed_sha256={locked['proposed_sha256'][:12]}...\n"
        f"Baseline (Random, seed={BASELINE_SEED}): {base_hits}/{K} ({base_hits/K*100:.1f}%, 95% CI [{base_ci[0]*100:.1f}%, {base_ci[1]*100:.1f}%])\n"
        f"Proposed (2-Stage + SAHI 2x2):   {prop_hits}/{K} ({prop_hits/K*100:.1f}%, 95% CI [{prop_ci[0]*100:.1f}%, {prop_ci[1]*100:.1f}%])\n"
        f"Gain: +{diff_pp:.1f} percentage points | Fisher exact p-value = {p_val:.3e}"
    )


if __name__ == "__main__":
    main()
