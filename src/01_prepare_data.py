"""Step 1: Download COCO 2017 val2017, check rights, extract CLIP embeddings, cluster scenes, and write data_manifest.csv.

Strictly NEVER accesses the `annotations` field of instances_val2017.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    COCO_ANN_ZIP_URL,
    COCO_LICENSE_MAP,
    COCO_VAL_ZIP_URL,
    DATA_MANIFEST_COLUMNS,
    DATA_MANIFEST_PATH,
    DEV_RATIO,
    RIGHTS_CHECKED_BY,
    SCENE_COS_THRESH,
    SPLIT_SEED,
    ensure_output_dirs,
    get_cache_dir,
    get_torch_device,
    today_iso_vn,
)


def download_file(url: str, dest: Path) -> None:
    """Download a file with progress bar if not already present and non-empty."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cache hit] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[downloading] {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", "0"))
        with open(tmp, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                pbar.update(len(chunk))
    tmp.replace(dest)


def ensure_coco_val2017(cache_dir: Path) -> Tuple[Path, Path]:
    """Download and extract COCO val2017 images and instances_val2017.json."""
    val_dir = cache_dir / "val2017"
    ann_file = cache_dir / "annotations" / "instances_val2017.json"

    if not val_dir.exists() or len(list(val_dir.glob("*.jpg"))) < 5000:
        val_zip = cache_dir / "val2017.zip"
        download_file(COCO_VAL_ZIP_URL, val_zip)
        print("[extracting] val2017.zip ...")
        with zipfile.ZipFile(val_zip, "r") as zf:
            zf.extractall(cache_dir)

    if not ann_file.exists():
        ann_zip = cache_dir / "annotations_trainval2017.zip"
        download_file(COCO_ANN_ZIP_URL, ann_zip)
        print("[extracting] annotations/instances_val2017.json ...")
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extract("annotations/instances_val2017.json", path=cache_dir)

    return val_dir, ann_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def extract_clip_embeddings(
    image_paths: List[Path],
    cache_npy: Path,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract L2-normalized CLIP ViT-B-32 embeddings on GPU/CPU with caching."""
    if cache_npy.exists():
        arr = np.load(cache_npy)
        if arr.shape[0] == len(image_paths):
            print(f"[cache hit] CLIP embeddings: {arr.shape}")
            return arr

    import open_clip
    import torch

    device, dev_desc = get_torch_device()
    print(f"[CLIP] Extracting {CLIP_MODEL_NAME} ({CLIP_PRETRAINED}) on {dev_desc} ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
    )
    model = model.to(device).eval()

    all_feats: List[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(image_paths), batch_size), desc="CLIP embeddings"):
            batch_paths = image_paths[start : start + batch_size]
            imgs = []
            for p in batch_paths:
                with Image.open(p) as im:
                    imgs.append(preprocess(im.convert("RGB")))
            batch_tensor = torch.stack(imgs, dim=0).to(device)
            feats = model.encode_image(batch_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.detach().cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(all_feats, axis=0)
    np.save(cache_npy, embeddings)
    return embeddings


def cluster_scenes(
    embeddings: np.ndarray,
    sample_ids: List[str],
    cos_thresh: float = SCENE_COS_THRESH,
) -> List[str]:
    """Group near-duplicate or same-scene images via cosine threshold + Union-Find."""
    n = embeddings.shape[0]
    uf = UnionFind(n)

    # Chunked similarity matrix keeps peak RAM tiny even on constrained machines
    chunk = 1000
    for i in range(0, n, chunk):
        i_end = min(n, i + chunk)
        sim_block = embeddings[i:i_end] @ embeddings.T
        rows, cols = np.where(sim_block >= cos_thresh)
        for r, c in zip(rows.tolist(), cols.tolist()):
            gi = i + r
            if gi < c:
                uf.union(gi, c)

    comp_map: Dict[int, List[int]] = {}
    for idx in range(n):
        comp_map.setdefault(uf.find(idx), []).append(idx)

    # Deterministic ordering of scene IDs by lowest sample_id in each component
    ordered_comps = sorted(
        comp_map.values(),
        key=lambda members: min(sample_ids[m] for m in members),
    )

    group_ids = [""] * n
    for scene_num, members in enumerate(ordered_comps, start=1):
        gid = f"scene-{scene_num:04d}"
        for m in members:
            group_ids[m] = gid
    return group_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare COCO val2017 manifest and scene split.")
    parser.add_argument("--checked-by", default=RIGHTS_CHECKED_BY, help="Reviewer name for manifest")
    parser.add_argument("--batch-size", type=int, default=128, help="CLIP batch size")
    args = parser.parse_args()

    ensure_output_dirs()
    cache_dir = get_cache_dir()
    val_dir, ann_file = ensure_coco_val2017(cache_dir)

    print("[metadata] Reading image and license metadata ONLY (skipping annotations) ...")
    with open(ann_file, "r", encoding="utf-8") as fh:
        raw_meta = json.load(fh)

    # Immediately discard annotations so Step 1 cannot touch labels
    images_meta = sorted(raw_meta["images"], key=lambda item: int(item["id"]))
    del raw_meta

    records = []
    valid_paths: List[Path] = []
    valid_indices: List[int] = []
    access_date = today_iso_vn()

    for img_info in tqdm(images_meta, desc="Checking files & SHA-256"):
        coco_id = int(img_info["id"])
        file_name = str(img_info["file_name"])
        img_path = val_dir / file_name
        sample_id = f"coco-val-{coco_id:012d}"
        lic_id = int(img_info.get("license", -1))
        policy = COCO_LICENSE_MAP.get(lic_id)

        is_readable = False
        checksum = ""
        if img_path.exists():
            try:
                with Image.open(img_path) as im:
                    im.verify()
                checksum = f"sha256:{sha256_file(img_path)}"
                is_readable = True
            except Exception:
                is_readable = False

        if policy is None or not is_readable:
            license_ref = policy.license_ref if policy else "unknown"
            rights_status = "review"
            share_allowed = "no"
            share_priority = -1
        else:
            license_ref = policy.license_ref
            rights_status = policy.rights_status
            share_allowed = policy.share_allowed
            share_priority = policy.share_priority

        source_url = str(img_info.get("flickr_url") or img_info.get("coco_url") or "")
        rec = {
            "sample_id": sample_id,
            "coco_image_id": coco_id,
            "file_name": file_name,
            "width": int(img_info["width"]),
            "height": int(img_info["height"]),
            "license_id": lic_id,
            "source_name": "COCO-2017-val2017",
            "source_url": source_url,
            "source_version": "2017",
            "source_item_id": f"{coco_id:012d}",
            "access_date": access_date,
            "license_ref": license_ref,
            "rights_status": rights_status,
            "approved_use": "lab",
            "rights_checked_on": access_date,
            "rights_checked_by": args.checked_by,
            "share_allowed": share_allowed,
            "share_priority": share_priority,
            "transformations": "none",
            "checksum": checksum,
            "is_readable": is_readable,
        }
        idx = len(records)
        records.append(rec)
        if is_readable:
            valid_paths.append(img_path)
            valid_indices.append(idx)

    clip_npy = cache_dir / "clip_val2017.npy"
    valid_embeddings = extract_clip_embeddings(valid_paths, clip_npy, batch_size=args.batch_size)

    # Align embeddings to all records (unreadable files, if any, receive zero vector)
    full_emb = np.zeros((len(records), valid_embeddings.shape[1]), dtype=np.float32)
    for emb_row, rec_idx in zip(valid_embeddings, valid_indices):
        full_emb[rec_idx] = emb_row
    np.save(cache_dir / "clip_val2017_aligned.npy", full_emb)

    sample_ids = [r["sample_id"] for r in records]
    group_ids = cluster_scenes(full_emb, sample_ids, cos_thresh=SCENE_COS_THRESH)

    allowed_groups = sorted(
        {
            gid
            for rec, gid in zip(records, group_ids)
            if rec["rights_status"] == "allowed" and rec["is_readable"]
        }
    )
    rng = random.Random(SPLIT_SEED)
    shuffled_groups = list(allowed_groups)
    rng.shuffle(shuffled_groups)

    num_dev_groups = max(1, int(round(len(shuffled_groups) * DEV_RATIO)))
    dev_group_set = set(shuffled_groups[:num_dev_groups])

    role_counts = {"dev": 0, "pool": 0, "excluded": 0}
    for rec, gid in zip(records, group_ids):
        rec["group_id"] = gid
        if rec["rights_status"] != "allowed" or not rec["is_readable"]:
            rec["role"] = "excluded"
        elif gid in dev_group_set:
            rec["role"] = "dev"
        else:
            rec["role"] = "pool"
        role_counts[rec["role"]] += 1

    with open(DATA_MANIFEST_PATH, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DATA_MANIFEST_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow({col: rec[col] for col in DATA_MANIFEST_COLUMNS})

    with open(cache_dir / "sample_index.json", "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)

    print(
        f"[done] Wrote {len(records)} rows to {DATA_MANIFEST_PATH.name} | "
        f"scenes={len(set(group_ids))} | roles={role_counts}"
    )


if __name__ == "__main__":
    main()
