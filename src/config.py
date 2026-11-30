"""Shared configuration, runtime detection, and license metadata for Day 16 Track A."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
EVIDENCE_DIR = REPO_ROOT / "evidence"
FIGURES_DIR = EVIDENCE_DIR / "figures"
DATA_MANIFEST_PATH = REPO_ROOT / "data_manifest.csv"
SELECTED_CSV_PATH = EVIDENCE_DIR / "selected.csv"
SUBMISSION_JSON_PATH = REPO_ROOT / "submission.json"
README_PATH = REPO_ROOT / "README.md"

# Submission / team metadata
SCHEMA_VERSION = "day16-codex-v1"
TRACK = "A"
GROUP_ID = os.environ.get("DAY16_GROUP_ID", "2A202603065")
RIGHTS_CHECKED_BY = os.environ.get("DAY16_RIGHTS_CHECKED_BY", "Nhom-2A202603065")

# Protocol constants (locked experimental design)
POOL_NAME = "coco-val2017-pool-v1"
EVALUATION_UNIT = "image"
K = 50
BASELINE_SEED = 16
SPLIT_SEED = 42
DEV_RATIO = 0.20

# Detector & failure definition
YOLO_WEIGHTS = "yolov8n.pt"
YOLO_IMGSZ = 640
CONF_THRESH = 0.30
LOW_CONF_MIN = 0.05
NMS_IOU = 0.70
IOU_THRESH = 0.50
SMALL_HEIGHT_PX = 32.0
NEAR_SMALL_MAX_PX = 42.0
PERSON_CLASS_ID_YOLO = 0   # Ultralytics COCO class 0 == person
PERSON_CLASS_ID_COCO = 1   # COCO JSON category_id 1 == person

# Two-stage mining hyperparameters
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
SCENE_COS_THRESH = 0.88
STAGE1_SHORTLIST = 300
SAHI_GRID = 2
SAHI_OVERLAP = 0.20
SAHI_BONUS_GRID = 3
SAHI_CONF_MIN = 0.10
SAHI_NMS_IOU = 0.50

# COCO 2017 val2017 official URLs
COCO_VAL_ZIP_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# Exact required CSV headers (MUST NEVER be modified)
DATA_MANIFEST_COLUMNS = [
    "sample_id",
    "source_name",
    "source_url",
    "source_version",
    "source_item_id",
    "access_date",
    "license_ref",
    "rights_status",
    "approved_use",
    "rights_checked_on",
    "rights_checked_by",
    "share_allowed",
    "transformations",
    "checksum",
    "role",
    "group_id",
]

SELECTED_CSV_COLUMNS = [
    "method",
    "rank",
    "sample_id",
    "verified",
    "reference",
]


@dataclass(frozen=True)
class LicensePolicy:
    license_ref: str
    rights_status: str
    share_allowed: str
    # 1 = CC BY / PD (best for derivative bbox plots), 2 = NC/SA shareable, 0 = ND (no share)
    share_priority: int


# Official COCO / Flickr 8 license IDs from instances_val2017.json -> "licenses"
COCO_LICENSE_MAP: Dict[int, LicensePolicy] = {
    1: LicensePolicy("CC-BY-NC-SA-2.0", "allowed", "yes", 2),
    2: LicensePolicy("CC-BY-NC-2.0", "allowed", "yes", 2),
    3: LicensePolicy("CC-BY-NC-ND-2.0", "allowed", "no", 0),
    4: LicensePolicy("CC-BY-2.0", "allowed", "yes", 1),
    5: LicensePolicy("CC-BY-SA-2.0", "allowed", "yes", 2),
    6: LicensePolicy("CC-BY-ND-2.0", "allowed", "no", 0),
    7: LicensePolicy("No-Known-Copyright-Restrictions", "allowed", "yes", 1),
    8: LicensePolicy("US-Government-Work", "allowed", "yes", 1),
}


def detect_runtime() -> str:
    """Detect execution environment: COLAB, KAGGLE, or LOCAL."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or Path("/content").exists():
        if Path("/content").exists() and not Path("/kaggle").exists():
            return "COLAB"
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "KAGGLE"
    return "LOCAL"


def get_cache_dir() -> Path:
    """Return cache directory optimized for Colab, Kaggle, or local execution."""
    override = os.environ.get("DAY16_CACHE_DIR")
    if override:
        return Path(override)
    runtime = detect_runtime()
    if runtime == "COLAB":
        return Path("/content/cache/coco2017")
    if runtime == "KAGGLE":
        return Path("/kaggle/working/cache/coco2017")
    return REPO_ROOT / ".cache" / "coco2017"


def get_torch_device() -> Tuple[str, str]:
    """Select CUDA if available and compatible, otherwise safely fall back to CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            name = torch.cuda.get_device_name(0)
            # Smoke-test a tiny CUDA op so unsupported architectures (e.g., old Pascal) fall back cleanly
            try:
                _ = (torch.ones((2, 2), device="cuda") + 1).item() if False else (torch.ones((2, 2), device="cuda").sum().item())
                return "cuda", f"{name} (sm_{major}{minor})"
            except Exception as exc:  # pragma: no cover - runtime guard
                return "cpu", f"CPU fallback (CUDA {name} sm_{major}{minor} incompatible: {exc})"
        return "cpu", "CPU"
    except ImportError:
        return "cpu", "CPU (torch not installed)"


def today_iso_vn() -> str:
    """Return current date in UTC+7 (YYYY-MM-DD)."""
    tz_vn = timezone(timedelta(hours=7))
    return datetime.now(tz_vn).strftime("%Y-%m-%d")


def ensure_output_dirs() -> None:
    """Create non-cache repository artifact and evidence directories."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    get_cache_dir().mkdir(parents=True, exist_ok=True)
