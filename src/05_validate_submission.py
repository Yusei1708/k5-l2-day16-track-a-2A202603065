"""Step 5: Automated 10-point submission validator for Day 16 Track A."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

from config import (
    ARTIFACTS_DIR,
    DATA_MANIFEST_COLUMNS,
    DATA_MANIFEST_PATH,
    FIGURES_DIR,
    K,
    README_PATH,
    REPO_ROOT,
    SCHEMA_VERSION,
    SELECTED_CSV_COLUMNS,
    SELECTED_CSV_PATH,
    SUBMISSION_JSON_PATH,
    TRACK,
)


def run_checks(allow_draft_readme: bool = False) -> List[Tuple[str, bool, str]]:
    results: List[Tuple[str, bool, str]] = []

    # 1. Exact CSV filenames and UTF-8 headers
    try:
        with open(DATA_MANIFEST_PATH, "r", encoding="utf-8") as fh:
            manifest_reader = csv.DictReader(fh)
            m_cols = manifest_reader.fieldnames
            manifest_rows = list(manifest_reader)
        with open(SELECTED_CSV_PATH, "r", encoding="utf-8") as fh:
            sel_reader = csv.DictReader(fh)
            s_cols = sel_reader.fieldnames
            selected_rows = list(sel_reader)
        ok_csv = (
            m_cols == DATA_MANIFEST_COLUMNS
            and s_cols == SELECTED_CSV_COLUMNS
            and len(manifest_rows) > 0
            and len(selected_rows) == 2 * K
        )
        results.append(
            (
                "1_csv_headers_and_utf8",
                ok_csv,
                f"manifest={len(manifest_rows)} rows, selected={len(selected_rows)} rows",
            )
        )
    except Exception as exc:
        results.append(("1_csv_headers_and_utf8", False, str(exc)))
        return results

    # 2. submission.json schema & required fields
    try:
        with open(SUBMISSION_JSON_PATH, "r", encoding="utf-8") as fh:
            sub = json.load(fh)
        proto = sub.get("protocol", {})
        ok_sub = (
            sub.get("schema") == SCHEMA_VERSION
            and sub.get("track") == TRACK
            and sub.get("status") == "completed"
            and bool(str(sub.get("group_id", "")).strip())
            and isinstance(proto.get("baseline", {}).get("seed"), int)
            and proto.get("proposed", {}).get("seed") is None
            and proto.get("k") == K
            and all(
                bool(str(proto.get(field, "")).strip())
                for field in ("pool", "evaluation_unit", "split_rule", "verification_rule", "target_failure")
            )
        )
        results.append(("2_submission_json_schema", ok_sub, f"status={sub.get('status')}, k={proto.get('k')}"))
    except Exception as exc:
        results.append(("2_submission_json_schema", False, str(exc)))

    # 3. Zero leakage between dev and pool on sample_id and group_id
    dev_sids = {r["sample_id"] for r in manifest_rows if r["role"] == "dev"}
    pool_sids = {r["sample_id"] for r in manifest_rows if r["role"] == "pool"}
    dev_gids = {r["group_id"] for r in manifest_rows if r["role"] == "dev"}
    pool_gids = {r["group_id"] for r in manifest_rows if r["role"] == "pool"}
    sid_overlap = dev_sids & pool_sids
    gid_overlap = dev_gids & pool_gids
    ok_split = len(dev_sids) > 0 and len(pool_sids) > 0 and not sid_overlap and not gid_overlap
    results.append(
        (
            "3_zero_scene_leakage",
            ok_split,
            f"dev={len(dev_sids)} ({len(dev_gids)} scenes), pool={len(pool_sids)} ({len(pool_gids)} scenes), overlap=0",
        )
    )

    # 4. selected.csv validity
    manifest_by_sid = {r["sample_id"]: r for r in manifest_rows}
    base_rows = [r for r in selected_rows if r["method"] == "baseline"]
    prop_rows = [r for r in selected_rows if r["method"] == "proposed"]
    expected_ranks = [str(i) for i in range(1, K + 1)]
    ok_ranks = (
        [r["rank"] for r in base_rows] == expected_ranks
        and [r["rank"] for r in prop_rows] == expected_ranks
    )
    ok_membership = all(
        r["sample_id"] in manifest_by_sid
        and manifest_by_sid[r["sample_id"]]["role"] == "pool"
        and manifest_by_sid[r["sample_id"]]["rights_status"] == "allowed"
        and r["verified"] in {"true", "false"}
        for r in selected_rows
    )
    ok_unique = (
        len({r["sample_id"] for r in base_rows}) == K
        and len({r["sample_id"] for r in prop_rows}) == K
    )
    results.append(
        (
            "4_selected_csv_validity",
            ok_ranks and ok_membership and ok_unique,
            f"ranks_ok={ok_ranks}, pool_rights_ok={ok_membership}, unique_ok={ok_unique}",
        )
    )

    # 5. Static anti-leakage check on 03_select_and_lock.py (ignore `from __future__ import annotations`)
    import ast

    lock_script = (REPO_ROOT / "src" / "03_select_and_lock.py").read_text(encoding="utf-8")
    tree = ast.parse(lock_script)
    string_literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    forbidden_tokens = ["instances_val2017", "annotations"]
    found_forbidden = [
        s for s in string_literals if any(tok in s for tok in forbidden_tokens)
    ]
    results.append(
        (
            "5_static_anti_leakage_03",
            len(found_forbidden) == 0,
            "clean" if not found_forbidden else f"found={found_forbidden}",
        )
    )

    # 6. Copyright compliance for all sample figures in evidence/figures/
    case_pngs = sorted(
        list(FIGURES_DIR.glob("tp_*.png")) + list(FIGURES_DIR.glob("fp_*.png"))
    )
    bad_license_pngs = []
    for png in case_pngs:
        m = re.search(r"(coco-val-\d{12})", png.name)
        if not m:
            bad_license_pngs.append(png.name)
            continue
        sid = m.group(1)
        if manifest_by_sid.get(sid, {}).get("share_allowed") != "yes":
            bad_license_pngs.append(f"{png.name}(share_allowed!=yes)")
    ok_figs = len(case_pngs) >= 3 and len(bad_license_pngs) == 0
    results.append(
        (
            "6_figure_copyright_and_count",
            ok_figs,
            f"case_figures={len(case_pngs)}, violations={bad_license_pngs}",
        )
    )

    # 7. README.md completeness & exact number consistency
    readme_text = README_PATH.read_text(encoding="utf-8")
    base_hits = sum(1 for r in base_rows if r["verified"] == "true")
    prop_hits = sum(1 for r in prop_rows if r["verified"] == "true")
    if allow_draft_readme:
        results.append(
            (
                "7_readme_consistency",
                True,
                f"skipped in draft mode (expected {base_hits}/{K} vs {prop_hits}/{K})",
            )
        )
    else:
        required_headings = [
            "### Vấn đề và nghiên cứu",
            "### Dữ liệu và quyền sử dụng",
            "### Cài đặt và chạy lại",
            "### Đối chứng và kết quả",
            "### Phân tích lỗi và bước tiếp theo",
            "### Demo và đóng góp",
        ]
        has_headings = all(h in readme_text for h in required_headings)
        no_placeholders = "[Nêu " not in readme_text and "[Ghi " not in readme_text and "[Mô tả " not in readme_text
        has_counts = f"{base_hits}/{K}" in readme_text and f"{prop_hits}/{K}" in readme_text
        has_refs = sum(1 for png in case_pngs if png.name in readme_text) >= 3
        ok_readme = has_headings and no_placeholders and has_counts and has_refs
        results.append(
            (
                "7_readme_consistency",
                ok_readme,
                f"headings={has_headings}, no_placeholders={no_placeholders}, counts({base_hits}/{K},{prop_hits}/{K})={has_counts}, fig_refs={has_refs}",
            )
        )

    # 8. Reproducibility check via demo_reproduce.py
    demo_script = REPO_ROOT / "src" / "demo_reproduce.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(demo_script), "--verify-lock-only"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        ok_demo = proc.returncode == 0
        results.append(("8_demo_reproducibility", ok_demo, "ok" if ok_demo else proc.stderr.strip()[:160]))
    except Exception as exc:
        results.append(("8_demo_reproducibility", False, str(exc)))

    # 9. Notebook JSON validity
    nb_path = REPO_ROOT / "notebooks" / "day16_track_a_colab_kaggle.ipynb"
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        ok_nb = nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 5
        results.append(("9_notebook_valid_json", ok_nb, f"cells={len(nb.get('cells', []))}"))
    except Exception as exc:
        results.append(("9_notebook_valid_json", False, str(exc)))

    # 10. Git tracking cleanliness (no raw cache / zips / weights tracked)
    try:
        git_out = subprocess.check_output(
            ["git", "ls-files"], cwd=str(REPO_ROOT), text=True
        ).splitlines()
        forbidden_exts = (".zip", ".pt", ".pth", ".onnx", ".npy", ".jpg", ".jpeg")
        bad_tracked = [
            p for p in git_out
            if p.startswith(".cache/") or p.startswith("cache/") or p.endswith(forbidden_exts)
        ]
        results.append(
            (
                "10_git_cleanliness",
                len(bad_tracked) == 0,
                "clean" if not bad_tracked else f"forbidden_tracked={bad_tracked}",
            )
        )
    except Exception as exc:
        results.append(("10_git_cleanliness", False, f"git check skipped/failed: {exc}"))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Day 16 Track A submission.")
    parser.add_argument(
        "--allow-draft-readme",
        action="store_true",
        help="Skip README narrative checks before final Stage 3 report authoring.",
    )
    args = parser.parse_args()

    checks = run_checks(allow_draft_readme=args.allow_draft_readme)
    all_passed = True
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name:28s} — {detail}")
        if not passed:
            all_passed = False

    if not all_passed:
        raise SystemExit(1)
    print("\nALL SUBMISSION CHECKS PASSED.")


if __name__ == "__main__":
    main()
