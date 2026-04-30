"""
[02] Check ROI layout and manifest alignment.

- Verifies manifest rows can find Schaefer/Tian/Buckner files, ROI counts are
  400/50/7, transpose requirements are explicit, and HCP window IDs parse.
- Run after `01_make_manifest.py` and before feature extraction or finetuning.
- Inputs are manifests in outputs/.../manifests.
- Outputs are `roi_layout_report.csv` and `roi_layout_report.json`.
- Typical command:
  python tools/02_check_roi_layout.py --site local --out-root outputs/bsem_table3_debug --max-per-split 5
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def load_common():
    path = Path(__file__).with_name("00_bsem_table3_common.py")
    spec = importlib.util.spec_from_file_location("bsem_table3_common", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


C = load_common()


def inspect_array(path: Path, expected: int) -> Dict[str, Any]:
    if not path.exists():
        return {"exists": False, "shape": "", "roi_ok": False, "transposed": "", "error": "missing"}
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = tuple(arr.shape)
        transposed = False
        roi_ok = False
        if arr.ndim == 2:
            if shape[0] == expected:
                roi_ok = True
            elif shape[1] == expected:
                roi_ok = True
                transposed = True
        return {"exists": True, "shape": str(shape), "roi_ok": roi_ok, "transposed": transposed, "error": ""}
    except Exception as exc:
        return {"exists": True, "shape": "", "roi_ok": False, "transposed": "", "error": repr(exc)}


def likely_schaefer_order(path_text: str) -> str:
    if "Schaefer2018_400_7order" in path_text:
        return "7order"
    return "UNKNOWN_RAW"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check ROI layout for generated manifests.")
    C.add_common_cli(parser)
    parser.add_argument("--tasks", default=",".join(C.TASK_ORDER))
    parser.add_argument("--max-per-split", type=int, default=20)
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    manifest_dir = paths.out_root / "manifests"
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {"site": paths.site, "out_root": str(paths.out_root), "tasks": {}}

    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        manifest = manifest_dir / f"{task}.csv"
        if not manifest.exists():
            rows.append({"task_name": task, "status": "missing_manifest", "error": str(manifest)})
            summary["tasks"][task] = {"status": "missing_manifest"}
            continue
        df = pd.read_csv(manifest)
        sampled = df.groupby("split", group_keys=False).head(args.max_per_split)
        task_errors = 0
        task_warnings = 0
        for _, r in sampled.iterrows():
            sch = inspect_array(Path(r["path_schaefer"]), 400)
            tian = inspect_array(Path(r["path_tian"]), 50)
            buck = inspect_array(Path(r["path_buckner"]), 7)
            hcp_subject = ""
            hcp_window = ""
            if task == "hcp_sex":
                try:
                    hcp_subject, _sample, hcp_window = C.parse_hcp_ids(str(r["path_schaefer"]))
                except Exception as exc:
                    task_errors += 1
                    hcp_window = f"PARSE_ERROR:{exc}"
            status = "ok"
            errors = []
            warnings = []
            for name, item in [("schaefer", sch), ("tian", tian), ("buckner", buck)]:
                if not item["exists"] or not item["roi_ok"] or item["error"]:
                    errors.append(f"{name}:{item['error'] or item['shape']}")
                if item["transposed"] is True:
                    warnings.append(f"{name}:needs_transpose")
            if likely_schaefer_order(str(r["path_schaefer"])) != "7order":
                warnings.append("schaefer_order:UNKNOWN_RAW")
            if errors:
                status = "error"
                task_errors += 1
            elif warnings:
                status = "warning"
                task_warnings += 1
            rows.append({
                "task_name": task,
                "split": r["split"],
                "sample_id": r["sample_id"],
                "subject_id": r["subject_id"],
                "status": status,
                "schaefer_shape": sch["shape"],
                "tian_shape": tian["shape"],
                "buckner_shape": buck["shape"],
                "schaefer_transposed": sch["transposed"],
                "tian_transposed": tian["transposed"],
                "buckner_transposed": buck["transposed"],
                "schaefer_order": likely_schaefer_order(str(r["path_schaefer"])),
                "hcp_subject": hcp_subject,
                "hcp_window": hcp_window,
                "warnings": ";".join(warnings),
                "errors": ";".join(errors),
            })
        summary["tasks"][task] = {
            "rows_checked": int(len(sampled)),
            "errors": task_errors,
            "warnings": task_warnings,
            "manifest_rows": int(len(df)),
        }
        print(f"[roi-check] {task}: checked={len(sampled)} errors={task_errors} warnings={task_warnings}")

    out_csv = paths.out_root / "summaries" / "roi_layout_report.csv"
    out_json = paths.out_root / "summaries" / "roi_layout_report.json"
    C.write_csv(out_csv, rows)
    C.write_json(out_json, summary)
    print(f"[roi-check] csv -> {out_csv}")
    print(f"[roi-check] json -> {out_json}")


if __name__ == "__main__":
    main()
