"""
[09] Smoke-check generated Table 3 outputs.

- Checks manifests, feature files, per-run artifacts, and summary files without
  running experiments.
- Run after smoke or formal jobs to quickly find missing outputs.
- Inputs are outputs/... and features/ directories.
- Outputs are `smoke_check_report.csv` and `smoke_check_report.json`.
- Typical command:
  python tools/09_smoke_check_outputs.py --site huoshan --out-root outputs/bsem_table3_xxx
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List


def load_common():
    path = Path(__file__).with_name("00_bsem_table3_common.py")
    spec = importlib.util.spec_from_file_location("bsem_table3_common", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


C = load_common()


def add_check(rows: List[Dict[str, Any]], kind: str, name: str, path: Path, required: bool = True) -> None:
    rows.append({"kind": kind, "name": name, "path": str(path), "exists": path.exists(), "required": required, "status": "ok" if path.exists() or not required else "missing"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Check expected Table 3 outputs.")
    C.add_common_cli(parser)
    parser.add_argument("--tasks", default=",".join(C.TASK_ORDER))
    parser.add_argument("--modes", default="lp,mlp,finetune")
    parser.add_argument("--seeds", default="4,44,444")
    parser.add_argument("--skip-runs", action="store_true")
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows: List[Dict[str, Any]] = []
    for task in tasks:
        add_check(rows, "manifest", task, paths.out_root / "manifests" / f"{task}.csv")
        for split in ["train", "val", "test"]:
            add_check(rows, "feature", f"{task}_{split}", paths.feature_root / task / f"{split}_features.npz", required=False)
    add_check(rows, "manifest_extra", "ppmi_label_distribution", paths.out_root / "manifests" / "ppmi_label_distribution.csv")
    if not args.skip_runs:
        for task in tasks:
            for mode in modes:
                for seed in seeds:
                    run = paths.out_root / "runs" / f"{task}_{mode}_s{seed}"
                    for file in ["best.pt", "last.pt", "metrics.json", "test_predictions.csv", "val_predictions.csv", "train_log.csv", "config.yaml"]:
                        add_check(rows, "run", f"{task}_{mode}_s{seed}:{file}", run / file)
    for file in ["summary_table3_style.csv", "summary_table3_style.html", "summary_all_runs.csv", "summary_all_runs.html", "missing_runs.csv", "failed_runs.csv"]:
        add_check(rows, "summary", file, paths.out_root / "summaries" / file, required=False)
    out_csv = paths.out_root / "summaries" / "smoke_check_report.csv"
    out_json = paths.out_root / "summaries" / "smoke_check_report.json"
    missing = [r for r in rows if r["status"] == "missing"]
    C.write_csv(out_csv, rows)
    C.write_json(out_json, {"missing_count": len(missing), "missing": missing[:200]})
    print(f"[smoke] missing required: {len(missing)}")
    print(f"[smoke] csv -> {out_csv}")
    print(f"[smoke] json -> {out_json}")


if __name__ == "__main__":
    main()
