"""
[08] Summarize Table 3 run outputs.

- Reads per-run metrics.json/best.pt files and writes Table 3-style and
  all-run CSV/HTML summaries.
- Run after some or all LP/MLP/finetune jobs finish.
- Inputs are outputs/.../runs/{task}_{mode}_s{seed}/metrics.json.
- Outputs are summary CSV/HTML files plus missing/failed run lists.
- Typical command:
  python tools/08_summarize_results.py --site huoshan --out-root outputs/bsem_table3_xxx
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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

MODE_LABELS = {
    "finetune": "Brain-Semantoks fine-tuning",
    "lp": "Linear Probe",
    "mlp": "MLP Probe",
}

MODE_DISPLAY_ORDER = ["finetune", "lp", "mlp"]

TABLE3_PARTS = [
    {"title": "Part 1", "tasks": ["abide_age", "nki_age", "sald_age", "hcp_sex"]},
    {"title": "Part 2", "tasks": ["bhrc_sex", "ppmi_pd", "adni_mci", "nki_edu"]},
]

TASK_PRESENTATION = {
    "abide_age": {"dataset": "ABIDE", "subtitle": "Age Regression", "metrics": [("mse", "MSE", False), ("pearson_r", "R", True)]},
    "nki_age": {"dataset": "NKI", "subtitle": "Age Regression", "metrics": [("mse", "MSE", False), ("pearson_r", "R", True)]},
    "sald_age": {"dataset": "SALD", "subtitle": "Age Regression", "metrics": [("mse", "MSE", False), ("pearson_r", "R", True)]},
    "hcp_sex": {"dataset": "HCP", "subtitle": "Sex Classif.", "metrics": [("acc", "ACC", True), ("macro_f1", "F1", True)]},
    "bhrc_sex": {"dataset": "BHRC", "subtitle": "Sex Classif.", "metrics": [("acc", "ACC", True), ("macro_f1", "F1", True)]},
    "ppmi_pd": {"dataset": "PPMI", "subtitle": "PD Diagnosis", "metrics": [("acc", "ACC", True), ("macro_f1", "F1", True)]},
    "adni_mci": {"dataset": "ADNI (MCI)", "subtitle": "Diagnosis", "metrics": [("acc", "ACC", True), ("macro_f1", "F1", True)]},
    "nki_edu": {"dataset": "NKI", "subtitle": "Education Classif.", "metrics": [("acc", "ACC", True), ("macro_f1", "F1", True)]},
}


def fmt_mean_std(vals: List[float], rank: Optional[int]) -> str:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return ""
    text = f"{np.mean(vals):.3f} +/- {np.std(vals, ddof=0):.3f}"
    if rank == 0:
        return f"<span class='best'>{text}</span>"
    if rank == 1:
        return f"<span class='second'>{text}</span>"
    return text


def ordered_modes(modes: List[str]) -> List[str]:
    return [m for m in MODE_DISPLAY_ORDER if m in modes] + [m for m in modes if m not in MODE_DISPLAY_ORDER]


def collect_metric(metrics_by_key: Dict[tuple, Dict[str, List[float]]], task: str, mode: str, metric: str) -> List[float]:
    vals = metrics_by_key.get((task, mode), {}).get(metric, [])
    return [float(v) for v in vals if v is not None and np.isfinite(v)]


def build_summary_df(metrics_by_key: Dict[tuple, Dict[str, List[float]]], modes: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for mode in ordered_modes(modes):
        row = {"mode": mode, "model": MODE_LABELS.get(mode, mode)}
        for part in TABLE3_PARTS:
            for task in part["tasks"]:
                for metric_key, _, _ in TASK_PRESENTATION[task]["metrics"]:
                    row[f"{task}_{metric_key}"] = fmt_mean_std(collect_metric(metrics_by_key, task, mode, metric_key), None)
        rows.append(row)
    df = pd.DataFrame(rows)

    mode_names = df["mode"].tolist()
    for part in TABLE3_PARTS:
        for task in part["tasks"]:
            for metric_key, _, higher_is_better in TASK_PRESENTATION[task]["metrics"]:
                col = f"{task}_{metric_key}"
                means = []
                for mode in mode_names:
                    vals = collect_metric(metrics_by_key, task, mode, metric_key)
                    means.append(np.mean(vals) if vals else np.nan)
                if higher_is_better:
                    order = np.argsort([-m if np.isfinite(m) else np.inf for m in means])
                else:
                    order = np.argsort([m if np.isfinite(m) else np.inf for m in means])
                for rank, idx in enumerate(order[:2]):
                    if np.isfinite(means[idx]):
                        vals = collect_metric(metrics_by_key, task, mode_names[idx], metric_key)
                        df.loc[df["mode"] == mode_names[idx], col] = fmt_mean_std(vals, rank)
    return df


def render_table3_html(summary_df: pd.DataFrame, note: str) -> str:
    rows = summary_df.to_dict("records")

    def render_part(part: Dict[str, Any]) -> str:
        top = ["<tr><th class='model-head' rowspan='2'>Model</th>"]
        bottom = ["<tr>"]
        for task in part["tasks"]:
            meta = TASK_PRESENTATION[task]
            metrics = meta["metrics"]
            top.append(
                f"<th colspan='{len(metrics)}'>"
                f"<div class='dataset'>{meta['dataset']}</div>"
                f"<div class='subtitle'>{meta['subtitle']}</div>"
                f"</th>"
            )
            for _, label, higher_is_better in metrics:
                arrow = "&uarr;" if higher_is_better else "&darr;"
                bottom.append(f"<th>{label} {arrow}</th>")
        top.append("</tr>")
        bottom.append("</tr>")

        body = []
        for row in rows:
            cells = [f"<td class='model-name'>{row['model']}</td>"]
            for task in part["tasks"]:
                for metric_key, _, _ in TASK_PRESENTATION[task]["metrics"]:
                    cells.append(f"<td>{row.get(f'{task}_{metric_key}', '') or '&nbsp;'}</td>")
            body.append("<tr>" + "".join(cells) + "</tr>")

        return (
            f"<h2>{part['title']}</h2>"
            "<table class='table3'>"
            "<thead>"
            + "".join(top)
            + "".join(bottom)
            + "</thead><tbody>"
            + "".join(body)
            + "</tbody></table>"
        )

    parts_html = "".join(render_part(part) for part in TABLE3_PARTS)
    return f"""<!doctype html>
<html><head><meta charset='utf-8'>
<style>
body {{ font-family: 'Times New Roman', Georgia, serif; margin: 28px; color: #111; }}
h2 {{ text-align: center; font-size: 28px; margin: 8px 0 14px; }}
table.table3 {{ border-collapse: collapse; width: 100%; margin: 0 auto 30px; table-layout: fixed; }}
table.table3 th, table.table3 td {{ border: 1px solid #888; padding: 10px 8px; text-align: center; vertical-align: middle; font-size: 15px; }}
table.table3 th {{ background: #fff; font-weight: 700; }}
.model-head {{ width: 12%; }}
.model-name {{ text-align: left; font-weight: 700; background: #fafafa; padding-left: 16px; }}
.dataset {{ font-size: 22px; font-weight: 700; line-height: 1.1; }}
.subtitle {{ font-size: 18px; font-style: italic; font-weight: 400; margin-top: 3px; }}
.best {{ color: #d33; font-weight: 700; }}
.second {{ background: #f7eded; }}
.note {{ margin-top: 8px; font-size: 13px; color: #333; max-width: 1500px; }}
</style>
</head><body>
{parts_html}
<div class='note'>{note}</div>
</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Table 3 results.")
    C.add_common_cli(parser)
    parser.add_argument("--tasks", default=",".join(C.TASK_ORDER))
    parser.add_argument("--modes", default="lp,mlp,finetune")
    parser.add_argument("--seeds", default="4,44,444")
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    C.ensure_output_dirs(paths)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    all_rows: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    metrics_by_key: Dict[tuple, Dict[str, List[float]]] = {}

    for task in tasks:
        task_cfg = C.TASKS[task]
        for mode in modes:
            for seed in seeds:
                run_dir = paths.out_root / "runs" / f"{task}_{mode}_s{seed}"
                metrics_path = run_dir / "metrics.json"
                best_path = run_dir / "best.pt"
                row = {
                    "task_name": task,
                    "dataset": task_cfg.dataset,
                    "mode": mode,
                    "seed": seed,
                    "metrics_json_path": str(metrics_path),
                    "best_ckpt_path": str(best_path),
                }
                if not metrics_path.exists() or not best_path.exists():
                    row["status"] = "missing"
                    missing.append(row.copy())
                    all_rows.append(row)
                    continue
                try:
                    metrics = C.read_json(metrics_path)
                    test = metrics.get("test_metrics", {})
                    row.update(
                        {
                            "status": "finished",
                            "best_epoch": metrics.get("best_epoch"),
                            "best_val_metric": metrics.get("best_val_metric"),
                            "test_mse": test.get("mse"),
                            "test_pearson_r": test.get("pearson_r"),
                            "test_acc": test.get("acc"),
                            "test_f1": test.get("macro_f1"),
                            "test_macro_f1": test.get("macro_f1"),
                            "test_weighted_f1": test.get("weighted_f1"),
                            "test_raw_mse": test.get("raw_mse"),
                            "n_train": metrics.get("n_train"),
                            "n_val": metrics.get("n_val"),
                            "n_test": metrics.get("n_test"),
                            "feature_path": metrics.get("feature_path"),
                            "prediction_csv_path": str(run_dir / "test_predictions.csv"),
                        }
                    )
                    bucket = metrics_by_key.setdefault((task, mode), {})
                    for key, value in test.items():
                        if isinstance(value, (int, float)) and np.isfinite(value):
                            bucket.setdefault(key, []).append(float(value))
                except Exception as exc:
                    row.update({"status": "failed", "error": repr(exc)})
                    failed.append(row.copy())
                all_rows.append(row)

    all_df = pd.DataFrame(all_rows)
    all_csv = paths.out_root / "summaries" / "summary_all_runs.csv"
    all_html = paths.out_root / "summaries" / "summary_all_runs.html"
    all_df.to_csv(all_csv, index=False)
    all_html.write_text(C.html_table(all_df, "Brain-Semantoks Omni Table 3: All Runs"), encoding="utf-8")
    pd.DataFrame(missing).to_csv(paths.out_root / "summaries" / "missing_runs.csv", index=False)
    pd.DataFrame(failed).to_csv(paths.out_root / "summaries" / "failed_runs.csv", index=False)

    summary_df = build_summary_df(metrics_by_key, modes)
    summary_csv = paths.out_root / "summaries" / "summary_table3_style.csv"
    summary_html = paths.out_root / "summaries" / "summary_table3_style.html"
    summary_df.to_csv(summary_csv, index=False)
    note = (
        "Seeds: 4/44/444. Regression MSE is computed on standardized targets. "
        "HCP metrics use subject-level aggregation. LP/MLP use pre-extracted frozen teacher features. "
        "PPMI label mapping: {&quot;Control&quot;: 0, &quot;Prodromal&quot;: 0, &quot;PD&quot;: 1}."
    )
    summary_html.write_text(render_table3_html(summary_df, note), encoding="utf-8")
    print(f"[summary] all runs -> {all_csv}")
    print(f"[summary] table3 -> {summary_csv}")


if __name__ == "__main__":
    main()
