"""
[01] Build Brain-Semantoks Omni Table 3 manifests.

- Generates one CSV manifest per downstream task under outputs/.../manifests.
- Run after selecting the target site and before ROI checks, feature extraction,
  head training, or finetuning.
- Inputs are dataset roots, data_csv metadata files, split txt files, and ROI
  atlas folders.
- Outputs are task manifests plus `manifest_report.json` and
  `ppmi_label_distribution.csv`.
- Typical command:
  python tools/01_make_manifest.py --site local --out-root outputs/bsem_table3_debug
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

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


MANIFEST_FIELDS = [
    "task_name",
    "dataset",
    "split",
    "subject_id",
    "sample_id",
    "group_id",
    "path_schaefer",
    "path_tian",
    "path_buckner",
    "target",
    "target_type",
    "label_name",
    "source_group",
    "schaefer_order",
]


def find_existing(candidates: List[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("None of these candidates exist:\n" + "\n".join(str(p) for p in candidates))


def split_file(paths, dataset: str, split: str, task_name: Optional[str] = None) -> Path:
    root = paths.dataset_root / dataset
    if dataset in ("ABIDE", "NKI", "SALD"):
        return find_existing([
            root / "split" / f"{split}.txt",
            root / "Tian_Subcortex_S3_3T_split" / f"{split}.txt",
        ])
    if dataset == "BHRC":
        name = {"train": "train1.txt", "val": "val1.txt", "test": "test1.txt"}[split]
        return find_existing([
            root / "split" / name,
            root / "Schaefer2018_400_split" / name,
        ])
    if dataset == "ADNI":
        prefix = "AD" if task_name == "adni_ad" else "MCI"
        name = f"{prefix}_{split}_abs_Schaefer2018_400.txt"
        return find_existing([
            root / "split" / name,
            root / "Schaefer2018_400" / name,
        ])
    raise ValueError(f"No txt split for dataset {dataset}")


def schaefer_order_for_path(path: Path) -> str:
    return "7order" if "Schaefer2018_400_7order" in str(path) else "raw"


def paired_paths_from_split_line(paths, dataset: str, split_line: str, prefer_7order: bool) -> Tuple[Path, Path, Path]:
    source = C.translate_dataset_path(split_line, paths.dataset_root)
    name = source.name
    sch_dir = C.atlas_dir(paths, dataset, "schaefer", prefer_7order=prefer_7order)
    tian_dir = C.atlas_dir(paths, dataset, "tian", prefer_7order=False)
    buck_dir = C.atlas_dir(paths, dataset, "buckner", prefer_7order=False)
    if dataset == "ADNI":
        cls = C.class_from_path(split_line)
        if not cls:
            raise ValueError(f"Cannot infer ADNI class from split line: {split_line}")
        tian_path = tian_dir / cls / name
        if not tian_path.exists() and paths.site in ("local", "labserver"):
            local_cls = {"AD": "AD1", "CN": "cn", "MCI": "mci"}[cls]
            tian_path = paths.dataset_root / "ADNI(ALL)" / "Pretraining_OUTPUT" / local_cls / "Tian_Subcortex_S3_3T" / name
        return sch_dir / cls / name, tian_path, buck_dir / cls / name
    return sch_dir / name, tian_dir / name, buck_dir / name


def abide_rows(paths, task_name: str, prefer_7order: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta = C.load_metadata_csv(paths, "ABIDE")
    by_file = {str(r["FILE_ID"]): r for _, r in meta.iterrows()}
    rows, missing = [], []
    for split in ["train", "val", "test"]:
        for line in C.read_split_lines(split_file(paths, "ABIDE", split)):
            sample_id = C.file_id_from_abide(line)
            r = by_file.get(sample_id)
            if r is None or pd.isna(r["age"]):
                missing.append(sample_id)
                continue
            sch, tian, buck = paired_paths_from_split_line(paths, "ABIDE", line, prefer_7order)
            rows.append(base_row(task_name, "ABIDE", split, sample_id, sample_id, sample_id, sch, tian, buck, float(r["age"]), "regression", "age"))
    return rows, {"missing_labels": missing}


def sald_rows(paths, task_name: str, prefer_7order: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta = C.load_metadata_csv(paths, "SALD")
    lookup = C.make_lookup(meta, "Subject")
    rows, missing = [], []
    for split in ["train", "val", "test"]:
        for line in C.read_split_lines(split_file(paths, "SALD", split)):
            subject = C.subject_from_sub_filename(line)
            g = lookup.get(subject)
            selected = C.choose_first_target_row(g, "age") if g is not None else None
            if selected is None:
                missing.append(subject)
                continue
            sch, tian, buck = paired_paths_from_split_line(paths, "SALD", line, prefer_7order)
            rows.append(base_row(task_name, "SALD", split, subject, subject, subject, sch, tian, buck, float(selected["age"]), "regression", "age"))
    return rows, {"missing_labels": missing}


def nki_rows(paths, task_name: str, prefer_7order: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    target_col = "age" if task_name == "nki_age" else "education_group"
    target_type = "regression" if task_name == "nki_age" else "classification"
    meta = C.load_metadata_csv(paths, "NKI")
    lookup = C.make_lookup(meta, "Subject")
    rows, missing, multi_rows = [], [], []
    for split in ["train", "val", "test"]:
        for line in C.read_split_lines(split_file(paths, "NKI", split)):
            subject = C.subject_from_sub_filename(line)
            g = lookup.get(subject)
            if g is not None and len(g) > 1:
                multi_rows.append({"subject_id": subject, "n_rows": len(g)})
            selected = C.choose_first_target_row(g, target_col) if g is not None else None
            if selected is None:
                missing.append(subject)
                continue
            sch, tian, buck = paired_paths_from_split_line(paths, "NKI", line, prefer_7order)
            rows.append(base_row(task_name, "NKI", split, subject, subject, subject, sch, tian, buck, float(selected[target_col]), target_type, target_col))
    return rows, {"missing_labels": sorted(set(missing)), "multi_session_subjects": multi_rows[:50], "multi_session_count": len(multi_rows)}


def hcp_rows(paths, task_name: str, prefer_7order: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta = C.load_metadata_csv(paths, "HCP")
    lookup = C.make_lookup(meta, "Subject")
    sch_root = C.atlas_dir(paths, "HCP", "schaefer", prefer_7order=prefer_7order)
    tian_root = C.atlas_dir(paths, "HCP", "tian", prefer_7order=False)
    buck_root = C.atlas_dir(paths, "HCP", "buckner", prefer_7order=False)
    rows, missing = [], []
    for split in ["train", "val", "test"]:
        sch_files = C.list_npy_files(sch_root / split)
        tian_index = {p.name: p for p in C.list_npy_files(tian_root / split)}
        buck_index = {p.name: p for p in C.list_npy_files(buck_root / split)}
        for sch in sch_files:
            subject, sample_id, _window = C.parse_hcp_ids(str(sch))
            g = lookup.get(C.normalize_numeric_id(subject))
            selected = C.choose_first_target_row(g, "Gender") if g is not None else None
            if selected is None:
                missing.append(subject)
                continue
            if sch.name not in tian_index or sch.name not in buck_index:
                missing.append(f"missing_atlas:{sch.name}")
                continue
            rows.append(base_row(task_name, "HCP", split, subject, sample_id, subject, sch, tian_index[sch.name], buck_index[sch.name], int(selected["Gender"]), "classification", "Gender"))
    return rows, {"missing": missing[:100], "missing_count": len(missing)}


def bhrc_rows(paths, task_name: str, prefer_7order: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta = C.load_metadata_csv(paths, "BHRC")
    lookup = C.make_lookup(meta, "Subject")
    rows, missing = [], []
    for split in ["train", "val", "test"]:
        for line in C.read_split_lines(split_file(paths, "BHRC", split)):
            subject = C.subject_from_sub_filename(line)
            g = lookup.get(subject)
            selected = C.choose_first_target_row(g, "Gender") if g is not None else None
            if selected is None:
                missing.append(subject)
                continue
            sch, tian, buck = paired_paths_from_split_line(paths, "BHRC", line, prefer_7order)
            rows.append(base_row(task_name, "BHRC", split, subject, subject, subject, sch, tian, buck, int(selected["Gender"]), "classification", "Gender"))
    return rows, {"missing_labels": sorted(set(missing))}


def ppmi_rows(paths, task_name: str, prefer_7order: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    meta = C.load_metadata_csv(paths, "PPMI")
    lookup = C.make_lookup(meta, "Subject")
    sch_index = C.build_index(C.atlas_dir(paths, "PPMI", "schaefer", prefer_7order=prefer_7order), C.subject_from_sub_filename)
    tian_index = C.build_index(C.atlas_dir(paths, "PPMI", "tian", prefer_7order=False), C.subject_from_sub_filename)
    buck_index = C.build_index(C.atlas_dir(paths, "PPMI", "buckner", prefer_7order=False), C.subject_from_sub_filename)
    split_root = paths.dataset_root / "PPMI" / "100ROI"
    rows, missing, dist_rows = [], [], []
    for split in ["train", "val", "test"]:
        raw_counts = {"Control": 0, "PD": 0, "Prodromal": 0}
        merged_counts = {"non_pd": 0, "pd": 0}
        files = C.list_npy_files(split_root / split)
        for f in files:
            subject = C.subject_from_sub_filename(str(f))
            g = lookup.get(subject)
            selected = C.choose_first_target_row(g, "Group") if g is not None else None
            if selected is None:
                missing.append(subject)
                continue
            group = str(selected["Group"])
            if group not in C.PPMI_LABEL_MAPPING:
                missing.append(f"unknown_group:{subject}:{group}")
                continue
            if subject not in sch_index or subject not in tian_index or subject not in buck_index:
                missing.append(f"missing_atlas:{subject}")
                continue
            label = C.PPMI_LABEL_MAPPING[group]
            raw_counts[group] += 1
            merged_counts["pd" if label == 1 else "non_pd"] += 1
            rows.append(base_row(task_name, "PPMI", split, subject, subject, subject, sch_index[subject], tian_index[subject], buck_index[subject], label, "classification", "PD_vs_nonPD", source_group=group))
        dist_rows.append({
            "split": split,
            "Control": raw_counts["Control"],
            "PD": raw_counts["PD"],
            "Prodromal": raw_counts["Prodromal"],
            "non_PD": merged_counts["non_pd"],
            "PD_binary": merged_counts["pd"],
            "total": sum(raw_counts.values()),
        })
    dist_rows.append({
        "split": "total",
        "Control": sum(r["Control"] for r in dist_rows),
        "PD": sum(r["PD"] for r in dist_rows),
        "Prodromal": sum(r["Prodromal"] for r in dist_rows),
        "non_PD": sum(r["non_PD"] for r in dist_rows),
        "PD_binary": sum(r["PD_binary"] for r in dist_rows),
        "total": sum(r["total"] for r in dist_rows),
    })
    report = {"missing": missing[:100], "missing_count": len(missing), "label_mapping": C.PPMI_LABEL_MAPPING}
    return rows, report, dist_rows


def adni_rows(paths, task_name: str, prefer_7order: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    positive = "AD" if task_name == "adni_ad" else "MCI"
    rows, missing = [], []
    for split in ["train", "val", "test"]:
        for line in C.read_split_lines(split_file(paths, "ADNI", split, task_name=task_name)):
            subject = C.subject_from_sub_filename(line)
            cls = C.class_from_path(line)
            if cls is None:
                missing.append(f"missing_class:{line}")
                continue
            label = 1 if cls == positive else 0
            sch, tian, buck = paired_paths_from_split_line(paths, "ADNI", line, prefer_7order)
            rows.append(base_row(task_name, "ADNI", split, subject, subject, subject, sch, tian, buck, label, "classification", f"{positive}_vs_CN", source_group=cls))
    return rows, {"missing": missing[:100], "missing_count": len(missing)}


def base_row(task_name, dataset, split, subject_id, sample_id, group_id, sch, tian, buck, target, target_type, label_name, source_group="") -> Dict[str, Any]:
    return {
        "task_name": task_name,
        "dataset": dataset,
        "split": split,
        "subject_id": subject_id,
        "sample_id": sample_id,
        "group_id": group_id,
        "path_schaefer": str(Path(sch)),
        "path_tian": str(Path(tian)),
        "path_buckner": str(Path(buck)),
        "target": target,
        "target_type": target_type,
        "label_name": label_name,
        "source_group": source_group,
        "schaefer_order": schaefer_order_for_path(Path(sch)),
    }


def build_task(paths, task_name: str, prefer_7order: bool):
    if task_name == "abide_age":
        return abide_rows(paths, task_name, prefer_7order)
    if task_name in ("nki_age", "nki_edu"):
        return nki_rows(paths, task_name, prefer_7order)
    if task_name == "sald_age":
        return sald_rows(paths, task_name, prefer_7order)
    if task_name == "hcp_sex":
        return hcp_rows(paths, task_name, prefer_7order)
    if task_name == "bhrc_sex":
        return bhrc_rows(paths, task_name, prefer_7order)
    if task_name == "ppmi_pd":
        rows, report, dist = ppmi_rows(paths, task_name, prefer_7order)
        return rows, report, dist
    if task_name in ("adni_mci", "adni_ad"):
        return adni_rows(paths, task_name, prefer_7order)
    raise ValueError(task_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Brain-Semantoks Omni Table 3 manifests.")
    C.add_common_cli(parser)
    parser.add_argument("--tasks", default=",".join(C.TASK_ORDER))
    parser.add_argument("--prefer-7order", action="store_true", default=True)
    parser.add_argument("--require-7order", action="store_true")
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    C.ensure_output_dirs(paths)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    report: Dict[str, Any] = {"site": paths.site, "dataset_root": str(paths.dataset_root), "tasks": {}}
    ppmi_dist: Optional[List[Dict[str, Any]]] = None

    for task_name in tasks:
        result = build_task(paths, task_name, prefer_7order=args.prefer_7order)
        if task_name == "ppmi_pd":
            rows, task_report, ppmi_dist = result
        else:
            rows, task_report = result
        if args.require_7order:
            raw_rows = [r for r in rows if r["schaefer_order"] != "7order"]
            if raw_rows:
                raise RuntimeError(f"{task_name}: {len(raw_rows)} rows still use raw Schaefer paths. Run 03_reindex first.")
        out_path = paths.out_root / "manifests" / f"{task_name}.csv"
        C.write_csv(out_path, rows, MANIFEST_FIELDS)
        split_counts = pd.DataFrame(rows)["split"].value_counts().to_dict() if rows else {}
        report["tasks"][task_name] = {
            "manifest": str(out_path),
            "n_rows": len(rows),
            "split_counts": split_counts,
            **task_report,
        }
        print(f"[manifest] {task_name}: {len(rows)} rows -> {out_path}")

    if ppmi_dist is not None:
        dist_path = paths.out_root / "manifests" / "ppmi_label_distribution.csv"
        C.write_csv(dist_path, ppmi_dist)
        report["ppmi_label_distribution_csv"] = str(dist_path)
        print(f"[manifest] PPMI label distribution -> {dist_path}")

    C.write_json(paths.out_root / "manifests" / "manifest_report.json", report)
    print(f"[manifest] report -> {paths.out_root / 'manifests' / 'manifest_report.json'}")


if __name__ == "__main__":
    main()
