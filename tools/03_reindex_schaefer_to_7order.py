"""
[03] Reindex Schaefer2018_400 from 17-network order to 7-network order.

- Computes a 7-order to 17-order ROI permutation from official CBIG/Yeo
  Schaefer atlas volumes using voxel overlap, then optionally writes
  `Schaefer2018_400_7order` sibling folders.
- Run after ROI layout checks and before final manifest generation.
- Inputs are official 7/17 atlas NIfTI files plus raw Schaefer `.npy` folders.
- Outputs are permutation/report files under features/metadata and reindexed
  `.npy` files in `Schaefer2018_400_7order`.
- Typical command:
  python tools/03_reindex_schaefer_to_7order.py --site huoshan --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def load_common():
    path = Path(__file__).with_name("00_bsem_table3_common.py")
    spec = importlib.util.spec_from_file_location("bsem_table3_common", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


C = load_common()


CBIG_BASE = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/"
    "v0.14.3-Update_Yeo2011_Schaefer2018_labelname/"
    "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
    "Parcellations/MNI"
)
ATLAS_7 = "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
ATLAS_17 = "Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz"


def ensure_atlas(path: Path, filename: str, allow_download: bool = True, base_url: str = CBIG_BASE) -> Path:
    target = path / filename
    if target.exists():
        return target
    if not allow_download:
        raise FileNotFoundError(target)
    path.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/{filename}"
    print(f"[schaefer] downloading {url}")
    urllib.request.urlretrieve(url, target)
    return target


def load_nifti(path: Path) -> np.ndarray:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError("nibabel is required. Install with `pip install nibabel`.") from exc
    img = nib.load(str(path))
    return np.asarray(img.get_fdata(), dtype=np.int32)


def compute_permutation(vol7: np.ndarray, vol17: np.ndarray, min_dice: float) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    if vol7.shape != vol17.shape:
        raise ValueError(f"Atlas shapes differ: 7={vol7.shape}, 17={vol17.shape}")
    perm = np.zeros(400, dtype=np.int64)
    report: List[Dict[str, Any]] = []
    vol17_sizes = np.bincount(vol17.reshape(-1).clip(min=0), minlength=401)
    for j in range(1, 401):
        mask = vol7 == j
        size7 = int(mask.sum())
        labels = vol17[mask]
        labels = labels[(labels >= 1) & (labels <= 400)]
        counts = np.bincount(labels, minlength=401)
        best_i = int(np.argmax(counts[1:]) + 1)
        overlap = int(counts[best_i])
        size17 = int(vol17_sizes[best_i])
        dice = float((2.0 * overlap) / (size7 + size17)) if (size7 + size17) > 0 else 0.0
        perm[j - 1] = best_i - 1
        report.append({
            "label_7order": j,
            "label_17order": best_i,
            "perm_value_zero_based": best_i - 1,
            "overlap_voxels": overlap,
            "size_7": size7,
            "size_17": size17,
            "dice": dice,
        })
    unique = len(set(perm.tolist()))
    low = [r for r in report if r["dice"] < min_dice]
    if unique != 400:
        raise RuntimeError(f"Permutation is not one-to-one: {unique}/400 unique matches.")
    if low:
        examples = low[:10]
        raise RuntimeError(f"{len(low)} parcels have dice < {min_dice}. Examples: {examples}")
    return perm, report


def source_schaefer_dir(paths, dataset: str) -> Path:
    return paths.dataset_root / dataset / "Schaefer2018_400"


def reindex_file(src: Path, dst: Path, perm_7_to_17: np.ndarray, overwrite: bool = False) -> Dict[str, Any]:
    if dst.exists() and not overwrite:
        return {"src": str(src), "dst": str(dst), "status": "exists"}
    arr = np.load(src, allow_pickle=False)
    original_shape = tuple(arr.shape)
    if arr.ndim != 2:
        raise ValueError(f"{src} expected 2D, got {arr.shape}")
    if arr.shape[0] == 400:
        x = arr
        transposed = False
    elif arr.shape[1] == 400:
        x = arr.T
        transposed = True
    else:
        raise ValueError(f"{src} has no 400-ROI axis: {arr.shape}")
    x7 = np.asarray(x[perm_7_to_17, :], dtype=np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, x7)
    return {"src": str(src), "dst": str(dst), "status": "written", "original_shape": str(original_shape), "saved_shape": str(tuple(x7.shape)), "transposed": transposed}


def reindex_dataset(paths, dataset: str, perm: np.ndarray, max_files: int, overwrite: bool) -> List[Dict[str, Any]]:
    src_root = source_schaefer_dir(paths, dataset)
    dst_root = paths.dataset_root / dataset / "Schaefer2018_400_7order"
    if not src_root.exists():
        return [{"dataset": dataset, "status": "missing_source", "src_root": str(src_root)}]
    files = sorted(src_root.rglob("*.npy"))
    if max_files > 0:
        files = files[:max_files]
    logs: List[Dict[str, Any]] = []
    for src in files:
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        item = reindex_file(src, dst, perm, overwrite=overwrite)
        item["dataset"] = dataset
        logs.append(item)
    return logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Reindex Schaefer2018_400 17-order data to 7-order.")
    C.add_common_cli(parser)
    parser.add_argument("--atlas-cache", default=None)
    parser.add_argument("--atlas-7", default=None)
    parser.add_argument("--atlas-17", default=None)
    parser.add_argument("--download-base-url", default=CBIG_BASE)
    parser.add_argument("--permutation-file", default=None, help="Existing schaefer400_7to17_permutation.npy; skips atlas download/overlap.")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--datasets", default="ABIDE,NKI,SALD,HCP,BHRC,PPMI,ADNI")
    parser.add_argument("--max-files", type=int, default=0, help="0 means all files; useful for smoke tests.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--min-dice", type=float, default=0.99)
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    meta_dir = paths.feature_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    perm_path = meta_dir / "schaefer400_7to17_permutation.npy"
    report_path = meta_dir / "schaefer400_7to17_report.json"

    if args.permutation_file:
        source_perm = Path(args.permutation_file)
        if not source_perm.exists():
            raise FileNotFoundError(source_perm)
        perm = np.load(source_perm)
        if perm.shape != (400,) or len(set(perm.astype(int).tolist())) != 400:
            raise RuntimeError(f"Invalid permutation file: {source_perm}, shape={perm.shape}, unique={len(set(perm.astype(int).tolist()))}")
        perm = perm.astype(np.int64)
        np.save(perm_path, perm)
        overlap_report = []
        summary: Dict[str, Any] = {
            "status": "loaded_existing_permutation",
            "source_permutation_file": str(source_perm),
            "permutation_path": str(perm_path),
            "unique_matches": int(len(set(perm.tolist()))),
            "dry_run": bool(args.dry_run),
            "overlap": overlap_report,
        }
    else:
        atlas_cache = Path(args.atlas_cache) if args.atlas_cache else meta_dir / "atlas_cache"
        atlas7 = Path(args.atlas_7) if args.atlas_7 else ensure_atlas(
            atlas_cache, ATLAS_7, allow_download=not args.no_download, base_url=args.download_base_url
        )
        atlas17 = Path(args.atlas_17) if args.atlas_17 else ensure_atlas(
            atlas_cache, ATLAS_17, allow_download=not args.no_download, base_url=args.download_base_url
        )

        vol7 = load_nifti(atlas7)
        vol17 = load_nifti(atlas17)
        perm, overlap_report = compute_permutation(vol7, vol17, min_dice=args.min_dice)
        np.save(perm_path, perm)
        summary = {
            "atlas_7": str(atlas7),
            "atlas_17": str(atlas17),
            "download_base_url": args.download_base_url,
            "permutation_path": str(perm_path),
            "unique_matches": int(len(set(perm.tolist()))),
            "min_dice": float(min(r["dice"] for r in overlap_report)),
            "mean_dice": float(np.mean([r["dice"] for r in overlap_report])),
            "max_dice": float(max(r["dice"] for r in overlap_report)),
            "dry_run": bool(args.dry_run),
            "overlap": overlap_report,
        }
    if args.dry_run:
        summary["status"] = "dry_run_ok"
        C.write_json(report_path, summary)
        print(f"[schaefer] dry-run OK. permutation -> {perm_path}")
        print(f"[schaefer] report -> {report_path}")
        return

    logs: List[Dict[str, Any]] = []
    for dataset in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        ds_logs = reindex_dataset(paths, dataset, perm, max_files=args.max_files, overwrite=args.overwrite)
        logs.extend(ds_logs)
        written = sum(1 for x in ds_logs if x.get("status") == "written")
        exists = sum(1 for x in ds_logs if x.get("status") == "exists")
        print(f"[schaefer] {dataset}: written={written} exists={exists} total={len(ds_logs)}")
    summary["status"] = "reindex_done"
    summary["reindex_log_csv"] = str(meta_dir / "schaefer400_reindex_log.csv")
    C.write_csv(meta_dir / "schaefer400_reindex_log.csv", logs)
    C.write_json(report_path, summary)
    print(f"[schaefer] permutation -> {perm_path}")
    print(f"[schaefer] report -> {report_path}")


if __name__ == "__main__":
    main()
