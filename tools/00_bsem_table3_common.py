"""
[00] Common utilities for Brain-Semantoks x Omni Table 3.

- Provides site-aware paths, task definitions, label parsing, dataset loading,
  model loading, metrics, and output helpers.
- Import this from the other tools scripts before generating manifests,
  extracting features, training heads, finetuning, or summarizing results.
- Inputs are local/HuoShan site flags, manifest CSV files, .npy ROI files,
  and Brain-Semantoks pretrained weights.
- Outputs are shared Python objects and helper functions used by the numbered
  tools scripts.
- Typical command: imported by `python tools/01_make_manifest.py --site local`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


TASK_ORDER = [
    "abide_age",
    "nki_age",
    "sald_age",
    "hcp_sex",
    "bhrc_sex",
    "ppmi_pd",
    "adni_mci",
    "adni_ad",
    "nki_edu",
]

MODE_ORDER = ["lp", "mlp", "finetune"]
DEFAULT_SEEDS = [4, 44, 444]

PPMI_LABEL_MAPPING = {"Control": 0, "Prodromal": 0, "PD": 1}


@dataclass(frozen=True)
class TaskConfig:
    task_name: str
    dataset: str
    target_name: str
    target_type: str
    num_classes: int = 1
    positive_label: Optional[str] = None
    table_label: Optional[str] = None

    @property
    def is_regression(self) -> bool:
        return self.target_type == "regression"

    @property
    def is_classification(self) -> bool:
        return self.target_type == "classification"


TASKS: Dict[str, TaskConfig] = {
    "abide_age": TaskConfig("abide_age", "ABIDE", "age", "regression", table_label="ABIDE Age"),
    "nki_age": TaskConfig("nki_age", "NKI", "age", "regression", table_label="NKI Age"),
    "sald_age": TaskConfig("sald_age", "SALD", "age", "regression", table_label="SALD Age"),
    "hcp_sex": TaskConfig("hcp_sex", "HCP", "sex", "classification", 2, table_label="HCP Sex"),
    "bhrc_sex": TaskConfig("bhrc_sex", "BHRC", "sex", "classification", 2, table_label="BHRC Sex"),
    "ppmi_pd": TaskConfig("ppmi_pd", "PPMI", "pd_diagnosis", "classification", 2, "PD", "PPMI PD"),
    "adni_mci": TaskConfig("adni_mci", "ADNI", "mci_diagnosis", "classification", 2, "MCI", "ADNI MCI"),
    "adni_ad": TaskConfig("adni_ad", "ADNI", "ad_diagnosis", "classification", 2, "AD", "ADNI AD"),
    "nki_edu": TaskConfig("nki_edu", "NKI", "education", "classification", 3, table_label="NKI Education"),
}


SITE_DEFAULTS = {
    "local": {
        "repo_root": None,
        "dataset_root": r"Y:\DATASETS\fmri_pretraining\fmri_dataset\roi",
        "conda_env": "brain-dl",
    },
    "huoshan": {
        "repo_root": "/vePFS-0x0d/nzh/repo/Brain-Semantoks",
        "dataset_root": "/vePFS-0x0d/nzh/data/dataset4/DATASETS/fmri_pretraining/fmri_dataset/roi",
        "weight_dir": "/vePFS-0x0d/nzh/pretrain_weights/bsem",
        "conda_env": "bsem",
    },
    "labserver": {
        "repo_root": "/mnt/dataset3/nzh/ffm/brain_semantoks/repo",
        "dataset_root": "/mnt/dataset4/DATASETS/fmri_pretraining/fmri_dataset/roi",
        "weight_dir": "/mnt/dataset3/nzh/ffm/brain_semantoks/pretrain_weights/bsem",
        "conda_env": "/data/ningzh/envs/bsem",
    },
}


ATLAS_FOLDERS: Dict[str, Dict[str, Dict[str, str]]] = {
    "local": {
        "ABIDE": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space-MNI_dseg"},
        "NKI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space"},
        "SALD": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space"},
        "HCP": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "atl-Buckner7"},
        "BHRC": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space"},
        "PPMI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space-MNI_dseg"},
        "ADNI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space-MNI_dseg"},
    },
    "huoshan": {
        "ABIDE": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7"},
        "NKI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7"},
        "SALD": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7"},
        "HCP": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7"},
        "BHRC": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7"},
        "PPMI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7"},
        "ADNI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7"},
    },
    "labserver": {
        "ABIDE": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space-MNI_dseg"},
        "NKI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space"},
        "SALD": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space"},
        "HCP": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "atl-Buckner7"},
        "BHRC": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space"},
        "PPMI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space-MNI_dseg"},
        "ADNI": {"schaefer": "Schaefer2018_400", "tian": "Tian_Subcortex_S3_3T", "buckner": "Buckner7_space-MNI_dseg"},
    },
}


@dataclass
class SitePaths:
    site: str
    repo_root: Path
    dataset_root: Path
    weight_dir: Path
    out_root: Path
    feature_root: Path
    conda_env: str


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M")


def resolve_site_paths(
    site: str,
    dataset_root: Optional[str] = None,
    weight_dir: Optional[str] = None,
    out_root: Optional[str] = None,
    feature_root: Optional[str] = None,
    conda_env: Optional[str] = None,
) -> SitePaths:
    if site not in SITE_DEFAULTS:
        raise ValueError(f"Unknown site: {site}")
    rr = Path(SITE_DEFAULTS[site].get("repo_root") or repo_root())
    ds = Path(dataset_root or SITE_DEFAULTS[site]["dataset_root"])
    if weight_dir:
        wd = Path(weight_dir)
    elif site == "local":
        wd = rr.parent / "pretrain_weights" / "bsem"
    else:
        wd = Path(SITE_DEFAULTS[site]["weight_dir"])
    out = Path(out_root) if out_root else rr / "outputs" / f"bsem_table3_{now_stamp()}"
    feat = Path(feature_root) if feature_root else rr / "features"
    env = conda_env or SITE_DEFAULTS[site]["conda_env"]
    return SitePaths(site=site, repo_root=rr, dataset_root=ds, weight_dir=wd, out_root=out, feature_root=feat, conda_env=env)


def add_common_cli(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--site", choices=["local", "huoshan", "labserver"], default="local")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--weight-dir", default=None)
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--feature-root", default=None)
    parser.add_argument("--conda-env", default=None)


def paths_from_args(args: argparse.Namespace) -> SitePaths:
    return resolve_site_paths(
        site=args.site,
        dataset_root=getattr(args, "dataset_root", None),
        weight_dir=getattr(args, "weight_dir", None),
        out_root=getattr(args, "out_root", None),
        feature_root=getattr(args, "feature_root", None),
        conda_env=getattr(args, "conda_env", None),
    )


def ensure_output_dirs(paths: SitePaths) -> None:
    for name in ["manifests", "logs", "runs", "summaries", "launch_scripts"]:
        (paths.out_root / name).mkdir(parents=True, exist_ok=True)
    (paths.feature_root / "metadata").mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def read_split_lines(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    lines = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s:
                lines.append(s)
    return lines


def translate_dataset_path(path_text: str, dataset_root: Path) -> Path:
    """Map split paths from /mnt or HuoShan prefixes to the selected dataset root."""
    s = path_text.strip().strip('"').strip("'").replace("\\", "/")
    marker = "/fmri_pretraining/fmri_dataset/roi/"
    if marker in s:
        rel = s.split(marker, 1)[1]
        return dataset_root / Path(*rel.split("/"))
    marker2 = "/DATASETS/fmri_pretraining/fmri_dataset/roi/"
    if marker2 in s:
        rel = s.split(marker2, 1)[1]
        return dataset_root / Path(*rel.split("/"))
    p = Path(path_text)
    if p.is_absolute() and p.exists():
        return p
    return dataset_root / Path(*s.split("/"))


def strip_npy_suffix(name: str) -> str:
    base = Path(name).name
    if base.endswith(".npy"):
        base = base[:-4]
    return base


def normalize_numeric_id(value: Any) -> str:
    s = str(value).strip()
    s = re.sub(r"\.0$", "", s)
    s = s.replace("sub-", "")
    if s.startswith("A") and s[1:].isdigit():
        s = s[1:]
    if s.isdigit():
        s = s.lstrip("0") or "0"
    return s


def file_id_from_abide(path_or_name: str) -> str:
    base = strip_npy_suffix(path_or_name)
    return base.replace("_func_minimal_MNI2mm_96x96x96", "")


def subject_from_sub_filename(path_or_name: str) -> str:
    base = strip_npy_suffix(path_or_name)
    m = re.search(r"sub-([^_]+)", base)
    if m:
        return normalize_numeric_id(m.group(1))
    m = re.search(r"([A-Z]?\d{4,})", base)
    if m:
        return normalize_numeric_id(m.group(1))
    return normalize_numeric_id(base)


def parse_hcp_ids(path_or_name: str) -> Tuple[str, str, str]:
    base = strip_npy_suffix(path_or_name)
    if "__" in base:
        subject, rest = base.split("__", 1)
    else:
        subject, rest = base.split("_", 1)
    m = re.search(r"(\d{4}-\d{4})$", rest)
    window = m.group(1) if m else rest.split("_")[-1]
    return subject, f"{subject}__{rest}", window


def class_from_path(path_text: str) -> Optional[str]:
    s = path_text.replace("\\", "/")
    for cls in ["AD", "MCI", "CN"]:
        if f"/{cls}/" in s:
            return cls
    return None


def dataset_dir(paths: SitePaths, dataset: str) -> Path:
    return paths.dataset_root / dataset


def atlas_dir(paths: SitePaths, dataset: str, atlas_kind: str, prefer_7order: bool = True) -> Path:
    folders = ATLAS_FOLDERS[paths.site][dataset]
    base = dataset_dir(paths, dataset)
    folder = folders[atlas_kind]
    if atlas_kind == "schaefer" and prefer_7order:
        candidate = base / "Schaefer2018_400_7order"
        if candidate.exists():
            return candidate
    return base / folder


def split_dir(dataset_root: Path, dataset: str, preferred: str) -> Path:
    return dataset_root / dataset / preferred


def load_metadata_csv(paths: SitePaths, dataset: str) -> pd.DataFrame:
    path = paths.dataset_root / "data_csv" / f"{dataset}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing metadata CSV for {dataset}: {path}")
    return pd.read_csv(path)


def make_lookup(df: pd.DataFrame, key_col: str, normalize: bool = True) -> Dict[str, pd.DataFrame]:
    tmp = df.copy()
    key = tmp[key_col].map(normalize_numeric_id if normalize else lambda x: str(x).strip())
    tmp["_lookup_key"] = key
    return {k: g.copy() for k, g in tmp.groupby("_lookup_key")}


def choose_first_target_row(rows: pd.DataFrame, target_col: str) -> Optional[pd.Series]:
    if rows.empty:
        return None
    ranked = rows.copy()
    if "session_id" in ranked.columns:
        ranked["_session_rank"] = ranked["session_id"].astype(str).str.upper().eq("BAS1").map(lambda x: 0 if x else 1)
    elif "wave" in ranked.columns:
        ranked["_session_rank"] = ranked["wave"].astype(str).str.upper().eq("BAS1").map(lambda x: 0 if x else 1)
    else:
        ranked["_session_rank"] = 0
    ranked["_target_rank"] = ranked[target_col].isna().map(lambda x: 1 if x else 0)
    ranked = ranked.sort_values(["_target_rank", "_session_rank"], kind="mergesort")
    if ranked.iloc[0][target_col] != ranked.iloc[0][target_col]:
        return None
    return ranked.iloc[0]


def list_npy_files(root: Path, recursive: bool = False) -> List[Path]:
    if not root.exists():
        return []
    return sorted(root.rglob("*.npy") if recursive else root.glob("*.npy"))


def build_index(root: Path, parser, recursive: bool = False) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for p in list_npy_files(root, recursive=recursive):
        key = parser(str(p))
        index.setdefault(key, p)
    return index


def file_sha256_short(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()[:16]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_device(device_arg: str = "auto"):
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_roi_matrix(path: Path, expected_rois: int, allow_transpose: bool = True) -> Tuple[np.ndarray, bool]:
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2:
        raise ValueError(f"{path} expected 2D array, got shape {arr.shape}")
    transposed = False
    if arr.shape[0] == expected_rois:
        out = arr
    elif allow_transpose and arr.shape[1] == expected_rois:
        out = arr.T
        transposed = True
    else:
        raise ValueError(f"{path} expected {expected_rois} ROIs in one dimension, got {arr.shape}")
    return np.asarray(out, dtype=np.float32), transposed


def zscore_roiwise(x: np.ndarray) -> np.ndarray:
    mean = np.nanmean(x, axis=1, keepdims=True)
    std = np.nanstd(x, axis=1, keepdims=True)
    return (x - mean) / (std + 1e-8)


def crop_or_pad(x: np.ndarray, target_length: int, crop_start: int) -> np.ndarray:
    if x.shape[1] < target_length:
        pad = target_length - x.shape[1]
        return np.pad(x, ((0, 0), (0, pad)), mode="constant")
    max_start = x.shape[1] - target_length
    start = max(0, min(int(crop_start), max_start))
    return x[:, start : start + target_length]


def crop_starts(length: int, target_length: int, num_crops: int, mode: str, rng: Optional[np.random.Generator] = None) -> List[int]:
    if length <= target_length:
        return [0] * num_crops
    max_start = length - target_length
    if mode == "random":
        rng = rng or np.random.default_rng()
        return [int(rng.integers(0, max_start + 1)) for _ in range(num_crops)]
    if num_crops <= 1:
        return [max_start // 2]
    return [int(x) for x in np.linspace(0, max_start, num_crops)]


def load_three_atlases(row: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, bool]]:
    sch, sch_t = load_roi_matrix(Path(row["path_schaefer"]), 400)
    tian, tian_t = load_roi_matrix(Path(row["path_tian"]), 50)
    buck, buck_t = load_roi_matrix(Path(row["path_buckner"]), 7)
    return sch, tian, buck, {"schaefer": sch_t, "tian": tian_t, "buckner": buck_t}


def align_atlas_lengths(sch: np.ndarray, tian: np.ndarray, buck: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    common_length = min(sch.shape[1], tian.shape[1], buck.shape[1])
    return sch[:, :common_length], tian[:, :common_length], buck[:, :common_length], common_length


def load_concat_sample(row: Mapping[str, Any], target_length: int, crop_start: int) -> Tuple[np.ndarray, Dict[str, bool]]:
    sch, tian, buck, transpose_info = load_three_atlases(row)
    sch, tian, buck, _ = align_atlas_lengths(sch, tian, buck)
    x = np.concatenate([sch, tian, buck], axis=0)
    x = zscore_roiwise(x)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = crop_or_pad(x, target_length, crop_start)
    return x.astype(np.float32), transpose_info


class ManifestDataset:
    def __init__(
        self,
        manifest_path: Path,
        split: str,
        target_length: int = 100,
        num_crops: int = 1,
        crop_mode: str = "center",
        max_samples: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        df = pd.read_csv(self.manifest_path)
        self.df = df[df["split"].astype(str) == split].reset_index(drop=True)
        if max_samples is not None:
            self.df = self.df.head(int(max_samples)).reset_index(drop=True)
        self.split = split
        self.target_length = target_length
        self.num_crops = num_crops
        self.crop_mode = crop_mode
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx].to_dict()
        sch, tian, buck, _ = load_three_atlases(row)
        _, _, _, common_length = align_atlas_lengths(sch, tian, buck)
        starts = crop_starts(common_length, self.target_length, self.num_crops, self.crop_mode, self.rng)
        xs = []
        for start in starts:
            x, _ = load_concat_sample(row, self.target_length, start)
            xs.append(x)
        target = float(row["target"])
        return {
            "x": np.stack(xs, axis=0),
            "target": target,
            "sample_id": str(row["sample_id"]),
            "subject_id": str(row["subject_id"]),
            "group_id": str(row["group_id"]),
            "split": self.split,
        }


def simple_collate(batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    import torch

    xs = torch.tensor(np.stack([b["x"] for b in batch], axis=0), dtype=torch.float32)
    targets = torch.tensor([b["target"] for b in batch], dtype=torch.float32)
    return {
        "x": xs,
        "target": targets,
        "sample_id": [b["sample_id"] for b in batch],
        "subject_id": [b["subject_id"] for b in batch],
        "group_id": [b["group_id"] for b in batch],
        "split": [b["split"] for b in batch],
    }


def load_bsem_model(paths: SitePaths, device: Any):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    import yaml

    sys.path.insert(0, str(paths.repo_root))
    from simdino import SimDINOModel

    config_path = paths.weight_dir / "config_used.yaml"
    ckpt_path = paths.weight_dir / "brainsemantoks_ckpt_epoch_100.pth"
    network_path = paths.weight_dir / "network_mapping.npz"
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["data"]["network_map_path"] = str(network_path)

    data_cfg = config["data"]
    model_cfg = config["model"]
    dino_cfg = config["dino"]
    ssl_cfg = config["ssl"]
    mask_cfg = config.get("masking", {})
    atlas_names = []
    atlas_network_counts = []
    total_rois = 0
    for atlas_type in ["schaefer", "tian", "buckner"]:
        atlas_name = data_cfg.get(f"{atlas_type}_atlas")
        if atlas_name is not None:
            atlas_names.append(atlas_name)
            atlas_network_counts.append(int(data_cfg[f"{atlas_type}_networks"]))
            total_rois += int(data_cfg[f"{atlas_type}_rois"])

    embedding_dim = int(model_cfg["embedding_dim"])
    model = SimDINOModel(
        patch_size=int(data_cfg["patch_size"]),
        target_time_length=int(data_cfg["target_signal_length"]),
        embedding_dim=embedding_dim,
        depth=int(model_cfg["depth"]),
        mlp_dim=embedding_dim * 4,
        heads=max(1, embedding_dim // 64),
        global_pooling=model_cfg.get("global_pooling", "cls"),
        drop_path_rate=float(model_cfg.get("drop_path_rate", 0.0)),
        layer_scale_init_value=model_cfg.get("layer_scale_init_value", None),
        emb_dropout=float(model_cfg.get("emb_dropout", 0.0)),
        network_data_path=str(network_path),
        atlas_names=atlas_names,
        projection_hidden_dim=int(model_cfg["projection_hidden_dim"]),
        projection_output_dim=int(model_cfg["projection_output_dim"]),
        projection_bottleneck_dim=int(model_cfg["projection_bottleneck_dim"]),
        projection_nlayers=int(model_cfg["projection_nlayers"]),
        base_teacher_momentum=float(dino_cfg["base_teacher_momentum"]),
        coeff=float(dino_cfg["coeff"]),
        do_masking=float(mask_cfg.get("masking_frequency", 0.0)) > 0,
        mask_loss_weight=float(ssl_cfg.get("mask_loss_weight", 0.0)),
        network_loss_weight=float(ssl_cfg.get("network_loss_weight", 0.0)),
        use_separate_mask_predictor=bool(dino_cfg.get("use_separate_mask_predictor", False)),
        backbone_type=model_cfg.get("backbone_type", "cnn_tf"),
        max_spatial=bool(data_cfg.get("max_spatial", False)),
        min_spatial=bool(data_cfg.get("min_spatial", False)),
        total_rois=total_rois,
        atlas_network_counts=atlas_network_counts,
        tokenizer_config=model_cfg.get("tokenizer", {}).get("config"),
        tokenizer_final_norm=model_cfg.get("tokenizer", {}).get("final_norm", "layer"),
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    if next(iter(state_dict)).startswith("module."):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, config


def extract_features_from_output(output: Mapping[str, Any], feature_type: str = "cls_avg"):
    import torch

    if feature_type in ("cls_avg", "cls_plus_mean_tokens"):
        avg = output["tokens"][:, 1:].mean(dim=1)
        return torch.cat([avg, output["global_cls"]], dim=1)
    if feature_type == "cls":
        return output["global_cls"]
    if feature_type == "avg":
        return output["tokens"][:, 1:].mean(dim=1)
    raise ValueError(f"Unknown feature_type: {feature_type}")


def regression_metrics(y_true_std: np.ndarray, y_pred_std: np.ndarray, target_mean: float = 0.0, target_std: float = 1.0) -> Dict[str, float]:
    y_true_std = np.asarray(y_true_std, dtype=float).reshape(-1)
    y_pred_std = np.asarray(y_pred_std, dtype=float).reshape(-1)
    mse = float(np.mean((y_pred_std - y_true_std) ** 2))
    mae_std = float(np.mean(np.abs(y_pred_std - y_true_std)))
    if len(y_true_std) > 1 and np.std(y_true_std) > 0 and np.std(y_pred_std) > 0:
        pearson = float(np.corrcoef(y_true_std, y_pred_std)[0, 1])
    else:
        pearson = float("nan")
    ss_res = float(np.sum((y_true_std - y_pred_std) ** 2))
    ss_tot = float(np.sum((y_true_std - np.mean(y_true_std)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    y_true_raw = y_true_std * target_std + target_mean
    y_pred_raw = y_pred_std * target_std + target_mean
    return {
        "mse": mse,
        "pearson_r": pearson,
        "mae": mae_std,
        "r2": r2,
        "raw_mse": float(np.mean((y_pred_raw - y_true_raw) ** 2)),
        "raw_mae": float(np.mean(np.abs(y_pred_raw - y_true_raw))),
    }


def classification_metrics(y_true: np.ndarray, logits: np.ndarray, num_classes: int) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    logits = np.asarray(logits, dtype=float)
    pred = logits.argmax(axis=1)
    out = {
        "acc": float(accuracy_score(y_true, pred) * 100.0),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0) * 100.0),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0) * 100.0),
        "balanced_acc": float(balanced_accuracy_score(y_true, pred) * 100.0),
    }
    try:
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob = exp / exp.sum(axis=1, keepdims=True)
        if num_classes == 2:
            out["auroc"] = float(roc_auc_score(y_true, prob[:, 1]) * 100.0)
        else:
            out["auroc"] = float(roc_auc_score(y_true, prob, multi_class="ovr") * 100.0)
    except Exception:
        out["auroc"] = float("nan")
    return out


def aggregate_by_group(ids: Sequence[str], targets: np.ndarray, values: np.ndarray, classification: bool) -> Tuple[List[str], np.ndarray, np.ndarray]:
    df = pd.DataFrame({"group_id": list(ids), "target": np.asarray(targets).reshape(-1)})
    values = np.asarray(values)
    if values.ndim == 1:
        df["value"] = values
        grouped = df.groupby("group_id", sort=False).agg({"target": "first", "value": "mean"}).reset_index()
        return grouped["group_id"].astype(str).tolist(), grouped["target"].to_numpy(), grouped["value"].to_numpy()
    for i in range(values.shape[1]):
        df[f"value_{i}"] = values[:, i]
    agg = {"target": "first"}
    for i in range(values.shape[1]):
        agg[f"value_{i}"] = "mean"
    grouped = df.groupby("group_id", sort=False).agg(agg).reset_index()
    cols = [f"value_{i}" for i in range(values.shape[1])]
    return grouped["group_id"].astype(str).tolist(), grouped["target"].to_numpy(), grouped[cols].to_numpy()


def html_table(df: pd.DataFrame, title: str, note: str = "") -> str:
    style = """
    <style>
    body { font-family: Arial, sans-serif; margin: 24px; color: #111; }
    table { border-collapse: collapse; font-size: 13px; }
    th, td { border: 1px solid #bbb; padding: 6px 8px; text-align: center; }
    th { background: #f2f2f2; }
    caption { caption-side: top; font-weight: 700; font-size: 16px; margin-bottom: 8px; }
    .note { margin-top: 12px; max-width: 1100px; font-size: 12px; color: #333; }
    .best { color: #b00020; font-weight: 700; }
    .second { text-decoration: underline; }
    </style>
    """
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        + style
        + "</head><body>"
        + f"<h2>{html.escape(title)}</h2>"
        + df.to_html(index=False, escape=False)
        + (f"<div class='note'>{note}</div>" if note else "")
        + "</body></html>"
    )


def save_predictions_csv(
    path: Path,
    task_name: str,
    mode: str,
    seed: int,
    split: str,
    sample_ids: Sequence[str],
    subject_ids: Sequence[str],
    group_ids: Sequence[str],
    targets: Sequence[float],
    predictions: np.ndarray,
    logits_or_probs: Optional[np.ndarray] = None,
) -> None:
    rows = []
    predictions = np.asarray(predictions)
    for i, sid in enumerate(sample_ids):
        row = {
            "task_name": task_name,
            "mode": mode,
            "seed": seed,
            "split": split,
            "sample_id": sid,
            "subject_id": subject_ids[i],
            "group_id": group_ids[i],
            "target": targets[i],
            "prediction": predictions[i].item() if predictions.ndim == 1 else int(predictions[i]),
        }
        if logits_or_probs is not None:
            vals = np.asarray(logits_or_probs[i]).reshape(-1)
            for j, val in enumerate(vals):
                row[f"prob_class_{j}"] = float(val)
        rows.append(row)
    write_csv(path, rows)


def balanced_class_weights(targets: Sequence[int], num_classes: int):
    import torch

    y = np.asarray(targets, dtype=int)
    counts = np.bincount(y, minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0
    weights = len(y) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def target_stats_from_manifest(manifest_path: Path) -> Tuple[float, float]:
    df = pd.read_csv(manifest_path)
    train = df[df["split"] == "train"]["target"].astype(float).to_numpy()
    mean = float(train.mean())
    std = float(train.std())
    if not math.isfinite(std) or std < 1e-8:
        std = 1.0
    return mean, std
