"""
[04] Extract frozen Brain-Semantoks features for LP/MLP.

- Loads the pretrained Brain-Semantoks checkpoint, freezes the teacher encoder,
  and saves deterministic features for each split.
- Run after final manifests point to checked Schaefer 7-order data.
- Inputs are manifests and pretrained weight/config/mapping files.
- Outputs are `features/<task>/<split>_features.npz` plus metadata.
- Typical command:
  python tools/04_extract_features.py --site huoshan --task all --batch-size 64
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def load_common():
    path = Path(__file__).with_name("00_bsem_table3_common.py")
    spec = importlib.util.spec_from_file_location("bsem_table3_common", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


C = load_common()


def extract_split(model, manifest_path: Path, split: str, device, args) -> Dict[str, np.ndarray]:
    num_crops = args.train_crops if split == "train" else args.eval_crops
    crop_mode = "center" if split == "train" else "regular"
    max_samples = getattr(args, f"max_{split}_samples")
    dataset = C.ManifestDataset(
        manifest_path,
        split=split,
        target_length=args.target_length,
        num_crops=num_crops,
        crop_mode=crop_mode,
        max_samples=max_samples,
        seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=C.simple_collate)
    all_features: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    sample_ids: List[str] = []
    subject_ids: List[str] = []
    group_ids: List[str] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)  # [B, crops, C, T]
            crop_feats = []
            for crop_idx in range(x.shape[1]):
                view = x[:, crop_idx]
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = model.teacher_encoder(view, atlas=0, mask=None)
                    feats = C.extract_features_from_output(out, args.feature_type)
                crop_feats.append(feats.float().cpu())
            feats = torch.stack(crop_feats, dim=0).mean(dim=0)
            all_features.append(feats.numpy())
            targets.append(batch["target"].cpu().numpy())
            sample_ids.extend(batch["sample_id"])
            subject_ids.extend(batch["subject_id"])
            group_ids.extend(batch["group_id"])
    if all_features:
        features = np.concatenate(all_features, axis=0)
        y = np.concatenate(targets, axis=0)
    else:
        features = np.zeros((0, 0), dtype=np.float32)
        y = np.zeros((0,), dtype=np.float32)
    return {
        "features": features.astype(np.float32),
        "targets": y.astype(np.float32),
        "sample_ids": np.asarray(sample_ids, dtype=object),
        "subject_ids": np.asarray(subject_ids, dtype=object),
        "group_ids": np.asarray(group_ids, dtype=object),
        "splits": np.asarray([split] * len(sample_ids), dtype=object),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen Brain-Semantoks features.")
    C.add_common_cli(parser)
    parser.add_argument("--task", default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--target-length", type=int, default=100)
    parser.add_argument("--train-crops", type=int, default=1)
    parser.add_argument("--eval-crops", type=int, default=8)
    parser.add_argument("--feature-type", default="cls_avg")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    C.ensure_output_dirs(paths)
    device = C.get_device(args.device)
    model, config = C.load_bsem_model(paths, device)
    ckpt_path = paths.weight_dir / "brainsemantoks_ckpt_epoch_100.pth"
    tasks = C.TASK_ORDER if args.task == "all" else [t.strip() for t in args.task.split(",") if t.strip()]
    metadata = {
        "site": paths.site,
        "feature_type": args.feature_type,
        "train_crops": args.train_crops,
        "eval_crops": args.eval_crops,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": C.file_sha256_short(ckpt_path),
        "config_used_path": str(paths.weight_dir / "config_used.yaml"),
        "network_mapping_path": str(paths.weight_dir / "network_mapping.npz"),
        "tasks": {},
    }
    for task in tasks:
        manifest = paths.out_root / "manifests" / f"{task}.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"Missing manifest for {task}: {manifest}")
        task_dir = paths.feature_root / task
        task_dir.mkdir(parents=True, exist_ok=True)
        metadata["tasks"][task] = {}
        for split in ["train", "val", "test"]:
            data = extract_split(model, manifest, split, device, args)
            out_path = task_dir / f"{split}_features.npz"
            np.savez_compressed(out_path, **data)
            metadata["tasks"][task][split] = {
                "path": str(out_path),
                "n_samples": int(data["features"].shape[0]),
                "feature_dim": int(data["features"].shape[1]) if data["features"].ndim == 2 and data["features"].shape[0] else None,
            }
            print(f"[features] {task}/{split}: {data['features'].shape} -> {out_path}")
    C.write_json(paths.feature_root / "metadata" / "feature_extraction_config.json", metadata)
    print(f"[features] metadata -> {paths.feature_root / 'metadata' / 'feature_extraction_config.json'}")


if __name__ == "__main__":
    main()
