"""
[06] Run one full Brain-Semantoks finetune job.

- Loads pretrained Brain-Semantoks, attaches a downstream head, and finetunes
  encoder + head for a single task/seed.
- Run directly from manifests; this script does not use pre-extracted features.
- Inputs are one task manifest and pretrained weight/config/mapping files.
- Outputs are best/last checkpoints, metrics.json, prediction CSVs, train log,
  and config.yaml under outputs/.../runs/{task}_finetune_s{seed}.
- Typical command:
  python tools/06_run_one_finetune.py --site huoshan --task abide_age --seed 4 --device cuda
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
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


class DownstreamHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class FinetuneModel(nn.Module):
    def __init__(self, encoder: nn.Module, head: nn.Module, feature_type: str = "cls_avg"):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.feature_type = feature_type

    def forward(self, x):
        out = self.encoder(x, atlas=0, mask=None)
        feat = C.extract_features_from_output(out, self.feature_type)
        return self.head(feat)


def make_loader(manifest: Path, split: str, args, seed: int, shuffle: bool) -> DataLoader:
    max_samples = getattr(args, f"max_{split}_samples")
    num_crops = args.train_crops if split == "train" else args.eval_crops
    crop_mode = "random" if split == "train" else "regular"
    ds = C.ManifestDataset(
        manifest,
        split=split,
        target_length=args.target_length,
        num_crops=num_crops,
        crop_mode=crop_mode,
        max_samples=max_samples,
        seed=seed,
    )
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers, collate_fn=C.simple_collate)


def evaluate(model, loader, task_cfg, device, target_mean: float, target_std: float) -> Dict[str, Any]:
    model.eval()
    outputs: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    group_ids: List[str] = []
    sample_ids: List[str] = []
    subject_ids: List[str] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)  # [B, crops, C, T]
            crop_outs = []
            for crop_idx in range(x.shape[1]):
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    crop_outs.append(model(x[:, crop_idx]).float().cpu())
            out = torch.stack(crop_outs, dim=0).mean(dim=0).numpy()
            outputs.append(out)
            targets.append(batch["target"].cpu().numpy())
            group_ids.extend(batch["group_id"])
            sample_ids.extend(batch["sample_id"])
            subject_ids.extend(batch["subject_id"])
    raw_targets = np.concatenate(targets, axis=0) if targets else np.zeros((0,), dtype=float)
    pred = np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 1), dtype=float)
    if task_cfg.is_regression:
        pred_std = pred.reshape(-1)
        y_std = (raw_targets.astype(float) - target_mean) / target_std
        gids, gy, gp = C.aggregate_by_group(group_ids, y_std, pred_std, classification=False)
        metrics = C.regression_metrics(gy, gp, target_mean, target_std)
        return {"metrics": metrics, "group_ids": gids, "targets_std": gy, "pred_std": gp, "sample_ids": sample_ids, "subject_ids": subject_ids}
    gids, gy, glogits = C.aggregate_by_group(group_ids, raw_targets.astype(int), pred, classification=True)
    metrics = C.classification_metrics(gy, glogits, task_cfg.num_classes)
    return {"metrics": metrics, "group_ids": gids, "targets": gy, "logits": glogits, "sample_ids": sample_ids, "subject_ids": subject_ids}


def save_group_predictions(path: Path, task_name: str, seed: int, split: str, eval_data: Dict[str, Any], task_cfg, target_mean: float, target_std: float) -> None:
    if task_cfg.is_regression:
        pred_raw = eval_data["pred_std"] * target_std + target_mean
        target_raw = eval_data["targets_std"] * target_std + target_mean
        C.save_predictions_csv(path, task_name, "finetune", seed, split, eval_data["group_ids"], eval_data["group_ids"], eval_data["group_ids"], target_raw, pred_raw)
    else:
        logits = np.asarray(eval_data["logits"])
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob = exp / exp.sum(axis=1, keepdims=True)
        pred = logits.argmax(axis=1)
        C.save_predictions_csv(path, task_name, "finetune", seed, split, eval_data["group_ids"], eval_data["group_ids"], eval_data["group_ids"], eval_data["targets"], pred, prob)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Brain-Semantoks finetune job.")
    C.add_common_cli(parser)
    parser.add_argument("--task", required=True, choices=C.TASK_ORDER)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--target-length", type=int, default=100)
    parser.add_argument("--train-crops", type=int, default=1)
    parser.add_argument("--eval-crops", type=int, default=1)
    parser.add_argument("--feature-type", default="cls_avg")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--class-weight", action="store_true", default=True)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    C.ensure_output_dirs(paths)
    C.set_seed(args.seed)
    device = C.get_device(args.device)
    task_cfg = C.TASKS[args.task]
    manifest = paths.out_root / "manifests" / f"{args.task}.csv"
    target_mean, target_std = C.target_stats_from_manifest(manifest) if task_cfg.is_regression else (0.0, 1.0)

    base_model, _config = C.load_bsem_model(paths, device)
    encoder = base_model.teacher_encoder
    for p in encoder.parameters():
        p.requires_grad = True
    out_dim = 1 if task_cfg.is_regression else task_cfg.num_classes
    feature_dim = int(base_model.embedding_dim) * 2 if args.feature_type in ("cls_avg", "cls_plus_mean_tokens") else int(base_model.embedding_dim)
    head = DownstreamHead(feature_dim, out_dim, args.hidden_dim, args.dropout)
    model = FinetuneModel(encoder, head, args.feature_type).to(device)

    train_loader = make_loader(manifest, "train", args, args.seed, shuffle=True)
    val_loader = make_loader(manifest, "val", args, args.seed, shuffle=False)
    test_loader = make_loader(manifest, "test", args, args.seed, shuffle=False)

    if task_cfg.is_regression:
        criterion = nn.MSELoss()
    else:
        train_targets = pd_read_targets(manifest, "train")
        weights = C.balanced_class_weights(train_targets, task_cfg.num_classes).to(device) if args.class_weight else None
        criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.backbone_lr},
        {"params": model.head.parameters(), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    run_dir = paths.out_root / "runs" / f"{args.task}_finetune_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_metric = float("inf") if task_cfg.is_regression else -float("inf")
    best_epoch = -1
    best_state = None
    patience = 0
    logs: List[Dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for batch in train_loader:
            x = batch["x"][:, 0].to(device)
            y_raw = batch["target"].to(device)
            if task_cfg.is_regression:
                y = ((y_raw - target_mean) / target_std).float()
            else:
                y = y_raw.long()
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(x)
                loss = criterion(out.squeeze(-1), y) if task_cfg.is_regression else criterion(out, y)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * x.shape[0]
            total_n += x.shape[0]
        scheduler.step()
        val_eval = evaluate(model, val_loader, task_cfg, device, target_mean, target_std)
        select_value = val_eval["metrics"]["mse"] if task_cfg.is_regression else val_eval["metrics"]["macro_f1"]
        better = select_value < best_metric if task_cfg.is_regression else select_value > best_metric
        if better:
            best_metric = float(select_value)
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"model_state_dict": best_state, "epoch": epoch, "config": vars(args)}, run_dir / "best.pt")
            patience = 0
        else:
            patience += 1
        logs.append({"epoch": epoch, "train_loss": total_loss / max(1, total_n), **{f"val_{k}": v for k, v in val_eval["metrics"].items()}})
        if patience >= args.patience:
            break

    torch.save({"model_state_dict": model.state_dict(), "epoch": logs[-1]["epoch"] if logs else 0, "config": vars(args)}, run_dir / "last.pt")
    if best_state is not None:
        model.load_state_dict(best_state)
    val_eval = evaluate(model, val_loader, task_cfg, device, target_mean, target_std)
    test_eval = evaluate(model, test_loader, task_cfg, device, target_mean, target_std)
    save_group_predictions(run_dir / "val_predictions.csv", args.task, args.seed, "val", val_eval, task_cfg, target_mean, target_std)
    save_group_predictions(run_dir / "test_predictions.csv", args.task, args.seed, "test", test_eval, task_cfg, target_mean, target_std)
    C.write_csv(run_dir / "train_log.csv", logs)
    C.write_json(run_dir / "config.yaml", {"task_name": args.task, "mode": "finetune", "seed": args.seed, "args": vars(args), "target_mean": target_mean, "target_std": target_std})
    metrics = {
        "task_name": args.task,
        "dataset": task_cfg.dataset,
        "mode": "finetune",
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_metric": best_metric,
        "test_metrics": test_eval["metrics"],
        "val_metrics": val_eval["metrics"],
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "n_test": len(test_loader.dataset),
        "checkpoint_path": str(run_dir / "best.pt"),
        "feature_path": None,
        "pretrain_ckpt_path": str(paths.weight_dir / "brainsemantoks_ckpt_epoch_100.pth"),
        "config_used_path": str(paths.weight_dir / "config_used.yaml"),
        "network_mapping_path": str(paths.weight_dir / "network_mapping.npz"),
        "schaefer_order": "from_manifest",
        "label_mapping": C.PPMI_LABEL_MAPPING if args.task == "ppmi_pd" else None,
    }
    C.write_json(run_dir / "metrics.json", metrics)
    print(f"[finetune] finished {args.task}/s{args.seed} -> {run_dir}")


def pd_read_targets(manifest: Path, split: str) -> np.ndarray:
    import pandas as pd

    df = pd.read_csv(manifest)
    return df[df["split"] == split]["target"].astype(int).to_numpy()


if __name__ == "__main__":
    main()
