"""
[05] Train one LP or MLP head from saved Brain-Semantoks features.

- Reads `features/<task>/*_features.npz`, trains a linear or MLP head, and
  writes a complete single-run folder.
- Run after `04_extract_features.py`; this script does not load ROI `.npy`.
- Inputs are feature NPZ files and the task manifest.
- Outputs are best/last checkpoints, metrics.json, prediction CSVs, train log,
  and config.yaml under outputs/.../runs/{task}_{mode}_s{seed}.
- Typical command:
  python tools/05_run_one_head.py --site huoshan --task abide_age --mode lp --seed 4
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
from torch.utils.data import DataLoader, TensorDataset


def load_common():
    path = Path(__file__).with_name("00_bsem_table3_common.py")
    spec = importlib.util.spec_from_file_location("bsem_table3_common", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


C = load_common()


class LinearHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.net(x)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_npz(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, classification: bool) -> DataLoader:
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long if classification else torch.float32)
    return DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=shuffle)


def predict(model: nn.Module, x: np.ndarray, batch_size: int, device) -> np.ndarray:
    model.eval()
    outs = []
    loader = DataLoader(torch.tensor(x, dtype=torch.float32), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            outs.append(model(batch.to(device)).float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def evaluate(task_cfg, logits_or_pred: np.ndarray, targets: np.ndarray, group_ids: np.ndarray, target_mean: float, target_std: float) -> Dict[str, Any]:
    if task_cfg.is_regression:
        pred_std = logits_or_pred.reshape(-1)
        y_std = (targets.astype(float) - target_mean) / target_std
        gids, gy, gp = C.aggregate_by_group(group_ids.astype(str).tolist(), y_std, pred_std, classification=False)
        return {"metrics": C.regression_metrics(gy, gp, target_mean, target_std), "group_ids": gids, "targets_std": gy, "pred_std": gp}
    logits = logits_or_pred
    gids, gy, glogits = C.aggregate_by_group(group_ids.astype(str).tolist(), targets.astype(int), logits, classification=True)
    return {"metrics": C.classification_metrics(gy, glogits, task_cfg.num_classes), "group_ids": gids, "targets": gy, "logits": glogits}


def save_group_predictions(path: Path, task_name: str, mode: str, seed: int, split: str, eval_data: Dict[str, Any], task_cfg, target_mean: float, target_std: float) -> None:
    if task_cfg.is_regression:
        pred_raw = eval_data["pred_std"] * target_std + target_mean
        target_raw = eval_data["targets_std"] * target_std + target_mean
        C.save_predictions_csv(path, task_name, mode, seed, split, eval_data["group_ids"], eval_data["group_ids"], eval_data["group_ids"], target_raw, pred_raw)
    else:
        logits = np.asarray(eval_data["logits"])
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob = exp / exp.sum(axis=1, keepdims=True)
        pred = logits.argmax(axis=1)
        C.save_predictions_csv(path, task_name, mode, seed, split, eval_data["group_ids"], eval_data["group_ids"], eval_data["group_ids"], eval_data["targets"], pred, prob)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one LP/MLP head from saved features.")
    C.add_common_cli(parser)
    parser.add_argument("--task", required=True, choices=C.TASK_ORDER)
    parser.add_argument("--mode", required=True, choices=["lp", "mlp"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--class-weight", action="store_true", default=True)
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    C.ensure_output_dirs(paths)
    C.set_seed(args.seed)
    device = C.get_device(args.device)
    task_cfg = C.TASKS[args.task]
    epochs = args.epochs if args.epochs is not None else (80 if args.mode == "lp" else 100)
    run_dir = paths.out_root / "runs" / f"{args.task}_{args.mode}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    feature_dir = paths.feature_root / args.task
    train = load_npz(feature_dir / "train_features.npz")
    val = load_npz(feature_dir / "val_features.npz")
    test = load_npz(feature_dir / "test_features.npz")
    x_train, y_train_raw = train["features"], train["targets"].astype(float)
    x_val, y_val_raw = val["features"], val["targets"].astype(float)
    x_test, y_test_raw = test["features"], test["targets"].astype(float)
    target_mean, target_std = (float(y_train_raw.mean()), float(y_train_raw.std() or 1.0)) if task_cfg.is_regression else (0.0, 1.0)
    if target_std < 1e-8:
        target_std = 1.0
    y_train = ((y_train_raw - target_mean) / target_std).astype(np.float32) if task_cfg.is_regression else y_train_raw.astype(np.int64)
    y_val = ((y_val_raw - target_mean) / target_std).astype(np.float32) if task_cfg.is_regression else y_val_raw.astype(np.int64)

    in_dim = int(x_train.shape[1])
    out_dim = 1 if task_cfg.is_regression else task_cfg.num_classes
    model: nn.Module = LinearHead(in_dim, out_dim) if args.mode == "lp" else MLPHead(in_dim, out_dim, args.hidden_dim, args.dropout)
    model.to(device)
    if task_cfg.is_regression:
        criterion = nn.MSELoss()
    else:
        weights = C.balanced_class_weights(y_train, task_cfg.num_classes).to(device) if args.class_weight else None
        criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = make_loader(x_train, y_train, args.batch_size, True, task_cfg.is_classification)

    best_metric = float("inf") if task_cfg.is_regression else -float("inf")
    best_epoch = -1
    best_state = None
    patience = 0
    logs: List[Dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            if task_cfg.is_regression:
                loss = criterion(out.squeeze(-1), yb.float())
            else:
                loss = criterion(out, yb.long())
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * xb.shape[0]
            total_n += xb.shape[0]
        val_out = predict(model, x_val, args.batch_size, device)
        val_eval = evaluate(task_cfg, val_out, y_val_raw, val["group_ids"], target_mean, target_std)
        val_metrics = val_eval["metrics"]
        select_value = val_metrics["mse"] if task_cfg.is_regression else val_metrics["macro_f1"]
        better = select_value < best_metric if task_cfg.is_regression else select_value > best_metric
        if better:
            best_metric = float(select_value)
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"model_state_dict": best_state, "epoch": epoch, "config": vars(args)}, run_dir / "best.pt")
            patience = 0
        else:
            patience += 1
        logs.append({"epoch": epoch, "train_loss": total_loss / max(1, total_n), **{f"val_{k}": v for k, v in val_metrics.items()}})
        if patience >= args.patience:
            break

    torch.save({"model_state_dict": model.state_dict(), "epoch": logs[-1]["epoch"] if logs else 0, "config": vars(args)}, run_dir / "last.pt")
    if best_state is not None:
        model.load_state_dict(best_state)

    val_out = predict(model, x_val, args.batch_size, device)
    test_out = predict(model, x_test, args.batch_size, device)
    val_eval = evaluate(task_cfg, val_out, y_val_raw, val["group_ids"], target_mean, target_std)
    test_eval = evaluate(task_cfg, test_out, y_test_raw, test["group_ids"], target_mean, target_std)
    save_group_predictions(run_dir / "val_predictions.csv", args.task, args.mode, args.seed, "val", val_eval, task_cfg, target_mean, target_std)
    save_group_predictions(run_dir / "test_predictions.csv", args.task, args.mode, args.seed, "test", test_eval, task_cfg, target_mean, target_std)
    C.write_csv(run_dir / "train_log.csv", logs)
    config = {
        "task_name": args.task,
        "mode": args.mode,
        "seed": args.seed,
        "feature_dir": str(feature_dir),
        "target_mean": target_mean,
        "target_std": target_std,
        "args": vars(args),
    }
    C.write_json(run_dir / "config.yaml", config)
    metrics = {
        "task_name": args.task,
        "dataset": task_cfg.dataset,
        "mode": args.mode,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_metric": best_metric,
        "test_metrics": test_eval["metrics"],
        "val_metrics": val_eval["metrics"],
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
        "n_test": int(len(x_test)),
        "checkpoint_path": str(run_dir / "best.pt"),
        "feature_path": str(feature_dir),
        "pretrain_ckpt_path": str(paths.weight_dir / "brainsemantoks_ckpt_epoch_100.pth"),
        "config_used_path": str(paths.weight_dir / "config_used.yaml"),
        "network_mapping_path": str(paths.weight_dir / "network_mapping.npz"),
        "schaefer_order": "from_manifest",
        "label_mapping": C.PPMI_LABEL_MAPPING if args.task == "ppmi_pd" else None,
    }
    C.write_json(run_dir / "metrics.json", metrics)
    print(f"[head] finished {args.task}/{args.mode}/s{args.seed} -> {run_dir}")


if __name__ == "__main__":
    main()
