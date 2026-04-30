"""
[07] Generate HuoShan2 launch scripts for Table 3 runs.

- Creates one shell script per CUDA device, assigning LP/MLP/finetune runs in
  round-robin order and using the requested conda environment.
- Run after manifests and frozen features are ready.
- Inputs are task/mode/seed lists and output/feature roots.
- Outputs are `launch_scripts/run_gpu*.sh` plus `run_list.csv`.
- Typical command:
  python tools/07_make_launch_scripts.py --site huoshan --devices 1,2,3 --out-root outputs/bsem_table3_xxx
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-GPU launch scripts.")
    C.add_common_cli(parser)
    parser.add_argument("--devices", default="1,2,3")
    parser.add_argument("--tasks", default=",".join(C.TASK_ORDER))
    parser.add_argument("--modes", default="lp,mlp,finetune")
    parser.add_argument("--seeds", default="4,44,444")
    parser.add_argument("--head-batch-size", type=int, default=64)
    parser.add_argument("--finetune-batch-size", type=int, default=16)
    args = parser.parse_args()

    paths = C.paths_from_args(args)
    C.ensure_output_dirs(paths)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs: List[Dict[str, Any]] = []
    for task in tasks:
        for mode in modes:
            for seed in seeds:
                idx = len(runs) % len(devices)
                runs.append({"task": task, "mode": mode, "seed": seed, "device": devices[idx]})

    C.write_csv(paths.out_root / "launch_scripts" / "run_list.csv", runs)
    by_device = {d: [] for d in devices}
    for r in runs:
        by_device[r["device"]].append(r)

    for device, device_runs in by_device.items():
        script = paths.out_root / "launch_scripts" / f"run_gpu{device}.sh"
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"cd {paths.repo_root}",
            "if [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then",
            "  source ~/miniconda3/etc/profile.d/conda.sh",
            "elif [ -f ~/anaconda3/etc/profile.d/conda.sh ]; then",
            "  source ~/anaconda3/etc/profile.d/conda.sh",
            "elif command -v conda >/dev/null 2>&1; then",
            "  eval \"$(conda shell.bash hook)\"",
            "else",
            "  echo 'Could not initialize conda for launcher script.'",
            "  exit 1",
            "fi",
            f"conda activate {paths.conda_env}",
            f"mkdir -p {paths.out_root}/logs",
            "",
        ]
        for r in device_runs:
            run_name = f"{r['task']}_{r['mode']}_s{r['seed']}"
            log_path = f"{paths.out_root}/logs/{run_name}.log"
            if r["mode"] in ("lp", "mlp"):
                for split in ["train", "val", "test"]:
                    feat = f"{paths.feature_root}/{r['task']}/{split}_features.npz"
                    lines.append(f"test -f {feat} || (echo 'Missing feature: {feat}' && exit 1)")
                cmd = (
                    f"CUDA_VISIBLE_DEVICES={device} python tools/05_run_one_head.py "
                    f"--site {paths.site} --task {r['task']} --mode {r['mode']} --seed {r['seed']} "
                    f"--out-root {paths.out_root} --feature-root {paths.feature_root} --weight-dir {paths.weight_dir} "
                    f"--dataset-root {paths.dataset_root} --batch-size {args.head_batch_size}"
                )
            else:
                cmd = (
                    f"CUDA_VISIBLE_DEVICES={device} python tools/06_run_one_finetune.py "
                    f"--site {paths.site} --task {r['task']} --seed {r['seed']} "
                    f"--out-root {paths.out_root} --feature-root {paths.feature_root} --weight-dir {paths.weight_dir} "
                    f"--dataset-root {paths.dataset_root} --batch-size {args.finetune_batch_size}"
                )
            lines.append(f"echo '[launch] {run_name}'")
            lines.append(f"{cmd} 2>&1 | tee {log_path}")
            lines.append("")
        script.write_text("\n".join(lines), encoding="utf-8")
        try:
            script.chmod(0o755)
        except Exception:
            pass
        print(f"[launch] {device}: {len(device_runs)} runs -> {script}")
    print(f"[launch] run list -> {paths.out_root / 'launch_scripts' / 'run_list.csv'}")


if __name__ == "__main__":
    main()
