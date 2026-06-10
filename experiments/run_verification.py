from __future__ import annotations

import argparse
from pathlib import Path

# Make the project package importable when this file is executed by path,
# e.g. `python experiments/train_models.py` from Colab. Without this,
# Python puts `experiments/` on sys.path instead of the project root.
import sys
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from verihyq.data import make_loaders
from verihyq.utils import ensure_dir, get_device, load_yaml, print_header, save_json
from verihyq.verification import verify_checkpoint


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify trained checkpoints: pure robustness, pure stability, pure reliability, and integrated drift.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only_dataset", type=str, default=None)
    parser.add_argument("--only_seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.quick:
        cfg["seed_list"] = _as_list(cfg.get("seed_list", [0]))[:1]
        cfg["verification"]["n_anchors"] = min(int(cfg["verification"].get("n_anchors", 8)), 8)
        cfg["verification"]["boundary_anchor_pool"] = min(int(cfg["verification"].get("boundary_anchor_pool", 64)), 64)
        cfg["verification"]["pgd_steps"] = min(int(cfg["verification"].get("pgd_steps", 2)), 2)
        cfg["verification"]["pgd_restarts"] = 1
        cfg["verification"]["random_search_trials"] = min(int(cfg["verification"].get("random_search_trials", 8)), 8)
        cfg["verification"]["reliability_repeats"] = min(int(cfg["verification"].get("reliability_repeats", 3)), 3)
        cfg["model"]["n_qubits_list"] = _as_list(cfg["model"].get("n_qubits_list", [2]))[:1]
        cfg["model"]["depth_list"] = _as_list(cfg["model"].get("depth_list", [1]))[:1]
    if args.only_dataset:
        cfg["datasets"] = [d for d in cfg["datasets"] if d["name"] == args.only_dataset]
    if args.only_seed is not None:
        cfg["seed_list"] = [int(args.only_seed)]

    out = Path(cfg.get("output_dir", "outputs"))
    csv_dir = ensure_dir(out / "csv")
    manifest_dir = ensure_dir(out / "manifests")
    device = get_device(cfg.get("device", "auto"))
    save_json(cfg, manifest_dir / "verification_config_used.json")
    print_header(f"Verification on device={device}")

    target_all, anchor_all = [], []
    for dcfg in cfg["datasets"]:
        for seed in cfg.get("seed_list", [0]):
            _, _, test_loader, _ = make_loaders(cfg, dcfg, int(seed))
            for n_qubits in _as_list(cfg["model"].get("n_qubits_list", [4])):
                for depth in _as_list(cfg["model"].get("depth_list", [2])):
                    ckpt = out / "checkpoints" / f"{dcfg['name']}_seed{seed}_q{n_qubits}_d{depth}.pt"
                    if not ckpt.exists():
                        print(f"SKIP missing checkpoint {ckpt}", flush=True)
                        continue
                    print_header(f"VERIFY {ckpt.name}")
                    tdf, adf = verify_checkpoint(str(ckpt), dcfg["name"], int(seed), test_loader, cfg, device)
                    target_all.append(tdf)
                    anchor_all.append(adf)
                    pd.concat(target_all, ignore_index=True).to_csv(csv_dir / "verification_target_summary.csv", index=False)
                    pd.concat(anchor_all, ignore_index=True).to_csv(csv_dir / "verification_anchor_summary.csv", index=False)
                    print(tdf[["dataset", "seed", "num_classes", "n_qubits", "depth", "radius_l2", "mean_integrated_tv", "mean_max_isolated_tv", "mean_amplification_ratio", "robust_status", "stability_status", "reliability_status"]], flush=True)
    if target_all:
        t = pd.concat(target_all, ignore_index=True)
        a = pd.concat(anchor_all, ignore_index=True)
        t.to_csv(csv_dir / "verification_target_summary.csv", index=False)
        a.to_csv(csv_dir / "verification_anchor_summary.csv", index=False)
        grouped = t.groupby(["dataset", "num_classes", "n_qubits", "depth", "radius_l2"]).agg(
            n_rows=("checkpoint", "count"),
            mean_integrated_tv=("mean_integrated_tv", "mean"),
            mean_max_isolated_tv=("mean_max_isolated_tv", "mean"),
            mean_amplification_ratio=("mean_amplification_ratio", "mean"),
            std_amplification_ratio=("mean_amplification_ratio", "std"),
            mean_local_pass_global_fail_rate=("local_pass_global_fail_rate", "mean"),
            mean_verification_time_sec=("verification_time_sec", "mean"),
        ).reset_index()
        grouped.to_csv(csv_dir / "verification_target_grouped.csv", index=False)
        print(f"Saved verification outputs under {csv_dir}", flush=True)


if __name__ == "__main__":
    main()
