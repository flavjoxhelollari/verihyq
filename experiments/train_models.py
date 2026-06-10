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
import torch

from verihyq.data import make_loaders
from verihyq.models import checkpoint_payload, make_model_from_meta
from verihyq.training import evaluate, train_one_model
from verihyq.utils import count_parameters, ensure_dir, get_device, load_yaml, print_header, save_json, set_seed


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VeriHyQ hybrid QML checkpoints.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip checkpoints that already exist.")
    parser.add_argument("--overwrite", action="store_true", help="Retrain even if checkpoint exists.")
    parser.add_argument("--only_dataset", type=str, default=None)
    parser.add_argument("--only_seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.quick:
        cfg["seed_list"] = _as_list(cfg.get("seed_list", [0]))[:1]
        cfg["training"]["epochs"] = min(int(cfg["training"].get("epochs", 2)), 2)
        cfg["training"]["early_stop_patience"] = min(int(cfg["training"].get("early_stop_patience", 2)), 2)
        cfg["model"]["n_qubits_list"] = _as_list(cfg["model"].get("n_qubits_list", [2]))[:1]
        cfg["model"]["depth_list"] = _as_list(cfg["model"].get("depth_list", [1]))[:1]
        for d in cfg["datasets"]:
            d["train_subset_per_class"] = min(int(d.get("train_subset_per_class") or 128), 128)
            d["test_subset_per_class"] = min(int(d.get("test_subset_per_class") or 64), 64)

    if args.only_dataset:
        cfg["datasets"] = [d for d in cfg["datasets"] if d["name"] == args.only_dataset]
    if args.only_seed is not None:
        cfg["seed_list"] = [int(args.only_seed)]

    out = Path(cfg.get("output_dir", "outputs"))
    ckpt_dir = ensure_dir(out / "checkpoints")
    csv_dir = ensure_dir(out / "csv")
    manifest_dir = ensure_dir(out / "manifests")
    device = get_device(cfg.get("device", "auto"))
    save_json(cfg, manifest_dir / "training_config_used.json")
    print_header(f"Training checkpoints on device={device}")

    rows = []
    summary_path = csv_dir / "training_summary.csv"
    if args.resume and summary_path.exists():
        rows = pd.read_csv(summary_path).to_dict(orient="records")

    for dcfg in cfg["datasets"]:
        for seed in cfg.get("seed_list", [0]):
            set_seed(int(seed))
            train_loader, val_loader, test_loader, meta = make_loaders(cfg, dcfg, int(seed))
            for n_qubits in _as_list(cfg["model"].get("n_qubits_list", [4])):
                for depth in _as_list(cfg["model"].get("depth_list", [2])):
                    ckpt_name = f"{dcfg['name']}_seed{seed}_q{n_qubits}_d{depth}.pt"
                    ckpt_path = ckpt_dir / ckpt_name
                    if args.resume and ckpt_path.exists() and not args.overwrite:
                        print(f"SKIP existing checkpoint: {ckpt_path}", flush=True)
                        continue
                    print_header(f"TRAIN dataset={dcfg['name']} seed={seed} q={n_qubits} depth={depth} classes={meta['num_classes']}")
                    model = make_model_from_meta(meta, cfg["model"], int(n_qubits), int(depth)).to(device)
                    n_params = count_parameters(model)
                    print(f"Parameters: {n_params:,}", flush=True)
                    model, train_info = train_one_model(model, train_loader, val_loader, device, cfg, verbose=True)
                    test_metrics = evaluate(model, test_loader, device)
                    payload = checkpoint_payload(model, meta, {**train_info, "test_metrics": test_metrics, "n_params": n_params})
                    torch.save(payload, ckpt_path)
                    row = {
                        "dataset": dcfg["name"],
                        "display_name": dcfg.get("display_name", dcfg["name"]),
                        "seed": int(seed),
                        "n_qubits": int(n_qubits),
                        "depth": int(depth),
                        "num_classes": int(meta["num_classes"]),
                        "checkpoint": str(ckpt_path),
                        "n_params": n_params,
                        "best_val_balanced_acc": train_info.get("best_val_balanced_acc", train_info.get("best_val_acc")),
                        "best_epoch": train_info["best_epoch"],
                        "test_acc": test_metrics["accuracy"],
                        "test_balanced_acc": test_metrics["balanced_accuracy"],
                        "test_macro_f1": test_metrics["macro_f1"],
                        "test_loss": test_metrics["loss"],
                        "train_time_sec": train_info["elapsed_sec"],
                    }
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(summary_path, index=False)
                    print(f"saved={ckpt_path} test_acc={test_metrics['accuracy']:.4f} macro_f1={test_metrics['macro_f1']:.4f}", flush=True)
    print(f"\nSaved training summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
