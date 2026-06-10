from __future__ import annotations

import argparse
import time
from pathlib import Path

# Make the project package importable when this file is executed by path,
# e.g. `python experiments/train_models.py` from Colab. Without this,
# Python puts `experiments/` on sys.path instead of the project root.
import sys
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from typing import Dict, List, Tuple

import pandas as pd
import torch

from verihyq.certificates import reliability_bound
from verihyq.data import make_loaders
from verihyq.models import load_checkpoint_model
from verihyq.reliability import exact_reliability_tv, finite_shot_reliability_tv, reliability_terms
from verihyq.utils import ensure_dir, get_device, load_yaml, pass_warn_fail, print_header, save_json
from verihyq.verification import select_boundary_anchors


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _append_rows(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulated reliability sweep: reference vs deployed noise and finite shots.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only_dataset", type=str, default=None)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    rs = cfg["reliability_sweep"]
    if args.quick:
        cfg["seed_list"] = _as_list(cfg.get("seed_list", [0]))[:1]
        cfg["model"]["n_qubits_list"] = _as_list(cfg["model"].get("n_qubits_list", [2]))[:1]
        cfg["model"]["depth_list"] = _as_list(cfg["model"].get("depth_list", [1]))[:1]
        rs["n_anchors"] = min(int(rs.get("n_anchors", 8)), 8)
        rs["shots"] = _as_list(rs.get("shots", [128, 512]))[:2]
        rs["noise_p_values"] = _as_list(rs.get("noise_p_values", [0.0, 0.02]))[:2]
        rs["readout_error_values"] = _as_list(rs.get("readout_error_values", [0.0]))[:1]
        rs["repeats"] = min(int(rs.get("repeats", 3)), 3)
    if args.only_dataset:
        cfg["datasets"] = [d for d in cfg["datasets"] if d["name"] == args.only_dataset]

    out = Path(cfg.get("output_dir", "outputs"))
    csv_dir = ensure_dir(out / "csv")
    manifest_dir = ensure_dir(out / "manifests")
    csv_path = csv_dir / "reliability_sweep.csv"
    grouped_path = csv_dir / "reliability_sweep_grouped.csv"
    if args.overwrite and csv_path.exists():
        csv_path.unlink()
    device = get_device(cfg.get("device", "auto"))
    save_json(cfg, manifest_dir / "reliability_sweep_config_used.json")
    print_header(f"Reliability sweep on device={device}")

    rows_buffer: List[Dict] = []
    existing = pd.read_csv(csv_path) if args.resume and csv_path.exists() else pd.DataFrame()
    existing_keys = set()
    if not existing.empty:
        for _, r in existing.iterrows():
            existing_keys.add((r.dataset, int(r.seed), int(r.n_qubits), int(r.depth), float(r.noise_p_dep), int(r.shots), float(r.readout_error)))

    for dcfg in cfg["datasets"]:
        for seed in cfg.get("seed_list", [0]):
            _, _, test_loader, _ = make_loaders(cfg, dcfg, int(seed))
            for q in _as_list(cfg["model"].get("n_qubits_list", [4])):
                for depth in _as_list(cfg["model"].get("depth_list", [2])):
                    ckpt = out / "checkpoints" / f"{dcfg['name']}_seed{seed}_q{q}_d{depth}.pt"
                    if not ckpt.exists():
                        print(f"SKIP missing checkpoint {ckpt}", flush=True)
                        continue
                    model, _ = load_checkpoint_model(str(ckpt), device)
                    anchors_x, _, _ = select_boundary_anchors(model, test_loader, device, int(rs.get("n_anchors", 100)), int(cfg.get("verification", {}).get("boundary_anchor_pool", 1000)))
                    constants = model.constants(noise_eta=1.0)
                    for p_dep in _as_list(rs.get("noise_p_values", [0.01])):
                        for shots in _as_list(rs.get("shots", [8192])):
                            for readout_error in _as_list(rs.get("readout_error_values", [0.0])):
                                key = (dcfg["name"], int(seed), int(q), int(depth), float(p_dep), int(shots), float(readout_error))
                                if key in existing_keys:
                                    print(f"SKIP existing {key}", flush=True)
                                    continue
                                t0 = time.time()
                                exact_tv = exact_reliability_tv(model, anchors_x, float(rs.get("noise_p_ref", 0.0)), float(p_dep))
                                finite_tv = finite_shot_reliability_tv(model, anchors_x, float(rs.get("noise_p_ref", 0.0)), float(p_dep), shots=int(shots), repeats=int(rs.get("repeats", 20)))
                                terms = reliability_terms(
                                    model, float(rs.get("noise_p_ref", 0.0)), float(p_dep), int(shots),
                                    readout_error=float(readout_error),
                                    beta=float(rs.get("beta", cfg.get("verification", {}).get("reliability_beta", 1e-3))),
                                    shot_bound_mode=str(rs.get("shot_bound_mode", cfg.get("verification", {}).get("shot_bound_mode", "hoeffding"))),
                                )
                                b_rel = reliability_bound(constants, terms)
                                row = {
                                    "dataset": dcfg["name"], "seed": int(seed), "n_qubits": int(q), "depth": int(depth), "num_classes": int(model.cfg.num_classes),
                                    "noise_p_dep": float(p_dep), "shots": int(shots), "readout_error": float(readout_error), "checkpoint": ckpt.name,
                                    "exact_tv_mean": float(exact_tv.mean().item()), "exact_tv_max": float(exact_tv.max().item()),
                                    "finite_shot_tv_mean": float(finite_tv.mean().item()), "finite_shot_tv_max": float(finite_tv.max().item()),
                                    "certificate_upper": float(b_rel), "certificate_status": pass_warn_fail(b_rel, float(rs.get("tau_reliability", cfg.get("verification", {}).get("tau_reliability", 0.12)))),
                                    "shot_term": float(terms["shot_term"]),
                                    "shot_term_hoeffding_l2": float(terms["shot_term_hoeffding_l2"]),
                                    "shot_term_categorical_tv": float(terms["shot_term_categorical_tv"]),
                                    "shot_bound_mode": str(terms.get("shot_bound_mode_name", "hoeffding")),
                                    "certificate_confidence": float(terms.get("confidence", 1.0)),
                                    "certificate_vacuous": bool(b_rel >= 1.0),
                                    "certificate_upper_clipped": float(min(b_rel, 1.0)),
                                    "eta_dep": float(terms["eta_dep"]), "runtime_sec": time.time() - t0,
                                }
                                rows_buffer.append(row)
                                _append_rows(csv_path, rows_buffer); rows_buffer.clear()
                                print(f"{key} exact={row['exact_tv_mean']:.4f} finite={row['finite_shot_tv_mean']:.4f} bound={b_rel:.4f}", flush=True)
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        grouped = df.groupby(["dataset", "num_classes", "n_qubits", "depth", "noise_p_dep", "shots", "readout_error"]).agg(
            n_rows=("checkpoint", "count"),
            exact_tv_mean=("exact_tv_mean", "mean"),
            exact_tv_std=("exact_tv_mean", "std"),
            finite_shot_tv_mean=("finite_shot_tv_mean", "mean"),
            finite_shot_tv_std=("finite_shot_tv_mean", "std"),
            certificate_upper_mean=("certificate_upper", "mean"),
        ).reset_index()
        grouped.to_csv(grouped_path, index=False)
        print(f"Saved {csv_path} and {grouped_path}", flush=True)


if __name__ == "__main__":
    main()
