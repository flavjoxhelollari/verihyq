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
from typing import Dict, List

import pandas as pd

from verihyq.certificates import reliability_bound, stability_bound
from verihyq.data import make_loaders
from verihyq.models import load_checkpoint_model
from verihyq.reliability import exact_reliability_tv, reliability_terms
from verihyq.utils import ensure_dir, get_device, load_yaml, pass_warn_fail, print_header, save_json
from verihyq.verification import select_boundary_anchors, verify_pure_stability


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def main() -> None:
    parser = argparse.ArgumentParser(description="2x2-style crossing experiment: independently vary stability sigma and reliability noise p.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only_dataset", type=str, default=None)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    vcfg = cfg["verification"]
    cross_cfg = cfg.get("crossing", {})
    if args.quick:
        cfg["seed_list"] = _as_list(cfg.get("seed_list", [0]))[:1]
        cfg["model"]["n_qubits_list"] = _as_list(cfg["model"].get("n_qubits_list", [2]))[:1]
        cfg["model"]["depth_list"] = _as_list(cfg["model"].get("depth_list", [1]))[:1]
        cross_cfg["parameter_drift_fracs"] = _as_list(cross_cfg.get("parameter_drift_fracs", [0.0, 0.01]))[:2]
        cross_cfg["noise_p_values"] = _as_list(cross_cfg.get("noise_p_values", [0.0, 0.02]))[:2]
        cross_cfg["n_anchors"] = min(int(cross_cfg.get("n_anchors", 8)), 8)
    if args.only_dataset:
        cfg["datasets"] = [d for d in cfg["datasets"] if d["name"] == args.only_dataset]

    out = Path(cfg.get("output_dir", "outputs"))
    csv_dir = ensure_dir(out / "csv")
    manifest_dir = ensure_dir(out / "manifests")
    device = get_device(cfg.get("device", "auto"))
    save_json({"config": cfg, "interpretation": "stability and reliability are varied independently"}, manifest_dir / "crossing_config_used.json")
    print_header(f"Stability/reliability crossing experiment on device={device}")

    rows: List[Dict] = []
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
                    anchors_x, _, _ = select_boundary_anchors(model, test_loader, device, int(cross_cfg.get("n_anchors", vcfg.get("n_anchors", 100))), int(vcfg.get("boundary_anchor_pool", 1000)))
                    constants = model.constants(noise_eta=1.0)
                    tau_stab_cert = float(cross_cfg.get("tau_stability_certificate", vcfg.get("tau_stability", 0.12)))
                    tau_rel_cert = float(cross_cfg.get("tau_reliability_certificate", vcfg.get("tau_reliability", 0.12)))
                    tau_stab_emp = float(cross_cfg.get("tau_stability_empirical", tau_stab_cert))
                    tau_rel_emp = float(cross_cfg.get("tau_reliability_empirical", tau_rel_cert))
                    for frac in _as_list(cross_cfg.get("parameter_drift_fracs", vcfg.get("parameter_drift_fracs", [0.0, 0.01]))):
                        t_stab = time.time()
                        stab_tv, _, drift_terms = verify_pure_stability(model, anchors_x, float(frac), seed=int(seed) + int(float(frac) * 1e6) + 99)
                        b_stab = stability_bound(constants, drift_terms)
                        for p_dep in _as_list(cross_cfg.get("noise_p_values", [0.0, 0.005, 0.02])):
                            rel_tv = exact_reliability_tv(model, anchors_x, float(cross_cfg.get("noise_p_ref", 0.0)), float(p_dep))
                            rel_terms = reliability_terms(model, float(cross_cfg.get("noise_p_ref", 0.0)), float(p_dep), int(cross_cfg.get("shots", vcfg.get("reliability_shots_default", 8192))), readout_error=float(cross_cfg.get("readout_error", 0.0)))
                            b_rel = reliability_bound(constants, rel_terms)
                            mean_stab = float(stab_tv.mean().item())
                            max_stab = float(stab_tv.max().item())
                            mean_rel = float(rel_tv.mean().item())
                            max_rel = float(rel_tv.max().item())
                            stab_cert_status = pass_warn_fail(b_stab, tau_stab_cert)
                            rel_cert_status = pass_warn_fail(b_rel, tau_rel_cert)
                            # Empirical status uses max anchor TV so a single violating anchor flips the cell.
                            stab_emp_status = pass_warn_fail(max_stab, tau_stab_emp)
                            rel_emp_status = pass_warn_fail(max_rel, tau_rel_emp)
                            row = {
                                "dataset": dcfg["name"], "seed": int(seed), "checkpoint": ckpt.name,
                                "n_qubits": int(q), "depth": int(depth), "num_classes": int(model.cfg.num_classes),
                                "parameter_drift_frac": float(frac), "noise_p_dep": float(p_dep),
                                "mean_stability_tv": mean_stab, "max_stability_tv": max_stab,
                                "mean_reliability_tv": mean_rel, "max_reliability_tv": max_rel,
                                "stability_bound": float(b_stab), "reliability_bound": float(b_rel),
                                "tau_stability_certificate": tau_stab_cert, "tau_reliability_certificate": tau_rel_cert,
                                "tau_stability_empirical": tau_stab_emp, "tau_reliability_empirical": tau_rel_emp,
                                "stability_status": stab_cert_status,
                                "reliability_status": rel_cert_status,
                                "logical_cell": f"S={stab_cert_status};R={rel_cert_status}",
                                "stability_empirical_status": stab_emp_status,
                                "reliability_empirical_status": rel_emp_status,
                                "empirical_logical_cell": f"S={stab_emp_status};R={rel_emp_status}",
                                "runtime_sec": time.time() - t_stab,
                            }
                            rows.append(row)
                            print(f"{dcfg['name']} seed={seed} sigma={frac} p={p_dep}: cert={row['logical_cell']} empirical={row['empirical_logical_cell']} stab_tv={row['mean_stability_tv']:.4f} rel_tv={row['mean_reliability_tv']:.4f}", flush=True)
                            pd.DataFrame(rows).to_csv(csv_dir / "stability_reliability_crossing.csv", index=False)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(csv_dir / "stability_reliability_crossing.csv", index=False)
        pivot = df.pivot_table(index=["dataset", "parameter_drift_frac"], columns="noise_p_dep", values="logical_cell", aggfunc="first")
        pivot.to_csv(csv_dir / "stability_reliability_crossing_pivot.csv")
        emp_pivot = df.pivot_table(index=["dataset", "parameter_drift_frac"], columns="noise_p_dep", values="empirical_logical_cell", aggfunc="first")
        emp_pivot.to_csv(csv_dir / "stability_reliability_crossing_empirical_pivot.csv")
        summary = []
        for dataset, g in df.groupby("dataset"):
            cells = sorted(set(g["empirical_logical_cell"].astype(str)))
            summary.append({
                "dataset": dataset,
                "observed_empirical_cells": ";".join(cells),
                "n_observed_empirical_cells": len(cells),
                "has_all_four_empirical_cells": len(cells) == 4,
            })
        pd.DataFrame(summary).to_csv(csv_dir / "stability_reliability_crossing_cell_summary.csv", index=False)
        print(f"Saved crossing outputs under {csv_dir}", flush=True)


if __name__ == "__main__":
    main()
