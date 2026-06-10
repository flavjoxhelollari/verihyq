from __future__ import annotations

import argparse
import os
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
import torch

from verihyq.data import make_loaders
from verihyq.models import load_checkpoint_model
from verihyq.qiskit_deploy import (
    build_verihyq_circuit,
    choose_backend,
    exact_label_probs_from_qiskit_statevector,
    label_probs_from_counts,
    run_aer_counts,
    run_sampler_v2_counts,
    save_qpy,
    service_from_env,
    transpile_to_backend,
    tv_np,
)
from verihyq.utils import ensure_dir, get_device, load_yaml, print_header, save_json
from verihyq.verification import select_boundary_anchors


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def main() -> None:
    parser = argparse.ArgumentParser(description="Qiskit/IBM reliability deployment audit for trained VeriHyQ checkpoints.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", choices=["aer_ideal", "hardware"], default="aer_ideal")
    parser.add_argument("--backend_name", type=str, default=None)
    parser.add_argument("--token_env", type=str, default="IBM_QUANTUM_TOKEN")
    parser.add_argument("--instance", type=str, default=None)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--max_anchors", type=int, default=3)
    parser.add_argument("--seed_transpiler", type=int, default=1234)
    parser.add_argument("--only_dataset", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.only_dataset:
        cfg["datasets"] = [d for d in cfg["datasets"] if d["name"] == args.only_dataset]
    cfg["seed_list"] = _as_list(cfg.get("seed_list", [0]))[:1]
    cfg["model"]["n_qubits_list"] = _as_list(cfg["model"].get("n_qubits_list", [2]))[:1]
    cfg["model"]["depth_list"] = _as_list(cfg["model"].get("depth_list", [1]))[:1]

    out = Path(cfg.get("output_dir", "outputs"))
    csv_dir = ensure_dir(out / "csv")
    qpy_dir = ensure_dir(out / "qiskit_qpy")
    manifest_dir = ensure_dir(out / "manifests")
    device = get_device(cfg.get("device", "auto"))
    print_header(f"Qiskit reliability mode={args.mode} device={device}")

    backend = None
    backend_name = None
    if args.mode == "hardware":
        service = service_from_env(token_env=args.token_env, instance=args.instance)
        # n_qubits is known after loading model; choose later if needed.
        min_q = int(_as_list(cfg["model"].get("n_qubits_list", [2]))[0])
        backend = choose_backend(service, backend_name=args.backend_name, min_qubits=min_q, simulator=False)
        backend_name = backend.name
        print(f"Using IBM backend: {backend_name}", flush=True)

    rows: List[Dict] = []
    for dcfg in cfg["datasets"]:
        for seed in cfg["seed_list"]:
            _, _, test_loader, _ = make_loaders(cfg, dcfg, int(seed))
            for q in _as_list(cfg["model"].get("n_qubits_list", [2])):
                for depth in _as_list(cfg["model"].get("depth_list", [1])):
                    ckpt = out / "checkpoints" / f"{dcfg['name']}_seed{seed}_q{q}_d{depth}.pt"
                    if not ckpt.exists():
                        print(f"SKIP missing checkpoint {ckpt}", flush=True)
                        continue
                    model, _ = load_checkpoint_model(str(ckpt), device)
                    if args.mode == "hardware" and backend is not None and getattr(backend, "num_qubits", model.cfg.n_qubits) < model.cfg.n_qubits:
                        raise RuntimeError(f"Backend {backend_name} has too few qubits for q={model.cfg.n_qubits}")
                    anchors_x, _, _ = select_boundary_anchors(model, test_loader, device, int(args.max_anchors), int(cfg.get("verification", {}).get("boundary_anchor_pool", 64)))
                    for i in range(anchors_x.shape[0]):
                        x_single = anchors_x[i].detach().cpu()
                        qc_alg = build_verihyq_circuit(model, x_single.to(device), measure=True)
                        qc_isa = transpile_to_backend(qc_alg, backend=backend, seed_transpiler=args.seed_transpiler) if backend is not None else qc_alg
                        save_qpy(qc_alg, qpy_dir / f"{ckpt.stem}_anchor{i:03d}_alg.qpy")
                        save_qpy(qc_isa, qpy_dir / f"{ckpt.stem}_anchor{i:03d}_isa.qpy")
                        p_alg = model.label_probs(x_single.unsqueeze(0).to(device)).detach().cpu().numpy()[0]
                        p_isa_exact = exact_label_probs_from_qiskit_statevector(model, qc_isa)
                        counts_isa = run_aer_counts(qc_isa, shots=args.shots)
                        p_isa_counts = label_probs_from_counts(model, counts_isa)
                        semantic_or_compile = tv_np(p_isa_exact, p_alg)
                        row: Dict = {
                            "dataset": dcfg["name"], "seed": int(seed), "checkpoint": ckpt.name,
                            "anchor_id": int(i), "mode": args.mode, "backend": backend_name or "Aer/Statevector",
                            "n_qubits": int(model.cfg.n_qubits), "depth": int(model.cfg.depth), "num_classes": int(model.cfg.num_classes),
                            "shots": int(args.shots), "seed_transpiler": int(args.seed_transpiler),
                            "circuit_depth_alg": int(qc_alg.depth()), "circuit_depth_isa": int(qc_isa.depth()),
                            "delta_semantic_equivalence": semantic_or_compile if backend is None else None,
                            "delta_compile_exact": semantic_or_compile if backend is not None else None,
                            "delta_isa_shot": tv_np(p_isa_counts, p_isa_exact),
                            "metric_interpretation": (
                                "aer_ideal/no backend: semantic equivalence between PyTorch and Qiskit; "
                                "hardware/backend: compile fidelity between transpiled ISA and algorithmic reference"
                            ),
                        }
                        if args.mode == "hardware":
                            counts_hw = run_sampler_v2_counts(qc_isa, backend=backend, shots=args.shots)
                            p_hw = label_probs_from_counts(model, counts_hw)
                            row["delta_hardware_vs_isa_exact"] = tv_np(p_hw, p_isa_exact)
                            row["delta_hw_to_alg_upper"] = row["delta_hardware_vs_isa_exact"] + float(row["delta_compile_exact"] or 0.0)
                        rows.append(row)
                        pd.DataFrame(rows).to_csv(csv_dir / "qiskit_reliability.csv", index=False)
                        print(row, flush=True)
    save_json({"mode": args.mode, "backend": backend_name, "shots": args.shots}, manifest_dir / "qiskit_reliability_manifest.json")
    if rows:
        pd.DataFrame(rows).to_csv(csv_dir / "qiskit_reliability.csv", index=False)
        print(f"Saved qiskit reliability outputs: {csv_dir / 'qiskit_reliability.csv'}", flush=True)


if __name__ == "__main__":
    main()
