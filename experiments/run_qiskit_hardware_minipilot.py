from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

# Make package imports robust when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from verihyq.data import make_loaders
from verihyq.models import load_checkpoint_model
from verihyq.qiskit_deploy import (
    build_verihyq_circuit,
    choose_backend,
    exact_label_probs_from_qiskit_statevector,
    label_probs_from_counts,
    run_sampler_v2_counts,
    service_from_env,
    transpile_to_backend,
)
from verihyq.utils import ensure_dir, get_device, load_yaml
from verihyq.verification import select_boundary_anchors


def tv(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(0.5 * np.abs(a - b).sum())


def first_list(x):
    if isinstance(x, (list, tuple)):
        return x[0]
    return x


def softmax_np(logits: torch.Tensor) -> np.ndarray:
    return torch.softmax(logits.detach().cpu(), dim=-1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ibm_pilot.yaml")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_qubits", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--max_anchors", type=int, default=1)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--backend_name", type=str, default=None)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = get_device(cfg.get("device", "cpu"))

    out = Path(cfg.get("output_dir", "/content/drive/MyDrive/verihyq_runs/main_outputs"))
    csv_dir = ensure_dir(out / "csv")
    qpy_dir = ensure_dir(out / "qiskit_qpy")

    datasets = cfg.get("datasets", [])
    if args.dataset is not None:
        dcfg = next(d for d in datasets if d["name"] == args.dataset)
    else:
        dcfg = datasets[0]

    dataset = dcfg["name"]
    seed = int(args.seed)
    n_qubits = int(args.n_qubits or first_list(cfg["model"]["n_qubits_list"]))
    depth = int(args.depth or first_list(cfg["model"]["depth_list"]))

    ckpt = out / "checkpoints" / f"{dataset}_seed{seed}_q{n_qubits}_d{depth}.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

    print("=" * 100, flush=True)
    print("SAFE IBM HARDWARE MINI-PILOT", flush=True)
    print("=" * 100, flush=True)
    print(f"dataset={dataset} seed={seed} q={n_qubits} depth={depth}", flush=True)
    print(f"checkpoint={ckpt}", flush=True)
    print(f"shots={args.shots} max_anchors={args.max_anchors}", flush=True)

    loaded_model = load_checkpoint_model(ckpt, device=device)

    # Existing VeriHyQ loader may return either:
    #   model
    # or
    #   (model, metadata/checkpoint_dict)
    if isinstance(loaded_model, (tuple, list)):
        model = loaded_model[0]
    else:
        model = loaded_model

    if not hasattr(model, "eval"):
        raise TypeError(
            f"load_checkpoint_model returned unsupported object of type {type(loaded_model)}; "
            f"unwrapped model has type {type(model)}"
        )

    model.eval()

    _, _, test_loader, _ = make_loaders(cfg, dcfg, seed)

    anchors = select_boundary_anchors(
        model,
        test_loader,
        device=device,
        n_anchors=max(int(args.max_anchors), 1),
        pool_size=int(cfg.get("verification", {}).get("boundary_anchor_pool", 512)),
    )

    # Handle either tensor return or dict-style split return.
    if isinstance(anchors, dict):
        x = anchors.get("evaluation", None)
        if isinstance(x, (tuple, list)):
            x = x[0]
        if isinstance(x, dict):
            x = x["x"]
    elif isinstance(anchors, (tuple, list)):
        x = anchors[0]
    else:
        x = anchors

    x = x[: int(args.max_anchors)].to(device)

    print(f"selected anchors: {tuple(x.shape)}", flush=True)

    # IBM service/backend.
    service = service_from_env()
    backend = choose_backend(
        service,
        backend_name=args.backend_name,
        min_qubits=n_qubits,
        simulator=False,
    )
    print(f"Using IBM backend: {backend.name}", flush=True)

    rows: List[Dict[str, Any]] = []

    for i in range(x.shape[0]):
        x_single = x[i].detach()

        print("-" * 100, flush=True)
        print(f"anchor {i+1}/{x.shape[0]}", flush=True)

        # PyTorch reference.
        with torch.no_grad():
            p_torch = softmax_np(model(x_single.unsqueeze(0))[0])

        # Small logical Qiskit reference. This is safe because it is only n_qubits.
        qc_logical = build_verihyq_circuit(model, x_single)

        try:
            p_qiskit_logical = exact_label_probs_from_qiskit_statevector(model, qc_logical)
            delta_semantic_equivalence = tv(p_torch, p_qiskit_logical)
        except Exception as e:
            print(f"Logical Qiskit statevector failed: {repr(e)}", flush=True)
            p_qiskit_logical = p_torch
            delta_semantic_equivalence = float("nan")

        # Hardware transpilation. Do NOT statevector-simulate this circuit.
        qc_isa = transpile_to_backend(qc_logical, backend)

        qpy_path = qpy_dir / f"hardware_{dataset}_seed{seed}_q{n_qubits}_d{depth}_anchor{i}_{backend.name}.qpy"
        try:
            import qiskit.qpy

            with open(qpy_path, "wb") as f:
                qiskit.qpy.dump(qc_isa, f)
        except Exception as e:
            print(f"QPY save failed: {repr(e)}", flush=True)

        start = time.time()
        counts = run_sampler_v2_counts(qc_isa, backend, shots=int(args.shots))
        elapsed = time.time() - start

        print(f"hardware counts keys example: {list(counts)[:5]}", flush=True)
        print(f"hardware elapsed seconds: {elapsed:.2f}", flush=True)

        p_hw = label_probs_from_counts(model, counts)

        # Direct empirical hardware-to-algorithmic reliability.
        delta_hw_to_torch = tv(p_hw, p_torch)
        delta_hw_to_qiskit_logical = tv(p_hw, p_qiskit_logical)

        row = {
            "mode": "hardware_minipilot",
            "dataset": dataset,
            "seed": seed,
            "n_qubits": n_qubits,
            "depth": depth,
            "anchor_index": i,
            "backend": backend.name,
            "shots": int(args.shots),
            "delta_semantic_equivalence": delta_semantic_equivalence,
            "delta_compile_exact": float("nan"),
            "delta_hardware_vs_isa_exact": float("nan"),
            "delta_hardware_vs_torch_reference": delta_hw_to_torch,
            "delta_hardware_vs_logical_qiskit_reference": delta_hw_to_qiskit_logical,
            "delta_hw_to_alg_direct": delta_hw_to_qiskit_logical,
            "delta_hw_to_alg_upper": float("nan"),
            "hardware_elapsed_seconds": elapsed,
            "qpy_path": str(qpy_path),
            "counts_json": json.dumps({str(k): int(v) for k, v in counts.items()}),
            "p_torch_json": json.dumps([float(v) for v in p_torch]),
            "p_qiskit_logical_json": json.dumps([float(v) for v in p_qiskit_logical]),
            "p_hardware_json": json.dumps([float(v) for v in p_hw]),
            "note": (
                "Hardware pilot compares hardware counts directly to the small logical "
                "algorithmic reference. The transpiled hardware circuit is not "
                "statevector-simulated because backend physical width is too large."
            ),
        }

        rows.append(row)

        print(
            f"delta_hw_to_logical_qiskit={delta_hw_to_qiskit_logical:.6f} "
            f"delta_semantic_equivalence={delta_semantic_equivalence:.6g}",
            flush=True,
        )

    output_csv = csv_dir / "qiskit_hardware_minipilot.csv"
    df = pd.DataFrame(rows)

    if args.append and output_csv.exists():
        old = pd.read_csv(output_csv)
        df = pd.concat([old, df], ignore_index=True)

    df.to_csv(output_csv, index=False)
    print("=" * 100, flush=True)
    print(f"Wrote {output_csv}", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
