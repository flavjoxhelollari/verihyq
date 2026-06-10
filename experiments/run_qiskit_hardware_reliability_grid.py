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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from verihyq.data import make_loaders
from verihyq.models import load_checkpoint_model
from verihyq.qiskit_deploy import (
    count_circuit_gates,
    extract_backend_calibration,
    hardware_certificate,
    hardware_reliability_budgets,
    build_verihyq_circuit,
    choose_backend,
    exact_label_probs_from_qiskit_statevector,
    label_probs_from_counts,
    run_sampler_v2_counts,
    service_from_env,
    transpile_to_backend,
)
from verihyq.utils import save_json, ensure_dir, get_device, load_yaml
from verihyq.verification import select_boundary_anchors


def tv(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(0.5 * np.abs(a - b).sum())


def first_list(x):
    if isinstance(x, (list, tuple)):
        return x[0]
    return x


def parse_int_list(s: str) -> List[int]:
    return [int(v.strip()) for v in str(s).split(",") if v.strip()]


def unwrap_loaded_model(obj):
    if isinstance(obj, (tuple, list)):
        return obj[0]
    return obj


def probs_to_margin(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    top = np.sort(p)[::-1]
    if len(top) < 2:
        return 0.0
    return float(top[0] - top[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ibm_pilot.yaml")
    parser.add_argument("--dataset", type=str, default="mnist38")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n_qubits", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max_anchors", type=int, default=8)
    parser.add_argument("--shots_list", type=str, default="128,256,512")
    parser.add_argument("--backend_name", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--tau_reliability", type=float, default=0.10,
                        help="tolerance for the hardware reliability certificate")
    parser.add_argument("--beta", type=float, default=1e-3,
                        help="failure budget of the Hoeffding shot bound")
    parser.add_argument("--gate_error_1q", type=float, default=None,
                        help="declared 1q gate error; default: backend calibration median")
    parser.add_argument("--gate_error_2q", type=float, default=None,
                        help="declared 2q gate error; default: backend calibration median")
    parser.add_argument("--readout_error", type=float, default=None,
                        help="declared per-qubit readout error; default: backend calibration mean")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = get_device(cfg.get("device", "cpu"))

    out = Path(cfg.get("output_dir", "/content/drive/MyDrive/verihyq_runs/main_outputs"))
    csv_dir = ensure_dir(out / "csv")
    qpy_dir = ensure_dir(out / "qiskit_qpy")

    datasets = cfg.get("datasets", [])
    dcfg = next((d for d in datasets if d["name"] == args.dataset), None)
    if dcfg is None:
        raise ValueError(f"Dataset {args.dataset} not found in config. Available: {[d['name'] for d in datasets]}")

    dataset = dcfg["name"]
    seed = int(args.seed)
    n_qubits = int(args.n_qubits or first_list(cfg["model"]["n_qubits_list"]))
    depth = int(args.depth or first_list(cfg["model"]["depth_list"]))
    shots_list = parse_int_list(args.shots_list)

    ckpt = out / "checkpoints" / f"{dataset}_seed{seed}_q{n_qubits}_d{depth}.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

    output_csv = csv_dir / "qiskit_hardware_reliability_grid.csv"
    if args.overwrite and output_csv.exists():
        output_csv.unlink()

    print("=" * 100, flush=True)
    print("IBM HARDWARE RELIABILITY GRID", flush=True)
    print("=" * 100, flush=True)
    print(f"dataset={dataset} seed={seed} q={n_qubits} depth={depth}", flush=True)
    print(f"checkpoint={ckpt}", flush=True)
    print(f"anchors={args.max_anchors} shots_list={shots_list}", flush=True)

    loaded = load_checkpoint_model(ckpt, device=device)
    model = unwrap_loaded_model(loaded)
    if not hasattr(model, "eval"):
        raise TypeError(f"Could not unwrap model. Loaded object type: {type(loaded)}")
    model.eval()

    _, _, test_loader, _ = make_loaders(cfg, dcfg, seed)

    anchors = select_boundary_anchors(
        model,
        test_loader,
        device=device,
        n_anchors=max(int(args.max_anchors), 1),
        pool_size=int(cfg.get("verification", {}).get("boundary_anchor_pool", 512)),
    )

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

    service = service_from_env()
    backend = choose_backend(
        service,
        backend_name=args.backend_name,
        min_qubits=n_qubits,
        simulator=False,
    )
    print(f"Using IBM backend: {backend.name}", flush=True)

    calib = extract_backend_calibration(backend)
    ge1 = args.gate_error_1q if args.gate_error_1q is not None else calib.get("gate_error_1q", float("nan"))
    ge2 = args.gate_error_2q if args.gate_error_2q is not None else calib.get("gate_error_2q", float("nan"))
    roe = args.readout_error if args.readout_error is not None else calib.get("readout_error_mean", float("nan"))
    have_envelope = all(v == v for v in (ge1, ge2, roe))  # NaN check
    if not have_envelope:
        print("WARNING: calibration envelope incomplete; pass --gate_error_1q/--gate_error_2q/--readout_error "
              "to emit hardware certificates. Continuing with measurements only.", flush=True)
    else:
        print(f"calibration envelope: e1={ge1:.2e} e2={ge2:.2e} readout={roe:.2e}", flush=True)

    # Build logical circuits once per anchor.
    anchor_payloads = []
    for i in range(x.shape[0]):
        x_single = x[i].detach()

        with torch.no_grad():
            p_torch = torch.softmax(model(x_single.unsqueeze(0))[0], dim=-1).detach().cpu().numpy()

        qc_logical = build_verihyq_circuit(model, x_single)

        try:
            p_qiskit_logical = exact_label_probs_from_qiskit_statevector(model, qc_logical)
            delta_semantic_equivalence = tv(p_torch, p_qiskit_logical)
        except Exception as e:
            print(f"Logical statevector failed for anchor {i}: {repr(e)}", flush=True)
            p_qiskit_logical = p_torch
            delta_semantic_equivalence = float("nan")

        qc_isa = transpile_to_backend(qc_logical, backend)

        qpy_path = qpy_dir / f"grid_{dataset}_seed{seed}_q{n_qubits}_d{depth}_anchor{i}_{backend.name}.qpy"
        try:
            import qiskit.qpy
            with open(qpy_path, "wb") as f:
                qiskit.qpy.dump(qc_isa, f)
        except Exception as e:
            print(f"QPY save failed for anchor {i}: {repr(e)}", flush=True)

        gate_counts = count_circuit_gates(qc_isa)
        anchor_payloads.append(
            {
                "anchor_index": i,
                "gate_counts": gate_counts,
                "x": x_single,
                "p_torch": p_torch,
                "p_qiskit_logical": np.asarray(p_qiskit_logical, dtype=float),
                "delta_semantic_equivalence": delta_semantic_equivalence,
                "qc_isa": qc_isa,
                "qpy_path": str(qpy_path),
                "reference_margin": probs_to_margin(p_qiskit_logical),
                "reference_pred": int(np.argmax(p_qiskit_logical)),
            }
        )

    rows: List[Dict[str, Any]] = []

    for shots in shots_list:
        print("=" * 100, flush=True)
        print(f"Running hardware jobs at shots={shots}", flush=True)
        print("=" * 100, flush=True)

        for payload in anchor_payloads:
            i = payload["anchor_index"]
            print("-" * 100, flush=True)
            print(f"anchor {i+1}/{len(anchor_payloads)} shots={shots}", flush=True)

            start = time.time()
            counts = run_sampler_v2_counts(payload["qc_isa"], backend, shots=int(shots))
            elapsed = time.time() - start

            p_hw = label_probs_from_counts(model, counts)
            p_alg = payload["p_qiskit_logical"]

            delta_hw_alg = tv(p_hw, p_alg)
            delta_hw_torch = tv(p_hw, payload["p_torch"])

            hw_pred = int(np.argmax(p_hw))
            agreement = int(hw_pred == payload["reference_pred"])

            cert_bound = float("nan")
            cert_status = "NO_ENVELOPE"
            cert_confidence = float("nan")
            cert_dominant = ""
            cert_kernel = ""
            if have_envelope:
                budgets = hardware_reliability_budgets(
                    model, shots=int(shots),
                    n_1q_gates=payload["gate_counts"]["n_1q_gates"],
                    n_2q_gates=payload["gate_counts"]["n_2q_gates"],
                    gate_error_1q=float(ge1), gate_error_2q=float(ge2),
                    readout_error_per_qubit=float(roe), beta=float(args.beta),
                )
                cert = hardware_certificate(
                    model, dataset, seed, ckpt.name, i,
                    tolerance=float(args.tau_reliability), budgets=budgets,
                    empirical_tv=float(delta_hw_alg), backend_name=str(backend.name),
                )
                cert_dir = ensure_dir(out / "certificates_hardware" / dataset / f"seed{seed}" / f"q{n_qubits}_d{depth}")
                save_json(cert, cert_dir / f"anchor{i:04d}_shots{int(shots)}_{backend.name}_reliability.json")
                cert_bound = float(cert["bound"])
                cert_status = str(cert["status"])
                cert_confidence = float(cert["confidence"])
                cert_dominant = str(cert["dominant_term"])
                cert_kernel = str(cert["kernel_verdict"])

            row = {
                "mode": "hardware_grid",
                "dataset": dataset,
                "seed": seed,
                "n_qubits": n_qubits,
                "depth": depth,
                "anchor_index": i,
                "backend": backend.name,
                "shots": int(shots),
                "delta_semantic_equivalence": payload["delta_semantic_equivalence"],
                "delta_compile_exact": float("nan"),
                "delta_hardware_vs_isa_exact": float("nan"),
                "delta_hardware_vs_torch_reference": delta_hw_torch,
                "delta_hardware_vs_logical_qiskit_reference": delta_hw_alg,
                "delta_hw_to_alg_direct": delta_hw_alg,
                "delta_hw_to_alg_upper": cert_bound,
                "hardware_certificate_bound": cert_bound,
                "hardware_certificate_status": cert_status,
                "hardware_certificate_confidence": cert_confidence,
                "hardware_certificate_dominant_term": cert_dominant,
                "hardware_certificate_kernel": cert_kernel,
                "tau_reliability": float(args.tau_reliability),
                "reference_margin": payload["reference_margin"],
                "reference_pred": payload["reference_pred"],
                "hardware_pred": hw_pred,
                "prediction_agreement": agreement,
                "hardware_elapsed_seconds": elapsed,
                "qpy_path": payload["qpy_path"],
                "counts_json": json.dumps({str(k): int(v) for k, v in counts.items()}),
                "p_torch_json": json.dumps([float(v) for v in payload["p_torch"]]),
                "p_qiskit_logical_json": json.dumps([float(v) for v in p_alg]),
                "p_hardware_json": json.dumps([float(v) for v in p_hw]),
                "note": (
                    "Hardware reliability grid compares real hardware counts directly "
                    "against the small logical Qiskit algorithmic reference. The full "
                    "backend-width ISA circuit is not statevector-simulated."
                ),
            }
            rows.append(row)

            # Incremental save after every job.
            df_new = pd.DataFrame(rows)
            if args.append and output_csv.exists():
                df_old = pd.read_csv(output_csv)
                df_out = pd.concat([df_old, df_new], ignore_index=True)
            else:
                df_out = df_new
            df_out.to_csv(output_csv, index=False)

            print(
                f"TV(hw, alg)={delta_hw_alg:.6f} "
                f"margin={payload['reference_margin']:.6f} "
                f"agree={agreement} elapsed={elapsed:.2f}s",
                flush=True,
            )

    df = pd.read_csv(output_csv)
    print("=" * 100, flush=True)
    print(f"Wrote {output_csv}", flush=True)
    print("=" * 100, flush=True)

    summary = (
        df[df["mode"] == "hardware_grid"]
        .groupby(["backend", "dataset", "n_qubits", "depth", "shots"])
        .agg(
            n=("delta_hw_to_alg_direct", "count"),
            tv_mean=("delta_hw_to_alg_direct", "mean"),
            tv_std=("delta_hw_to_alg_direct", "std"),
            tv_min=("delta_hw_to_alg_direct", "min"),
            tv_max=("delta_hw_to_alg_direct", "max"),
            semantic_mean=("delta_semantic_equivalence", "mean"),
            agreement_rate=("prediction_agreement", "mean"),
            elapsed_total=("hardware_elapsed_seconds", "sum"),
        )
        .reset_index()
    )
    summary_csv = csv_dir / "qiskit_hardware_reliability_grid_summary.csv"
    summary.to_csv(summary_csv, index=False)
    print(summary.to_string(index=False), flush=True)
    print(f"Wrote {summary_csv}", flush=True)


if __name__ == "__main__":
    main()
