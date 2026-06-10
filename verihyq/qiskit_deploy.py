from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .attacks import tv_torch
from .utils import ensure_dir, save_json


def require_qiskit() -> None:
    try:
        import qiskit  # noqa: F401
    except Exception as e:
        raise ImportError("Qiskit is not installed. Run: pip install -U qiskit qiskit-aer qiskit-ibm-runtime") from e


def build_verihyq_circuit(model, x_single: torch.Tensor, measure: bool = True):
    """Build a Qiskit circuit equivalent to the Torch PQC head for one input x."""
    require_qiskit()
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    model.eval()
    device = next(model.parameters()).device
    x_single = x_single.detach().to(device)
    if x_single.dim() == 0:
        raise ValueError("x_single must be one example tensor, not a scalar")
    if x_single.dim() > 1 and x_single.shape[0] == 1:
        x_single = x_single.squeeze(0)
    with torch.no_grad():
        angles = model.feature(x_single.unsqueeze(0)).detach().cpu().numpy()[0]
        weights = model.pqc.weights.detach().cpu().numpy()
    n = int(model.cfg.n_qubits)
    q = QuantumRegister(n, "q")
    c = ClassicalRegister(n, "meas")
    qc = QuantumCircuit(q, c, name="verihyq_head")
    for w in range(n):
        qc.ry(float(angles[w]), q[w])
    for layer in range(int(model.cfg.depth)):
        for w in range(n):
            qc.ry(float(weights[layer, w, 0]), q[w])
            qc.rz(float(weights[layer, w, 1]), q[w])
            qc.ry(float(weights[layer, w, 2]), q[w])
        if n > 1:
            for w in range(n - 1):
                qc.cx(q[w], q[w + 1])
            qc.cx(q[n - 1], q[0])
    if measure:
        for w in range(n):
            qc.measure(q[w], c[w])
    qc.metadata = {"n_qubits": n, "depth_layers": int(model.cfg.depth), "source": "VeriHyQ"}
    return qc


def save_qpy(circuits, path: str | os.PathLike) -> None:
    require_qiskit()
    from qiskit import qpy

    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "wb") as fd:
        qpy.dump(circuits, fd)


def load_qpy(path: str | os.PathLike):
    require_qiskit()
    from qiskit import qpy

    with open(path, "rb") as fd:
        return qpy.load(fd)


def transpile_to_backend(qc, backend=None, optimization_level: int = 2, seed_transpiler: int = 1234):
    require_qiskit()
    from qiskit.transpiler import generate_preset_pass_manager

    pm = generate_preset_pass_manager(optimization_level=int(optimization_level), backend=backend, seed_transpiler=int(seed_transpiler))
    return pm.run(qc)


def counts_to_z_expectations(counts: Dict[str, int], n_qubits: int) -> np.ndarray:
    total = float(sum(int(v) for v in counts.values()))
    if total <= 0:
        raise ValueError("Counts dictionary is empty.")
    z = np.zeros(int(n_qubits), dtype=np.float64)
    for bitstr, cnt in counts.items():
        bits = str(bitstr).replace(" ", "")
        # Qiskit count strings are classical-bit order with the highest classical bit on the left.
        rev = bits[::-1]
        for q in range(int(n_qubits)):
            bit = rev[q] if q < len(rev) else "0"
            z[q] += (1.0 if bit == "0" else -1.0) * int(cnt)
    return z / total


def label_probs_from_z(model, z: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    zt = torch.tensor(z, dtype=torch.float32, device=device).reshape(1, -1)
    with torch.no_grad():
        probs = F.softmax(model.readout(zt), dim=1).detach().cpu().numpy()[0]
    return probs


def label_probs_from_counts(model, counts: Dict[str, int]) -> np.ndarray:
    return label_probs_from_z(model, counts_to_z_expectations(counts, model.cfg.n_qubits))


def exact_label_probs_from_qiskit_statevector(model, qc_no_or_with_measure) -> np.ndarray:
    require_qiskit()
    from qiskit.quantum_info import Statevector

    qc = qc_no_or_with_measure.remove_final_measurements(inplace=False)
    sv = Statevector.from_instruction(qc)
    probs_dict = sv.probabilities_dict()
    # Convert exact probabilities to expected Z values.
    n = int(model.cfg.n_qubits)
    z = np.zeros(n, dtype=np.float64)
    for bitstr, prob in probs_dict.items():
        rev = bitstr[::-1]
        for q in range(n):
            z[q] += (1.0 if rev[q] == "0" else -1.0) * float(prob)
    return label_probs_from_z(model, z)


def run_aer_counts(qc, shots: int = 4096, backend=None) -> Dict[str, int]:
    require_qiskit()
    try:
        from qiskit_aer import AerSimulator
    except Exception as e:
        raise ImportError("qiskit-aer is not installed. Run: pip install -U qiskit-aer") from e

    sim = backend if backend is not None else AerSimulator()
    result = sim.run(qc, shots=int(shots)).result()
    return dict(result.get_counts(0))


def service_from_env(token_env: str = "IBM_QUANTUM_TOKEN", instance: str | None = None):
    require_qiskit()
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = os.environ.get(token_env)
    if not token:
        raise RuntimeError(
            f"Environment variable {token_env} is not set. "
            f"In Colab, set os.environ['{token_env}'] safely with getpass()."
        )

    # Current IBM Quantum Platform authentication:
    # token = IBM Cloud API key; instance = CRN or service instance name.
    instance = (
        instance
        or os.environ.get("IBM_QUANTUM_INSTANCE")
        or os.environ.get("QISKIT_IBM_INSTANCE")
    )

    kwargs: Dict[str, Any] = {
        "channel": "ibm_quantum_platform",
        "token": token,
    }
    if instance:
        kwargs["instance"] = instance

    return QiskitRuntimeService(**kwargs)


def choose_backend(service, backend_name: str | None = None, min_qubits: int = 2, simulator: bool = False):
    if backend_name:
        return service.backend(backend_name)

    candidates = service.backends(
        simulator=simulator,
        operational=True,
        min_num_qubits=int(min_qubits),
    )
    if not candidates:
        raise RuntimeError(
            f"No IBM Quantum backend matched simulator={simulator}, "
            f"operational=True, min_num_qubits={min_qubits}."
        )

    try:
        # Newer qiskit-ibm-runtime least_busy takes filters/kwargs, not a candidate list.
        return service.least_busy(
            simulator=simulator,
            operational=True,
            min_num_qubits=int(min_qubits),
        )
    except Exception as e:
        print(f"least_busy() failed; falling back to sorted backend list. Reason: {e}", flush=True)

    def pending_jobs(backend):
        try:
            return int(backend.status().pending_jobs)
        except Exception:
            return 10**9

    return sorted(candidates, key=pending_jobs)[0]


def _extract_sampler_v2_counts(pub_result) -> Dict[str, int]:
    data = pub_result.data
    for name in ["meas", "c"]:
        if hasattr(data, name):
            obj = getattr(data, name)
            if hasattr(obj, "get_counts"):
                return dict(obj.get_counts())
    for name in dir(data):
        if name.startswith("_"):
            continue
        obj = getattr(data, name)
        if hasattr(obj, "get_counts"):
            return dict(obj.get_counts())
    raise RuntimeError("Could not extract counts from SamplerV2 result. Inspect result[0].data in your environment.")


def run_sampler_v2_counts(qc, backend, shots: int = 4096) -> Dict[str, int]:
    require_qiskit()
    from qiskit_ibm_runtime import SamplerV2 as Sampler

    sampler = Sampler(mode=backend)
    job = sampler.run([qc], shots=int(shots))
    result = job.result()
    return _extract_sampler_v2_counts(result[0])


def tv_np(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def one_anchor_qiskit_reliability(model, x_single: torch.Tensor, backend=None, shots: int = 4096, seed_transpiler: int = 1234, run_hardware: bool = False) -> Dict[str, Any]:
    qc_alg = build_verihyq_circuit(model, x_single, measure=True)
    qc_isa = transpile_to_backend(qc_alg, backend=backend, seed_transpiler=seed_transpiler) if backend is not None else qc_alg
    p_alg = model.label_probs(x_single.unsqueeze(0).to(next(model.parameters()).device)).detach().cpu().numpy()[0]
    p_isa_exact = exact_label_probs_from_qiskit_statevector(model, qc_isa)
    counts_ideal = run_aer_counts(qc_isa, shots=shots)
    p_isa_counts = label_probs_from_counts(model, counts_ideal)
    semantic_delta = tv_np(p_isa_exact, p_alg)
    out: Dict[str, Any] = {
        "p_alg": p_alg,
        "p_isa_exact": p_isa_exact,
        "p_isa_counts": p_isa_counts,
        "delta_semantic_equivalence": semantic_delta if backend is None else None,
        "delta_compile_exact": semantic_delta if backend is not None else None,
        "delta_isa_shot": tv_np(p_isa_counts, p_isa_exact),
        "metric_interpretation": (
            "backend=None: delta_semantic_equivalence validates PyTorch-to-Qiskit circuit translation; "
            "backend provided: delta_compile_exact is ISA-vs-algorithmic compile fidelity"
        ),
        "shots": int(shots),
        "circuit_depth": int(qc_alg.depth()),
        "isa_depth": int(qc_isa.depth()),
        "circuit_size": int(qc_alg.size()),
        "isa_size": int(qc_isa.size()),
    }
    if run_hardware:
        if backend is None:
            raise ValueError("backend is required for hardware execution")
        counts_hw = run_sampler_v2_counts(qc_isa, backend=backend, shots=shots)
        p_hw = label_probs_from_counts(model, counts_hw)
        compile_delta = tv_np(p_isa_exact, p_alg)
        out.update({
            "p_hw": p_hw,
            "delta_hardware_vs_isa_exact": tv_np(p_hw, p_isa_exact),
            "delta_compile_exact": compile_delta,
            "delta_hw_to_alg_upper": tv_np(p_hw, p_isa_exact) + compile_delta,
        })
    return out


# ---------------------------------------------------------------------------
# Calibration-derived reliability budgets and hardware certificates (v2)
# ---------------------------------------------------------------------------

def _median(vals):
    vals = sorted(v for v in vals if v is not None and v == v)
    if not vals:
        return None
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def extract_backend_calibration(backend, physical_qubits=None) -> Dict[str, float]:
    """Best-effort extraction of median 1q/2q gate errors and per-qubit
    readout errors from a Qiskit backend Target. Returns NaNs when a field
    is unavailable; callers must then supply declared envelopes."""
    require_qiskit()
    import math as _math

    out = {"gate_error_1q": float("nan"), "gate_error_2q": float("nan"), "readout_error_mean": float("nan")}
    try:
        target = backend.target
        e1, e2, ro = [], [], []
        for name, qargs_map in target.items():
            if qargs_map is None:
                continue
            for qargs, props in qargs_map.items():
                if props is None or getattr(props, "error", None) is None:
                    continue
                err = float(props.error)
                if name in ("measure",):
                    ro.append(err)
                elif qargs is not None and len(qargs) == 1:
                    e1.append(err)
                elif qargs is not None and len(qargs) == 2:
                    e2.append(err)
        for key, vals in (("gate_error_1q", e1), ("gate_error_2q", e2), ("readout_error_mean", ro)):
            med = _median(vals)
            if med is not None and not _math.isnan(med):
                out[key] = float(med)
    except Exception:
        pass
    return out


def count_circuit_gates(qc) -> Dict[str, int]:
    """Count 1q/2q gate applications in a (transpiled) circuit, excluding
    measurements and barriers."""
    n1 = n2 = 0
    for inst in qc.data:
        name = inst.operation.name
        if name in ("measure", "barrier", "delay", "reset"):
            continue
        nq = len(inst.qubits)
        if nq == 1:
            n1 += 1
        elif nq == 2:
            n2 += 1
    return {"n_1q_gates": int(n1), "n_2q_gates": int(n2)}


def hardware_reliability_budgets(
    model,
    shots: int,
    n_1q_gates: int,
    n_2q_gates: int,
    gate_error_1q: float,
    gate_error_2q: float,
    readout_error_per_qubit: float,
    beta: float = 1e-3,
) -> Dict[str, float]:
    """Tier-tagged reliability budgets for a hardware execution, derived
    from a declared calibration envelope (model-based, deployment-specific):

      delta_noise   (trace tier): 1 - prod(1 - e_g) over all gates; the
                    accumulated-error envelope of the declared per-gate
                    error model. Conservatively also <= sum of gate errors.
      delta_mr_tv   (tv tier): 1 - (1 - eps_ro)^m, the probability that any
                    qubit's readout flips under the independent-flip model.
      delta_z_shot  (feature tier): Hoeffding high-probability l2 bound on
                    the finite-shot z estimation error (confidence 1-beta).

    These budgets define the *declared* deployment model P_dep; the
    resulting certificate is conditional on that model, exactly as the
    paper's Delta_noise / Delta_mr table specifies.
    """
    import math as _math

    from .bounds import hoeffding_z_shot_l2

    m = int(model.cfg.n_qubits)
    log_fid = n_1q_gates * _math.log1p(-min(max(gate_error_1q, 0.0), 0.999999)) \
        + n_2q_gates * _math.log1p(-min(max(gate_error_2q, 0.0), 0.999999))
    delta_noise = 1.0 - _math.exp(log_fid)
    delta_mr_tv = 1.0 - (1.0 - min(max(readout_error_per_qubit, 0.0), 1.0)) ** m
    delta_z_shot = hoeffding_z_shot_l2(m, int(shots), beta=float(beta)) if shots > 0 else 0.0
    return {
        "delta_cl": 0.0,
        "delta_enc": 0.0,
        "delta_noise": float(min(1.0, delta_noise)),
        "delta_z_shot": float(delta_z_shot),
        "delta_mr_tv": float(delta_mr_tv),
        "delta_mr": float(delta_mr_tv),
        "eta_rel": 1.0,
        "confidence": 1.0 - float(beta),
        "beta": float(beta),
        "n_1q_gates": int(n_1q_gates),
        "n_2q_gates": int(n_2q_gates),
        "gate_error_1q": float(gate_error_1q),
        "gate_error_2q": float(gate_error_2q),
        "readout_error_per_qubit": float(readout_error_per_qubit),
        "interpretation": "hardware reliability budgets from declared calibration envelope (model-based)",
    }


def hardware_certificate(model, dataset: str, seed: int, checkpoint: str, anchor_id: int,
                         tolerance: float, budgets: Dict[str, float], empirical_tv: float | None,
                         backend_name: str = "unknown") -> Dict[str, Any]:
    """Build the v2 reliability certificate for one hardware execution."""
    from .certificates import make_certificate

    constants = model.constants(noise_eta=1.0)
    cert = make_certificate(
        dataset=dataset, seed=seed, checkpoint=checkpoint,
        n_qubits=model.cfg.n_qubits, depth=model.cfg.depth, anchor_id=anchor_id,
        radius_l2=0.0, kind="reliability", tolerance=tolerance,
        empirical_tv=empirical_tv, constants=constants, terms=budgets,
        scope=f"hardware:{backend_name}",
    ).to_dict()
    from .kernel_check import check_certificate

    kv = check_certificate(cert)
    cert["kernel_verdict"] = kv.verdict
    cert["kernel_failures"] = kv.failures
    return cert
