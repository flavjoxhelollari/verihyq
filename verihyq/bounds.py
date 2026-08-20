"""Central analytic bounds for VeriHyQ certificates.

Every numeric constant used by the checker is defined here exactly once,
with its lemma-level justification, scope, and mode. The bound composer
(`compose_chain`) walks an explicit tiered derivation that mirrors the
paper's proof rules, and emits a machine-checkable proof trace that the
separate Python arithmetic re-checker (`verihyq.kernel_check`) can verify.

Tiers (matching the paper's three assertion tiers plus the implementation
feature tier):

    angle    : Euclidean l2 distance between encoder angle vectors
    trace    : trace distance between density operators
    feature  : Euclidean l2 distance between Z-expectation feature vectors
    tv       : total variation distance between label distributions

Sound derivation chain for the implemented expectation-feature pipeline:

    r --R-CLip(L_feature)--> angle
      --R-Enc(L_encoder)---> trace
      --R-Noise(eta)-------> trace
      --R-ZExpExtract(C_meas = 2*sqrt(m))--> feature
      --R-LinearSoftmaxRead(C_readout)----> tv

R-ZExpExtract is the lemma the implementation needs and the paper draft
omitted: for Z_i Pauli observables, |Tr(Z_i(rho-sigma))| <= ||Z_i||_inf *
||rho-sigma||_1 = 2*D_tr, hence ||z(rho)-z(sigma)||_2 <= 2*sqrt(m)*D_tr
(also <= sqrt(m)*2*D_tr via ||sum v_i Z_i||_inf <= sqrt(m) for ||v||_2=1;
both give the same constant).

Constant modes:
    encoder  'legacy_sqrtd'    : L_enc = |alpha| * sqrt(d) / 2  (telescoping + l1->l2)
             'pure_state_tight': L_enc = |alpha| / 2            (valid when rho_0 is a
                                  pure product state, e.g. |0...0>; fidelity argument
                                  1 - prod cos^2 <= sum sin^2 <= (alpha/2)^2 ||ds||_2^2)
    softmax  'legacy'          : sqrt(K)/2  (softmax 1-Lipschitz l1->l1)
             'tight'           : sqrt(K)/4  (softmax Jacobian satisfies
                                  ||J||_{1->1} = max_j 2*s_j(1-s_j) <= 1/2)

Numerical note: for the angle encoder with d = m qubits, the corrected
sound chain in tight mode,

    (sqrt(K)/4 * L_read) * 2*sqrt(m) * eta * (|alpha|/2) * L_f * r,

equals the legacy paper chain (sqrt(K)/2 * L_read) * eta *
(|alpha|*sqrt(m)/2) * L_f * r exactly: the two factor-of-2 tightenings
cancel the missing 2*sqrt(m). Robustness numbers from earlier runs
therefore remain valid; only the derivation changed.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_TRACE = "verihyq-trace-v2"

ENCODER_MODES = ("legacy_sqrtd", "pure_state_tight")
SOFTMAX_MODES = ("legacy", "tight")


# ---------------------------------------------------------------------------
# Stage constants
# ---------------------------------------------------------------------------

def encoder_trace_lipschitz(n_angles: int, alpha: float = 1.0, mode: str = "pure_state_tight") -> float:
    """Trace-distance Lipschitz constant of the product R_y angle encoder.

    'legacy_sqrtd'     : |alpha| * sqrt(d) / 2, valid for any reference state
                         (telescoping over qubits + l1->l2).
    'pure_state_tight' : |alpha| / 2, valid when the reference state is a pure
                         product state (the |0...0> used by the implementation).
    """
    if mode not in ENCODER_MODES:
        raise ValueError(f"unknown encoder mode {mode!r}; expected one of {ENCODER_MODES}")
    a = abs(float(alpha))
    if mode == "legacy_sqrtd":
        return a * math.sqrt(int(n_angles)) / 2.0
    return a / 2.0


def softmax_tv_factor(num_classes: int, mode: str = "tight") -> float:
    """TV sensitivity factor of softmax o (z -> Wz+b) per unit ||W||_2.

    TV(softmax(u), softmax(v)) = 0.5*||.||_1 <= c * ||u-v||_1 with
    c = 1/2 ('legacy', softmax 1-Lipschitz l1->l1) or c = 1/4 ('tight',
    ||J||_{1->1} <= 1/2). Cauchy-Schwarz then gives the sqrt(K) factor.
    """
    if mode not in SOFTMAX_MODES:
        raise ValueError(f"unknown softmax mode {mode!r}; expected one of {SOFTMAX_MODES}")
    k = float(int(num_classes))
    if mode == "legacy":
        return 0.5 * math.sqrt(k)
    return 0.25 * math.sqrt(k)


def z_expectation_extraction_factor(n_qubits: int) -> float:
    """C_meas in ||z(rho)-z(sigma)||_2 <= C_meas * D_tr(rho, sigma) for
    per-qubit Z expectations: C_meas = 2*sqrt(m)."""
    return 2.0 * math.sqrt(int(n_qubits))


def depolarizing_eta(p: float, layers: int) -> float:
    """Trace-distance contraction of `layers` depolarizing applications."""
    return float((1.0 - float(p)) ** max(1, int(layers)))


# ---------------------------------------------------------------------------
# Finite-shot terms
# ---------------------------------------------------------------------------

def categorical_shot_tv_upper(num_outcomes: int, shots: int, delta: float = 1e-3) -> float:
    """Legacy conservative bound on TV between empirical and true bitstring
    distributions (per-coordinate Hoeffding + union, l1 aggregation).
    Kept for comparison; it is vacuous at realistic shot budgets."""
    n = max(int(shots), 1)
    eps = math.sqrt(math.log(2.0 * int(num_outcomes) / float(delta)) / (2.0 * n))
    return min(1.0, 0.5 * int(num_outcomes) * eps)


def hoeffding_z_shot_l2(n_qubits: int, shots: int, beta: float = 1e-3) -> float:
    """High-probability l2 bound on the Z-expectation estimation error.

    Each estimated z_i is a mean of `shots` iid values in [-1, 1], so
    Hoeffding gives P(|z_hat_i - z_i| >= t) <= 2*exp(-shots*t^2/2).
    With a union bound over the m coordinates and failure budget beta:

        t = sqrt(2*ln(2m/beta)/shots),   ||z_hat - z||_2 <= sqrt(m)*t

    with probability at least 1 - beta. This is a FEATURE-tier term: it is
    added to ||Delta z||_2 before the readout factor, not at the TV level.
    """
    m = max(1, int(n_qubits))
    n = max(int(shots), 1)
    t = math.sqrt(2.0 * math.log(2.0 * m / float(beta)) / n)
    return math.sqrt(m) * t


# ---------------------------------------------------------------------------
# Constant assembly
# ---------------------------------------------------------------------------

def assemble_constants(
    l_feature: float,
    n_qubits: int,
    num_classes: int,
    l_readout: float,
    eta: float = 1.0,
    alpha: float = 1.0,
    encoder_mode: str = "pure_state_tight",
    softmax_mode: str = "tight",
    depth: int | None = None,
) -> Dict[str, float]:
    """One dictionary with every certified constant, both modes recorded.

    NOTE: `l_feature` is the Lipschitz constant of the map x -> angles and
    must already include the angle scale if the implementation folds the
    scale into the feature map (the reference implementation does, so
    alpha=1.0 is passed here and the scale lives inside L_feature).
    """
    c_softmax = softmax_tv_factor(num_classes, softmax_mode)
    c_meas = z_expectation_extraction_factor(n_qubits)
    l_enc = encoder_trace_lipschitz(n_qubits, alpha=alpha, mode=encoder_mode)
    out = {
        "L_feature": float(l_feature),
        "L_encoder": float(l_enc),
        "L_encoder_legacy_sqrtd": encoder_trace_lipschitz(n_qubits, alpha=alpha, mode="legacy_sqrtd"),
        "L_encoder_pure_state_tight": encoder_trace_lipschitz(n_qubits, alpha=alpha, mode="pure_state_tight"),
        "encoder_mode": str(encoder_mode),
        "eta": float(eta),
        "C_meas": float(c_meas),
        "L_readout": float(l_readout),
        "softmax_tv_factor": float(c_softmax),
        "softmax_tv_factor_legacy": softmax_tv_factor(num_classes, "legacy"),
        "softmax_tv_factor_tight": softmax_tv_factor(num_classes, "tight"),
        "softmax_mode": str(softmax_mode),
        "C_readout": float(c_softmax * l_readout),
        "num_classes": int(num_classes),
        "n_qubits": int(n_qubits),
        "angle_scale_alpha": float(alpha),
    }
    if depth is not None:
        out["depth"] = int(depth)
    return out


# ---------------------------------------------------------------------------
# Tiered derivation chains and machine-checkable traces
# ---------------------------------------------------------------------------

def _step(rule: str, op: str, tier_in: str, tier_out: str, value_in: float, value_out: float,
          constant_name: str | None = None, constant: float | None = None,
          addend_name: str | None = None, addend: float | None = None,
          note: str | None = None) -> Dict[str, Any]:
    s: Dict[str, Any] = {
        "rule": rule, "op": op, "tier_in": tier_in, "tier_out": tier_out,
        "in": float(value_in), "out": float(value_out),
    }
    if constant_name is not None:
        s["constant_name"] = constant_name
        s["constant"] = float(constant)
    if addend_name is not None:
        s["addend_name"] = addend_name
        s["addend"] = float(addend)
    if note:
        s["note"] = note
    return s


def robustness_chain(constants: Dict[str, float], radius_l2: float) -> Tuple[float, Dict[str, Any]]:
    """Sound robustness chain for the expectation-feature implementation.

    B_rob = C_readout * C_meas * eta * L_encoder * L_feature * r
    """
    r = float(radius_l2)
    steps: List[Dict[str, Any]] = []
    b = r
    nb = b * constants["L_feature"]
    steps.append(_step("R-CLip", "mul", "input", "angle", b, nb, "L_feature", constants["L_feature"]))
    b, nb = nb, nb * constants["L_encoder"]
    steps.append(_step("R-Enc", "mul", "angle", "trace", b, nb, "L_encoder", constants["L_encoder"],
                       note=f"encoder_mode={constants.get('encoder_mode', 'pure_state_tight')}"))
    b, nb = nb, nb * constants["eta"]
    steps.append(_step("R-Noise", "mul", "trace", "trace", b, nb, "eta", constants["eta"]))
    b, nb = nb, nb * constants["C_meas"]
    steps.append(_step("R-ZExpExtract", "mul", "trace", "feature", b, nb, "C_meas", constants["C_meas"],
                       note="||z(rho)-z(sigma)||_2 <= 2*sqrt(m)*D_tr"))
    b, nb = nb, nb * constants["C_readout"]
    steps.append(_step("R-LinearSoftmaxRead", "mul", "feature", "tv", b, nb, "C_readout", constants["C_readout"],
                       note=f"softmax_mode={constants.get('softmax_mode', 'tight')}"))
    trace = {
        "schema": SCHEMA_TRACE,
        "property": "robustness",
        "precondition": {"tier": "input", "metric": "l2", "bound": r},
        "steps": steps,
        "composition_rule": "R-Seq",
        "postcondition": {"tier": "tv", "bound": float(nb)},
        "confidence": 1.0,
    }
    return float(nb), trace


def stability_chain(constants: Dict[str, float], terms: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
    """Sound cross-pipeline (stability) chain.

    Tier budgets in `terms` (all >= 0; missing = 0):
        delta_cl        angle-tier   sup_x || angles(x) - angles~(x) ||_2
        delta_enc       trace-tier   encoder/PQC drift in trace distance
        delta_noise     trace-tier   channel mismatch in trace distance
        delta_z_shot    feature-tier finite-shot z-estimation budget (0 here)
        delta_mr_tv     tv-tier      measurement/readout TV mismatch

    B = C_readout * ( C_meas * ( eta*(L_enc*delta_cl + delta_enc) + delta_noise )
                      + delta_z_shot ) + delta_mr_tv
    """
    return _cross_pipeline_chain("stability", constants, terms)


def reliability_chain(constants: Dict[str, float], terms: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
    """Sound deployed-vs-reference (reliability) chain; same tier algebra as
    stability, with execution-space budgets and optional eta_rel override."""
    return _cross_pipeline_chain("reliability", constants, terms)


def _cross_pipeline_chain(kind: str, constants: Dict[str, float], terms: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
    g = lambda key: float(terms.get(key, 0.0) or 0.0)  # noqa: E731
    eta = float(terms.get("eta_rel", constants["eta"]))
    steps: List[Dict[str, Any]] = []

    b = g("delta_cl")
    steps.append(_step("Derived-Classical-Compare", "init", "angle", "angle", 0.0, b,
                       addend_name="delta_cl", addend=b))
    nb = constants["L_encoder"] * b + g("delta_enc")
    steps.append(_step("Derived-Encoder-Compare", "affine", "angle", "trace", b, nb,
                       "L_encoder", constants["L_encoder"], "delta_enc", g("delta_enc")))
    b, nb = nb, eta * nb + g("delta_noise")
    steps.append(_step("Derived-Noise-Compare", "affine", "trace", "trace", b, nb,
                       "eta", eta, "delta_noise", g("delta_noise")))
    b, nb = nb, constants["C_meas"] * nb
    steps.append(_step("R-ZExpExtract", "mul", "trace", "feature", b, nb, "C_meas", constants["C_meas"]))
    b, nb = nb, nb + g("delta_z_shot")
    steps.append(_step("FiniteShot-Hoeffding", "add", "feature", "feature", b, nb,
                       addend_name="delta_z_shot", addend=g("delta_z_shot"),
                       note="high-probability l2 bound on z estimation error"))
    b, nb = nb, constants["C_readout"] * nb
    steps.append(_step("R-LinearSoftmaxRead", "mul", "feature", "tv", b, nb,
                       "C_readout", constants["C_readout"]))
    b, nb = nb, nb + g("delta_mr_tv")
    steps.append(_step("Derived-MeasRead-Compare", "add", "tv", "tv", b, nb,
                       addend_name="delta_mr_tv", addend=g("delta_mr_tv")))
    confidence = float(terms.get("confidence", 1.0))
    trace = {
        "schema": SCHEMA_TRACE,
        "property": kind,
        "precondition": {"tier": "angle", "metric": "same-input", "bound": 0.0},
        "steps": steps,
        "composition_rule": "R-Seq",
        "postcondition": {"tier": "tv", "bound": float(nb)},
        "confidence": confidence,
    }
    return float(nb), trace


# ---------------------------------------------------------------------------
# Derived certificate quantities
# ---------------------------------------------------------------------------

def clip_bound(bound: float) -> float:
    """TV is bounded by 1; min(B, 1) is the informative part of a certificate."""
    return float(min(max(float(bound), 0.0), 1.0))


def is_vacuous(bound: float) -> bool:
    return float(bound) >= 1.0


def certified_radius(tolerance: float, constants: Dict[str, float]) -> float:
    """Largest input radius r* with B_rob(r*) <= tolerance:
    r* = tau / (C_readout * C_meas * eta * L_encoder * L_feature)."""
    denom = (
        float(constants["C_readout"]) * float(constants["C_meas"]) * float(constants["eta"]) *
        float(constants["L_encoder"]) * float(constants["L_feature"])
    )
    if denom <= 0.0:
        return float("inf")
    return float(tolerance) / denom


def legacy_robust_bound(constants: Dict[str, float], radius_l2: float) -> float:
    """The pre-correction paper chain (no C_meas, legacy encoder + softmax),
    kept only for comparison columns. Numerically equals the corrected tight
    chain for the angle encoder with d = m."""
    c_read_legacy = constants["softmax_tv_factor_legacy"] * constants["L_readout"]
    return float(
        c_read_legacy * constants["eta"] * constants["L_encoder_legacy_sqrtd"] *
        constants["L_feature"] * float(radius_l2)
    )
