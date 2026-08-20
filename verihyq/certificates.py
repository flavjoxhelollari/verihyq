"""Certificate objects (schema v2) and bound entry points.

A certificate stores the derived bound, its clipped/informative value, the
verdict, the tier-tagged budgets, the constants (with modes and provenance),
a machine-checkable proof trace (see `verihyq.bounds`), and the certified
robustness radius. `verihyq.kernel_check` re-evaluates the stored trace with exact rational arithmetic in a separate Python module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from .bounds import (
    certified_radius,
    clip_bound,
    is_vacuous,
    legacy_robust_bound,
    reliability_chain,
    robustness_chain,
    stability_chain,
)
from .utils import pass_warn_fail

SCHEMA_VERSION = "verihyq-certificate-v2"


def readout_factor(constants: Dict[str, float]) -> float:
    if "C_readout" in constants:
        return float(constants["C_readout"])
    return float(constants["softmax_tv_factor"] * constants["L_readout"])


def robust_bound(constants: Dict[str, float], radius_l2: float) -> float:
    """Sound implementation-level robustness bound (includes C_meas)."""
    bound, _ = robustness_chain(constants, radius_l2)
    return bound


def stability_bound(constants: Dict[str, float], drift_terms: Dict[str, float]) -> float:
    bound, _ = stability_chain(constants, _coerce_terms(drift_terms))
    return bound


def reliability_bound(constants: Dict[str, float], rel_terms: Dict[str, float]) -> float:
    bound, _ = reliability_chain(constants, _coerce_terms(rel_terms))
    return bound


def _coerce_terms(terms: Dict[str, Any] | None) -> Dict[str, float]:
    """Accept both v1 term names (delta_mr) and v2 names (delta_mr_tv)."""
    t: Dict[str, float] = {}
    if not terms:
        return t
    for k, v in terms.items():
        try:
            t[k] = float(v)
        except (TypeError, ValueError):
            continue
    if "delta_mr_tv" not in t and "delta_mr" in t:
        t["delta_mr_tv"] = t["delta_mr"]
    return t


@dataclass
class TrustCertificate:
    dataset: str
    seed: int
    checkpoint: str
    n_qubits: int
    depth: int
    anchor_id: int
    radius_l2: float
    property: str
    bound: float
    bound_clipped: float
    vacuous: bool
    tolerance: float
    status: str
    confidence: float
    certified_radius: Optional[float]
    empirical_tv: Optional[float]
    dominant_term: str
    scope: str
    constants: Dict[str, float]
    terms: Dict[str, float]
    proof_trace: Dict[str, Any]
    schema_version: str = SCHEMA_VERSION
    notes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _dominant_term(kind: str, trace: Dict[str, Any]) -> str:
    """Largest single contribution to the final TV bound, measured at the TV
    tier: for each additive budget, its value propagated through the
    remaining multiplicative factors of the chain."""
    steps = trace.get("steps", [])
    if kind == "robustness":
        return "feature_encoder_readout_product"
    contributions: Dict[str, float] = {}
    n = len(steps)
    for i, s in enumerate(steps):
        add = float(s.get("addend", 0.0) or 0.0)
        if add <= 0.0 and s.get("op") not in ("init",):
            continue
        name = s.get("addend_name") or s.get("rule")
        carry = add
        for j in range(i + 1, n):
            sj = steps[j]
            if sj.get("op") in ("mul", "affine") and sj.get("constant") is not None:
                carry *= float(sj["constant"])
        if carry > 0:
            contributions[name] = contributions.get(name, 0.0) + carry
    if not contributions:
        return "all_budgets_zero"
    return max(contributions.items(), key=lambda kv: kv[1])[0]


def make_certificate(
    dataset: str,
    seed: int,
    checkpoint: str,
    n_qubits: int,
    depth: int,
    anchor_id: int,
    radius_l2: float,
    kind: str,
    tolerance: float,
    empirical_tv: Optional[float],
    constants: Dict[str, float],
    terms: Optional[Dict[str, float]] = None,
    scope: str = "global",
    bound: Optional[float] = None,
) -> TrustCertificate:
    """Build a v2 certificate. The bound is recomputed from the chain so the
    stored proof trace and the stored bound can never disagree; an explicit
    `bound` argument is accepted only for legacy callers and is recorded in
    `notes` if it differs."""
    cterms = _coerce_terms(terms)
    if kind == "robustness":
        derived, trace = robustness_chain(constants, radius_l2)
        cert_radius = certified_radius(float(tolerance), constants)
    elif kind == "stability":
        derived, trace = stability_chain(constants, cterms)
        cert_radius = None
    elif kind in ("reliability", "probabilistic_reliability"):
        derived, trace = reliability_chain(constants, cterms)
        cert_radius = None
    else:
        raise ValueError(f"unknown certificate kind {kind!r}")

    notes: Dict[str, Any] = {
        "soundness": "bound derived by verihyq.bounds chain; re-checkable via verihyq.kernel_check",
        "vacuity": "a TV bound >= 1 certifies nothing; bound_clipped = min(bound, 1)",
    }
    if kind == "robustness":
        notes["legacy_paper_chain_bound"] = legacy_robust_bound(constants, radius_l2)
        if str(scope) == "local":
            local_cap = float(constants.get("local_scope_radius_l2", radius_l2))
            notes["formula_certified_radius_uncapped"] = float(cert_radius)
            notes["local_radius_cap"] = local_cap
            notes["certified_radius_semantics"] = (
                "local L_feature is certified only inside the declared anchor-local ball; "
                "reported r* is capped by that local scope"
            )
            cert_radius = min(float(cert_radius), local_cap)
    if bound is not None and abs(float(bound) - derived) > 1e-9:
        notes["caller_supplied_bound_ignored"] = float(bound)

    confidence = float(trace.get("confidence", 1.0))
    status = pass_warn_fail(derived, float(tolerance))
    return TrustCertificate(
        dataset=dataset,
        seed=int(seed),
        checkpoint=checkpoint,
        n_qubits=int(n_qubits),
        depth=int(depth),
        anchor_id=int(anchor_id),
        radius_l2=float(radius_l2),
        property=kind,
        bound=float(derived),
        bound_clipped=clip_bound(derived),
        vacuous=is_vacuous(derived),
        tolerance=float(tolerance),
        status=status,
        confidence=confidence,
        certified_radius=cert_radius,
        empirical_tv=None if empirical_tv is None else float(empirical_tv),
        dominant_term=_dominant_term(kind, trace),
        scope=str(scope),
        constants={k: v for k, v in constants.items() if not isinstance(v, str)} | {
            k: v for k, v in constants.items() if isinstance(v, str)
        },
        terms=cterms,
        proof_trace=trace,
        notes=notes,
    )
