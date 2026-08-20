"""VeriHyQ bound tightenings (v3) -- additive, drop-in, non-breaking.

Place this file at ``verihyq/bounds_v3.py``.  Nothing in ``verihyq/bounds.py``
changes, so every existing number stays reproducible; the new chain is opt-in
via ``robustness_chain_v3`` / ``certified_radius_v3``.

Three additions, each with its lemma:

L1  ANGLE-RANGE CAP  (free, architecture-justified)
    The reference feature map is ``angle_scale * Sequential(..., Tanh())``, so
    every angle coordinate lies in ``[-alpha, alpha]``.  Hence for ANY pair of
    inputs -- no matter how far apart --

        || angles(x) - angles(x') ||_2  <=  2 * alpha * sqrt(m).

    The angle-tier bound is therefore ``min(L_feature * r, 2*alpha*sqrt(m))``.
    This caps the certificate instead of letting ``L_feature * r`` run away at
    large audit radii.  Sound whenever the feature map's final activation is
    bounded in [-1, 1]; ``angle_cap_applicable`` checks that.

L2  L1 READOUT ROUTE  (often 1.3-1.6x tighter than the paper chain)
    The paper composes two rules:

        trace -> feature   via  C_meas   = 2*sqrt(m)          (R-ZExpExtract)
        feature -> tv      via  C_readout = (sqrt(K)/4)*||W||_2

    giving a combined trace->tv factor of ``(sqrt(K*m)/2) * ||W||_2``.

    A single derived rule is available instead.  Put ``O_k = sum_i W_ki Z_i``.
    The ``Z_i`` commute, so ``||O_k||_inf = sum_i |W_ki| = ||W_{k,:}||_1`` and

        |(Wz(rho))_k - (Wz(sigma))_k| = |Tr(O_k (rho - sigma))|
                                      <= ||O_k||_inf * ||rho - sigma||_1
                                      =  2 * D_tr * ||W_{k,:}||_1 .

    Summing over k, ``||u - v||_1 <= 2 * D_tr * ||W||_{1,1}``.  Softmax is
    1/2-Lipschitz l1->l1, and TV = (1/2)||.||_1, so

        TV <= (1/4) ||u - v||_1 <= (1/2) * ||W||_{1,1} * D_tr .

    Combined trace->tv factor: ``0.5 * ||W||_{1,1}``.  Neither route dominates
    universally, so ``trace_to_tv_factor`` returns the min and records which
    route was used.  NOTE: this needs a one-paragraph proof in the appendix as
    rule R-ZExpLinearSoftmax (see tex/appendix_r_zexp_linearsoftmax.tex).

L3  SELF-CONSISTENT (FIXED-POINT) CERTIFIED RADIUS
    A local Lipschitz constant certified over a ball of radius ``r`` may only
    be used for perturbations that stay inside that ball.  The right object is
    therefore the largest ``r`` satisfying

        C_chain * L_local(r) * r  <=  tau      (with L_local nondecreasing in r)

    which is a fixed point, not a division.  ``fixed_point_certified_radius``
    bisects for it.  The old code computed ``tau / (C * L_local(r_audit))`` at a
    single hardcoded ``r_audit`` and then capped the answer by ``r_audit``,
    which is why the released grid reported ``local/global == 1.000``: at
    ``r_audit = 0.5`` on inputs in [0,1] the IBP input box saturates the whole
    domain, every tanh pre-activation interval straddles zero, and the
    certified local constant collapses onto the global one by construction.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from .bounds import SCHEMA_TRACE, _step, clip_bound

SCHEMA_TRACE_V3 = "verihyq-trace-v3"


# ---------------------------------------------------------------------------
# L1: angle-range cap
# ---------------------------------------------------------------------------

def angle_cap_applicable(model) -> bool:
    """True when the feature map's last op is a bounded (tanh) activation, so
    the angle vector is confined to ``[-alpha, alpha]^m`` and L1 applies."""
    try:
        import torch.nn as nn
        children = list(model.feature.net.children())
        return bool(children) and isinstance(children[-1], nn.Tanh)
    except Exception:  # noqa: BLE001
        return False


def angle_gap_cap(n_qubits: int, angle_scale: float) -> float:
    """``sup_{x,x'} ||angles(x) - angles(x')||_2 <= 2*alpha*sqrt(m)``."""
    return 2.0 * abs(float(angle_scale)) * math.sqrt(int(n_qubits))


# ---------------------------------------------------------------------------
# L2: trace -> TV factor, best of the two sound routes
# ---------------------------------------------------------------------------

def readout_l1_norm(W) -> float:
    """``||W||_{1,1} = sum_{k,i} |W_ki|`` for a torch tensor or numpy array."""
    try:
        return float(W.abs().sum().item())
    except AttributeError:
        import numpy as np
        return float(np.abs(np.asarray(W)).sum())


def trace_to_tv_factor(constants: Dict[str, Any], readout_weight=None) -> Tuple[float, str]:
    """Smallest sound trace-distance -> TV factor, and the route that gave it.

    Route 'expec_l2'  : C_meas * C_readout  = (sqrt(K*m)/2) * ||W||_2   [paper]
    Route 'combined_l1': 0.5 * ||W||_{1,1}                              [L2]
    """
    route_a = float(constants["C_meas"]) * float(constants["C_readout"])
    if readout_weight is None:
        return route_a, "expec_l2"
    route_b = 0.5 * readout_l1_norm(readout_weight)
    return (route_b, "combined_l1") if route_b < route_a else (route_a, "expec_l2")


# ---------------------------------------------------------------------------
# Tightened robustness chain
# ---------------------------------------------------------------------------

def robustness_chain_v3(
    constants: Dict[str, Any],
    radius_l2: float,
    readout_weight=None,
    angle_cap: Optional[float] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Sound robustness chain with L1 + L2 applied.

    ``B = trace_to_tv * eta * L_encoder * min(L_feature * r, angle_cap)``

    Emits a v3 proof trace with the same step schema the kernel re-checker
    already walks, plus explicit ``route`` / ``cap_active`` provenance.
    """
    r = float(radius_l2)
    steps: List[Dict[str, Any]] = []

    b = r
    nb = b * float(constants["L_feature"])
    steps.append(_step("R-CLip", "mul", "input", "angle", b, nb,
                       "L_feature", float(constants["L_feature"])))

    cap_active = False
    if angle_cap is not None and float(angle_cap) < nb:
        b, nb = nb, float(angle_cap)
        cap_active = True
        steps.append(_step("R-AngleRangeCap", "min", "angle", "angle", b, nb,
                           "angle_gap_cap", float(angle_cap),
                           note="bounded final tanh: ||d angles||_2 <= 2*alpha*sqrt(m)"))

    b, nb = nb, nb * float(constants["L_encoder"])
    steps.append(_step("R-Enc", "mul", "angle", "trace", b, nb,
                       "L_encoder", float(constants["L_encoder"]),
                       note=f"encoder_mode={constants.get('encoder_mode', 'pure_state_tight')}"))

    b, nb = nb, nb * float(constants["eta"])
    steps.append(_step("R-Noise", "mul", "trace", "trace", b, nb,
                       "eta", float(constants["eta"])))

    c_tv, route = trace_to_tv_factor(constants, readout_weight)
    b, nb = nb, nb * c_tv
    rule = "R-ZExpLinearSoftmax" if route == "combined_l1" else "R-ZExpExtract;R-LinearSoftmaxRead"
    steps.append(_step(rule, "mul", "trace", "tv", b, nb, "C_trace_to_tv", c_tv,
                       note=f"route={route}; "
                            f"expec_l2={float(constants['C_meas'])*float(constants['C_readout']):.6g}, "
                            f"combined_l1={0.5*readout_l1_norm(readout_weight):.6g}"
                            if readout_weight is not None else f"route={route}"))

    trace = {
        "schema": SCHEMA_TRACE_V3,
        "property": "robustness",
        "precondition": {"tier": "input", "metric": "l2", "bound": r},
        "steps": steps,
        "composition_rule": "R-Seq",
        "postcondition": {"tier": "tv", "bound": float(nb)},
        "confidence": 1.0,
        "tightenings": {"angle_cap_active": cap_active, "readout_route": route},
    }
    return float(nb), trace


def chain_factor_v3(constants: Dict[str, Any], readout_weight=None) -> float:
    """Everything in the chain except ``L_feature * r`` -- i.e. the constant
    ``C`` in ``B = C * L_feature * r``."""
    c_tv, _ = trace_to_tv_factor(constants, readout_weight)
    return c_tv * float(constants["eta"]) * float(constants["L_encoder"])


# ---------------------------------------------------------------------------
# L3: fixed-point certified radius
# ---------------------------------------------------------------------------

def certified_radius_v3(
    tolerance: float,
    constants: Dict[str, Any],
    readout_weight=None,
    angle_cap: Optional[float] = None,
) -> float:
    """Global (closed-form) certified radius under the tightened chain."""
    C = chain_factor_v3(constants, readout_weight)
    Lf = float(constants["L_feature"])
    if C <= 0.0 or Lf <= 0.0:
        return float("inf")
    r = float(tolerance) / (C * Lf)
    if angle_cap is not None and C * float(angle_cap) <= float(tolerance):
        return float("inf")  # tolerance exceeds the worst case the model can produce
    return r


def fixed_point_certified_radius(
    tolerance: float,
    constants_at: Callable[[float], Dict[str, Any]],
    readout_weight=None,
    angle_cap: Optional[float] = None,
    r_lo: float = 1e-6,
    r_hi: float = 4.0,
    iters: int = 50,
) -> Dict[str, Any]:
    """Largest ``r`` with ``B(r) <= tolerance`` when the feature constant is
    itself certified over the ball of radius ``r``.

    ``constants_at(r)`` must return the constant dict for a local certificate
    valid on the radius-``r`` ball (e.g. ``verihyq.local_lipschitz.local_constants``
    called with that radius).  ``B(r)`` is nondecreasing in ``r`` because the
    IBP box grows monotonically, so bisection is exact up to ``iters``.

    Returns the radius plus the provenance needed to print it in a paper.
    """
    tau = float(tolerance)

    def B(r: float) -> float:
        c = constants_at(r)
        C = chain_factor_v3(c, readout_weight)
        ang = C_ang = float(c["L_feature"]) * r
        if angle_cap is not None:
            ang = min(ang, float(angle_cap))
        return C * ang

    if B(r_lo) > tau:
        return {"certified_radius": 0.0, "converged": True, "reason": "tolerance unreachable",
                "bound_at_radius": B(r_lo), "tolerance": tau}
    if B(r_hi) <= tau:
        return {"certified_radius": r_hi, "converged": True, "reason": "search ceiling reached",
                "bound_at_radius": B(r_hi), "tolerance": tau}
    lo, hi = r_lo, r_hi
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if B(mid) > tau:
            hi = mid
        else:
            lo = mid
    c = constants_at(lo)
    return {
        "certified_radius": float(lo),
        "converged": True,
        "reason": "bisection",
        "bound_at_radius": float(B(lo)),
        "tolerance": tau,
        "L_feature_at_radius": float(c["L_feature"]),
        "L_feature_global": float(c.get("L_feature_global", c["L_feature"])),
        "local_global_ratio": float(c.get("L_feature_local_ratio", 1.0)),
        "scope": "local",
        "scope_radius_l2": float(lo),
    }


# ---------------------------------------------------------------------------
# Certified DECISION robustness (the metric the paper should headline)
# ---------------------------------------------------------------------------

def decision_certified(bound_tv: float, margin: float) -> bool:
    """A TV bound certifies the argmax label iff ``margin > 2 * bound``.

    If ``TV(p, p') <= B`` then every coordinate moves by at most ``B``, so the
    top label survives when ``p_top - B > p_second + B``.  ``margin`` is the
    top-1 minus top-2 probability gap of the unperturbed prediction.
    """
    return float(margin) > 2.0 * float(bound_tv)


def certified_decision_radius(margin: float, constants: Dict[str, Any],
                              readout_weight=None) -> float:
    """Largest ``r`` whose certificate still pins the argmax for this anchor."""
    C = chain_factor_v3(constants, readout_weight) * float(constants["L_feature"])
    return float(margin) / (2.0 * C) if C > 0 else float("inf")


__all__ = [
    "angle_cap_applicable", "angle_gap_cap", "readout_l1_norm", "trace_to_tv_factor",
    "robustness_chain_v3", "chain_factor_v3", "certified_radius_v3",
    "fixed_point_certified_radius", "decision_certified", "certified_decision_radius",
    "clip_bound", "SCHEMA_TRACE_V3",
]
