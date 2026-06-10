"""Reliability terms (tier-tagged) and empirical reliability measurements.

v2 changes vs the draft suite:
  * Tier-correct budgets: trace-tier channel mismatch, FEATURE-tier
    finite-shot z-estimation error (Hoeffding, high probability), TV-tier
    readout-error mismatch. The bound composer in verihyq.bounds applies
    the correct multiplicative factors per tier; the draft code multiplied
    the TV-level shot term by C_readout, which is unsound when C_readout<1
    and conservative-but-unjustified otherwise.
  * `shot_bound_mode` selects between the legacy categorical TV bound
    ('categorical', vacuous at realistic budgets, kept for comparison),
    the high-probability Hoeffding feature-tier bound ('hoeffding'), or
    the per-tier minimum embedding ('min', default: uses the Hoeffding
    feature-tier term and additionally records the categorical TV term so
    downstream comparisons can take min at the TV tier).
"""
from __future__ import annotations

from typing import Dict

import torch

from .attacks import tv_torch
from .bounds import categorical_shot_tv_upper, depolarizing_eta, hoeffding_z_shot_l2


def eta_from_depolarizing(p: float, depth: int, n_qubits: int | None = None) -> float:
    # One contraction factor per PQC layer; manifest-stable convention.
    return depolarizing_eta(p, depth)


@torch.no_grad()
def exact_reliability_tv(model, x: torch.Tensor, p_ref: float, p_dep: float) -> torch.Tensor:
    eta_ref = eta_from_depolarizing(p_ref, model.cfg.depth, model.cfg.n_qubits)
    eta_dep = eta_from_depolarizing(p_dep, model.cfg.depth, model.cfg.n_qubits)
    return tv_torch(model.label_probs(x, noise_eta=eta_ref), model.label_probs(x, noise_eta=eta_dep))


@torch.no_grad()
def finite_shot_reliability_tv(model, x: torch.Tensor, p_ref: float, p_dep: float, shots: int, repeats: int = 20) -> torch.Tensor:
    eta_ref = eta_from_depolarizing(p_ref, model.cfg.depth, model.cfg.n_qubits)
    eta_dep = eta_from_depolarizing(p_dep, model.cfg.depth, model.cfg.n_qubits)
    pref = model.label_probs(x, noise_eta=eta_ref)
    vals = []
    for _ in range(int(repeats)):
        pshot = model.label_probs_finite_shot(x, shots=int(shots), noise_eta=eta_dep)
        vals.append(tv_torch(pref, pshot))
    return torch.stack(vals, dim=0).mean(dim=0)


def finite_shot_tv_upper(num_outcomes: int, shots: int, delta: float = 0.001) -> float:
    """Legacy categorical bound (kept for backward compatibility)."""
    return categorical_shot_tv_upper(num_outcomes, shots, delta)


def reliability_terms(
    model,
    p_ref: float,
    p_dep: float,
    shots: int,
    readout_error: float = 0.0,
    delta: float = 0.001,
    beta: float = 0.001,
    shot_bound_mode: str = "hoeffding",
) -> Dict[str, float]:
    """Tier-tagged execution-space budgets for the reliability chain.

    delta_noise   trace tier: |eta_ref - eta_dep| bounds the trace-distance
                  mismatch between the two depolarizing realizations on the
                  same input state (linear channel difference).
    delta_z_shot  feature tier: high-probability l2 bound on the finite-shot
                  z estimation error (Hoeffding + union over m qubits),
                  confidence 1 - beta. Zero if shots <= 0 (exact simulator)
                  or shot_bound_mode == 'categorical'.
    delta_mr_tv   tv tier: declared readout-error TV envelope, plus the
                  legacy categorical shot term iff shot_bound_mode is
                  'categorical'.
    """
    eta_ref = eta_from_depolarizing(p_ref, model.cfg.depth, model.cfg.n_qubits)
    eta_dep = eta_from_depolarizing(p_dep, model.cfg.depth, model.cfg.n_qubits)
    m = int(model.cfg.n_qubits)
    dim = 2 ** m
    shots = int(shots)

    hoeff = hoeffding_z_shot_l2(m, shots, beta=float(beta)) if shots > 0 else 0.0
    categorical = categorical_shot_tv_upper(dim, shots, delta=float(delta)) if shots > 0 else 0.0

    if shot_bound_mode == "categorical":
        delta_z_shot = 0.0
        shot_tv_component = categorical
    elif shot_bound_mode in ("hoeffding", "min"):
        delta_z_shot = hoeff
        shot_tv_component = 0.0
    else:
        raise ValueError(f"unknown shot_bound_mode {shot_bound_mode!r}")

    confidence = 1.0 - float(beta) if (shots > 0 and delta_z_shot > 0.0) else 1.0
    return {
        "delta_cl": 0.0,
        "delta_enc": 0.0,
        "delta_noise": abs(float(eta_ref) - float(eta_dep)),
        "delta_z_shot": float(delta_z_shot),
        "delta_mr_tv": float(readout_error) + float(shot_tv_component),
        # Backward-compatible alias used by older CSV columns.
        "delta_mr": float(readout_error) + float(shot_tv_component),
        "eta_rel": float(eta_dep),
        "shot_term_hoeffding_l2": float(hoeff),
        "shot_term_categorical_tv": float(categorical),
        "shot_term": float(categorical if shot_bound_mode == "categorical" else hoeff),
        "confidence": float(confidence),
        "beta": float(beta),
        "eta_ref": float(eta_ref),
        "eta_dep": float(eta_dep),
        "interpretation": "execution-space/reliability terms (tier-tagged, v2)",
        "shot_bound_mode_name": str(shot_bound_mode),
    }
