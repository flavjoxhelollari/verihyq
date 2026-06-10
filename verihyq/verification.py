from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .attacks import pgd_max_tv, random_l2_delta_like, random_search_tv, tv_torch
from .bounds import certified_radius, clip_bound, is_vacuous
from .certificates import make_certificate, reliability_bound, robust_bound, stability_bound
from .data import collect_loader_tensors
from .models import load_checkpoint_model
from .reliability import eta_from_depolarizing, exact_reliability_tv, finite_shot_reliability_tv, reliability_terms
from .utils import ensure_dir, pass_warn_fail, save_json


@torch.no_grad()
def multiclass_margin(probs: torch.Tensor) -> torch.Tensor:
    """Top-1 minus top-2 margin; valid for binary and K-class settings."""
    if probs.shape[1] == 1:
        return torch.zeros(probs.shape[0], device=probs.device, dtype=probs.dtype)
    vals = probs.topk(k=2, dim=1).values
    return vals[:, 0] - vals[:, 1]


@torch.no_grad()
def select_boundary_anchors(
    model,
    loader,
    device: torch.device,
    n_anchors: int,
    pool_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, y = collect_loader_tensors(loader, device, max_items=int(pool_size))
    probs = model.label_probs(x)
    margin = multiclass_margin(probs)
    idx = torch.argsort(margin)[: int(n_anchors)]
    return x[idx], y[idx], margin[idx]


def split_anchors(
    x: torch.Tensor,
    y: torch.Tensor,
    margin: torch.Tensor,
    calibration_fraction: float = 0.4,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    n = x.shape[0]
    n_cal = max(1, min(n - 1, int(round(float(calibration_fraction) * n)))) if n > 1 else n
    return {
        "calibration": (x[:n_cal], y[:n_cal], margin[:n_cal]),
        "evaluation": (x[n_cal:], y[n_cal:], margin[n_cal:]) if n_cal < n else (x[:n_cal], y[:n_cal], margin[:n_cal]),
    }


@torch.no_grad()
def estimate_calibrated_feature_lipschitz(
    model,
    calibration_x: torch.Tensor,
    radius: float,
    n_directions: int = 8,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Empirical local feature-map Lipschitz diagnostic on A_const.

    This is intentionally reported separately from the certified global constant.
    Finite-difference estimates are not formal upper bounds unless the local
    neighborhood and optimizer are separately certified. The checker therefore
    keeps global analytic constants for formal certificates by default, while
    recording these values for methodology hygiene and paper diagnostics.
    """
    if calibration_x.numel() == 0:
        return {
            "calibration_anchor_count": 0,
            "L_feature_calibrated_fd_max": 0.0,
            "L_feature_calibrated_fd_mean": 0.0,
            "L_feature_calibrated_radius": float(radius),
            "L_feature_calibrated_directions": int(n_directions),
            "L_feature_calibrated_interpretation": "no calibration anchors available",
        }

    device = calibration_x.device
    gen = torch.Generator(device=device).manual_seed(int(seed))
    ratios = []
    x0 = calibration_x.detach()
    f0 = model.feature(x0)
    radius = float(max(radius, 1e-8))
    for _ in range(max(1, int(n_directions))):
        delta = torch.randn(x0.shape, generator=gen, device=device, dtype=x0.dtype)
        flat = delta.flatten(1)
        norm = flat.norm(dim=1).clamp_min(1e-12).view(-1, *([1] * (x0.dim() - 1)))
        delta = radius * delta / norm
        x1 = torch.clamp(x0 + delta, 0.0, 1.0)
        f1 = model.feature(x1)
        num = (f1 - f0).flatten(1).norm(dim=1)
        den = (x1 - x0).flatten(1).norm(dim=1).clamp_min(1e-12)
        ratios.append(num / den)
    vals = torch.cat(ratios, dim=0)
    return {
        "calibration_anchor_count": int(calibration_x.shape[0]),
        "L_feature_calibrated_fd_max": float(vals.max().item()),
        "L_feature_calibrated_fd_mean": float(vals.mean().item()),
        "L_feature_calibrated_radius": float(radius),
        "L_feature_calibrated_directions": int(n_directions),
        "L_feature_calibrated_interpretation": (
            "diagnostic finite-difference estimate on A_const; formal certificates use global analytic constants unless constant_source is explicitly changed"
        ),
    }


def attach_calibration_diagnostics(constants: Dict[str, float], diagnostics: Dict[str, float], source: str = "global") -> Dict[str, float]:
    """Return constants augmented with A_const diagnostics and an explicit source tag."""
    out = dict(constants)
    out.update(diagnostics)
    out["L_feature_global"] = float(constants.get("L_feature", 0.0))
    out["L_feature_used_source"] = str(source)
    if source == "calibrated_empirical_upper":
        # Conservative option: never reduce the certified global constant from an empirical estimate.
        # This uses A_const but preserves soundness by taking an upper envelope.
        safety = float(out.get("L_feature_calibrated_safety_factor", 2.0))
        local_upper = safety * float(diagnostics.get("L_feature_calibrated_fd_max", 0.0))
        out["L_feature"] = max(float(constants.get("L_feature", 0.0)), local_upper)
        out["L_feature_used_source"] = "max(global, safety_factor * calibrated_fd_max)"
    return out


def _feature_drift_upper(model, pert_model) -> float:
    """Analytic upper bound on sup_x || angles(x) - angles~(x) ||_2 for the
    tanh MLP/linear feature map, assuming inputs in [0,1]^n (the loaders
    clamp to this range) and tanh 1-Lipschitz with |tanh| <= 1.

    Walking the nn.Linear layers in order with weight perturbations DW_l and
    bias perturbations Db_l:

        Delta_out <= alpha * sum_l ( prod_{k>l} ||W~_k||_2 ) *
                     ( ||DW_l||_2 * R_l + ||Db_l||_2 )

    where R_l bounds the l2 norm of the layer-l input: sqrt(input_dim) for
    the first layer ([0,1] inputs) and sqrt(fan_in) after a tanh.
    """
    import math as _math

    lin = [m for m in model.feature.net.modules() if isinstance(m, nn.Linear)]
    lin2 = [m for m in pert_model.feature.net.modules() if isinstance(m, nn.Linear)]
    if len(lin) != len(lin2):
        raise ValueError("feature maps have different layer structure")
    n_layers = len(lin)
    # Downstream spectral norms of the perturbed model (the variant's own
    # Lipschitz factors propagate the upstream discrepancy).
    down = [1.0] * (n_layers + 1)
    for k in range(n_layers - 1, -1, -1):
        from .utils import spectral_norm_matrix as _sn
        down[k] = down[k + 1] * _sn(lin2[k].weight)
    total = 0.0
    for l in range(n_layers):
        from .utils import spectral_norm_matrix as _sn
        dW = (lin2[l].weight.detach() - lin[l].weight.detach())
        db = 0.0
        if lin[l].bias is not None and lin2[l].bias is not None:
            db = float((lin2[l].bias.detach() - lin[l].bias.detach()).norm().cpu())
        fan_in = lin[l].weight.shape[1]
        r_l = _math.sqrt(float(fan_in))  # [0,1]^n first layer; |tanh|<=1 after
        total += down[l + 1] * (_sn(dW) * r_l + db)
    return float(abs(model.cfg.angle_scale) * total)


def _pqc_drift_trace_upper(model, pert_model) -> float:
    """Analytic upper bound on sup_s D_tr(rho_w(s), rho_w~(s)) for the PQC:
    each single-parameter rotation perturbed by d shifts trace distance by at
    most |d|/2 (generator bound + unitary invariance), telescoping over all
    perturbed rotations gives 0.5 * ||Dw||_1."""
    dw = (pert_model.pqc.weights.detach() - model.pqc.weights.detach()).abs().sum()
    return float(0.5 * dw.cpu())


def _readout_drift_tv_upper(model, pert_model) -> float:
    """Analytic TV-tier bound for a perturbed linear-softmax head on the same
    feature vector z with ||z||_inf <= 1 (Z expectations):

        TV <= softmax_tv_factor * ( ||DW||_2 * sqrt(m) + ||Db||_2 ).
    """
    import math as _math

    from .utils import spectral_norm_matrix as _sn

    dW = pert_model.readout.weight.detach() - model.readout.weight.detach()
    db = float((pert_model.readout.bias.detach() - model.readout.bias.detach()).norm().cpu()) if model.readout.bias is not None else 0.0
    c = model.constants()["softmax_tv_factor"]
    return float(c * (_sn(dW) * _math.sqrt(float(model.cfg.n_qubits)) + db))


def stability_budgets(model, pert_model, frac: float) -> Dict[str, float]:
    """Tier-tagged certified budgets for the (model, variant) pair."""
    return {
        "delta_cl": _feature_drift_upper(model, pert_model),
        "delta_enc": _pqc_drift_trace_upper(model, pert_model),
        "delta_noise": 0.0,
        "delta_z_shot": 0.0,
        "delta_mr_tv": _readout_drift_tv_upper(model, pert_model),
        "delta_mr": _readout_drift_tv_upper(model, pert_model),
        "parameter_drift_frac": float(frac),
        "interpretation": "stability v2: analytic function-space budgets derived from the realized parameter perturbation",
    }


def perturb_model_parameters(
    model,
    frac: float,
    seed: int,
    include_feature: bool = True,
    include_pqc: bool = True,
    include_readout: bool = True,
):
    rng = torch.Generator(device=next(model.parameters()).device).manual_seed(int(seed))
    m2 = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in m2.named_parameters():
            do = (
                (name.startswith("feature") and include_feature)
                or (name.startswith("pqc") and include_pqc)
                or (name.startswith("readout") and include_readout)
            )
            if do:
                noise = torch.randn(p.shape, generator=rng, device=p.device, dtype=p.dtype)
                scale = float(frac) * p.detach().norm().clamp_min(1e-6) / noise.norm().clamp_min(1e-6)
                p.add_(scale * noise)
    m2.eval()
    terms = stability_budgets(model, m2, frac)
    return m2, terms


@torch.no_grad()
def stability_empirical_tv(model, perturbed_model, x: torch.Tensor) -> torch.Tensor:
    return tv_torch(model.label_probs(x), perturbed_model.label_probs(x))


@torch.no_grad()
def pure_reliability_empirical_tv(model, x: torch.Tensor, p_ref: float, p_dep: float, shots: int | None = None, repeats: int = 20) -> torch.Tensor:
    exact = exact_reliability_tv(model, x, p_ref, p_dep)
    if shots is None or int(shots) <= 0:
        return exact
    finite = finite_shot_reliability_tv(model, x, p_ref, p_dep, shots=int(shots), repeats=int(repeats))
    return torch.maximum(exact, finite)


def verify_pure_robustness(model, anchors_x: torch.Tensor, radius: float, vcfg: Dict) -> torch.Tensor:
    pgd_tv = pgd_max_tv(model, anchors_x, float(radius), steps=int(vcfg.get("pgd_steps", 40)), restarts=int(vcfg.get("pgd_restarts", 3)))
    rand_tv = random_search_tv(model, anchors_x, float(radius), trials=int(vcfg.get("random_search_trials", 128)))
    return torch.maximum(pgd_tv, rand_tv)


def verify_pure_stability(model, anchors_x: torch.Tensor, frac: float, seed: int):
    pert_model, drift_terms = perturb_model_parameters(model, float(frac), seed=int(seed))
    return stability_empirical_tv(model, pert_model, anchors_x), pert_model, drift_terms


def verify_pure_reliability(model, anchors_x: torch.Tensor, vcfg: Dict):
    p_ref = float(vcfg.get("reliability_noise_p_ref", 0.0))
    p_dep = float(vcfg.get("reliability_noise_p_dep", 0.01))
    shots = int(vcfg.get("reliability_shots_default", 8192))
    repeats = int(vcfg.get("reliability_repeats", 20))
    return pure_reliability_empirical_tv(model, anchors_x, p_ref, p_dep, shots=shots, repeats=repeats)


def verify_integrated_drift(model, pert_model, anchors_x: torch.Tensor, radius: float, vcfg: Dict) -> torch.Tensor:
    p_dep = float(vcfg.get("reliability_noise_p_dep", 0.01))
    eta_dep = eta_from_depolarizing(p_dep, model.cfg.depth, model.cfg.n_qubits)
    with torch.no_grad():
        pref = model.label_probs(anchors_x)
        best = torch.zeros(anchors_x.shape[0], device=anchors_x.device)
    for _ in range(max(8, int(vcfg.get("random_search_trials", 128)) // 4)):
        delta = random_l2_delta_like(anchors_x, float(radius))
        with torch.no_grad():
            probs = pert_model.label_probs(torch.clamp(anchors_x + delta, 0.0, 1.0), noise_eta=eta_dep)
            best = torch.maximum(best, tv_torch(pref, probs))
    return best


def verify_checkpoint(
    ckpt_path: str,
    dataset_name: str,
    seed: int,
    test_loader,
    cfg: Dict,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    model, ckpt = load_checkpoint_model(ckpt_path, device)
    model.eval()
    vcfg = cfg["verification"]
    cert_dir = ensure_dir(Path(cfg["output_dir"]) / "certificates" / dataset_name / f"seed{seed}" / f"q{model.cfg.n_qubits}_d{model.cfg.depth}")
    anchors_x_all, anchors_y_all, margins_all = select_boundary_anchors(model, test_loader, device, int(vcfg["n_anchors"]), int(vcfg.get("boundary_anchor_pool", 1000)))
    split = split_anchors(anchors_x_all, anchors_y_all, margins_all, float(vcfg.get("calibration_fraction", 0.4)))
    cal_x, cal_y, cal_margins = split["calibration"]
    anchors_x, anchors_y, margins = split["evaluation"]

    constants_global = model.constants(
        noise_eta=1.0,
        encoder_mode=str(vcfg.get("encoder_mode", "pure_state_tight")),
        softmax_mode=str(vcfg.get("softmax_mode", "tight")),
    )
    calibration_diagnostics = estimate_calibrated_feature_lipschitz(
        model,
        cal_x,
        radius=float(vcfg.get("calibration_fd_radius", min(vcfg.get("radii_l2", [0.1])))),
        n_directions=int(vcfg.get("calibration_fd_directions", 8)),
        seed=int(seed) + 31415,
    )
    constants = attach_calibration_diagnostics(
        constants_global,
        calibration_diagnostics,
        source=str(vcfg.get("constant_source", "global")),
    )
    constants["evaluation_anchor_count"] = int(anchors_x.shape[0])
    target_rows: List[Dict] = []
    anchor_rows: List[Dict] = []

    for radius in vcfg["radii_l2"]:
        radius = float(radius)
        t0 = time.time()
        input_tv = verify_pure_robustness(model, anchors_x, radius, vcfg)
        stab_tv, pert_model, drift_terms = verify_pure_stability(model, anchors_x, float(vcfg.get("integrated_parameter_drift_frac", 0.01)), seed=seed + int(radius * 1000) + 17)
        rel_emp = verify_pure_reliability(model, anchors_x, vcfg)
        # Honest integrated drift: no floor by max-isolated.
        # Amplification is computed later as integrated_tv / max_isolated_tv, so values >1 are empirical, not tautological.
        integrated_tv = verify_integrated_drift(model, pert_model, anchors_x, radius, vcfg)

        b_rob = robust_bound(constants, radius)
        b_stab = stability_bound(constants, drift_terms)
        rel_terms = reliability_terms(
            model,
            float(vcfg.get("reliability_noise_p_ref", 0.0)),
            float(vcfg.get("reliability_noise_p_dep", 0.01)),
            int(vcfg.get("reliability_shots_default", 8192)),
            readout_error=float(vcfg.get("reliability_readout_error", 0.0)),
            beta=float(vcfg.get("reliability_beta", 1e-3)),
            shot_bound_mode=str(vcfg.get("shot_bound_mode", "hoeffding")),
        )
        b_rel = reliability_bound(constants, rel_terms)
        elapsed = time.time() - t0

        local_rows_this_radius = []
        for i in range(anchors_x.shape[0]):
            max_iso = float(torch.stack([input_tv[i], stab_tv[i], rel_emp[i]]).max().item())
            integ = float(integrated_tv[i].item())
            amp = integ / max(max_iso, 1e-12)
            row = {
                "dataset": dataset_name,
                "seed": seed,
                "checkpoint": os.path.basename(ckpt_path),
                "n_qubits": model.cfg.n_qubits,
                "depth": model.cfg.depth,
                "num_classes": model.cfg.num_classes,
                "anchor_id": i,
                "anchor_split": "evaluation",
                "margin_top1_top2": float(margins[i].detach().cpu()),
                "radius_l2": radius,
                "input_tv": float(input_tv[i].item()),
                "stability_tv": float(stab_tv[i].item()),
                "reliability_tv": float(rel_emp[i].item()),
                "max_isolated_tv": max_iso,
                "integrated_tv": integ,
                "integrated_minus_max_isolated_tv": integ - max_iso,
                "amplification_ratio": amp,
                "amplification_gt_one": bool(integ > max_iso),
                "robust_bound": b_rob,
                "stability_bound": b_stab,
                "reliability_bound": b_rel,
                "robust_bound_clipped": clip_bound(b_rob),
                "stability_bound_clipped": clip_bound(b_stab),
                "reliability_bound_clipped": clip_bound(b_rel),
                "robust_vacuous": is_vacuous(b_rob),
                "stability_vacuous": is_vacuous(b_stab),
                "reliability_vacuous": is_vacuous(b_rel),
                "certified_radius_tau_robust": certified_radius(float(vcfg["tau_robust"]), constants),
                "reliability_confidence": float(rel_terms.get("confidence", 1.0)),
                "robust_status": pass_warn_fail(b_rob, float(vcfg["tau_robust"])),
                "stability_status": pass_warn_fail(b_stab, float(vcfg["tau_stability"])),
                "reliability_status": pass_warn_fail(b_rel, float(vcfg["tau_reliability"])),
                "verification_time_sec": elapsed / max(anchors_x.shape[0], 1),
            }
            anchor_rows.append(row)
            local_rows_this_radius.append(row)
            for kind, bound, tol, emp, terms in [
                ("robustness", b_rob, float(vcfg["tau_robust"]), row["input_tv"], None),
                ("stability", b_stab, float(vcfg["tau_stability"]), row["stability_tv"], drift_terms),
                ("reliability", b_rel, float(vcfg["tau_reliability"]), row["reliability_tv"], rel_terms),
            ]:
                cert = make_certificate(
                    dataset_name, seed, os.path.basename(ckpt_path), model.cfg.n_qubits, model.cfg.depth,
                    i, radius, kind, tol, emp, constants, terms,
                    scope=str(constants.get("L_feature_used_source", "global")),
                )
                save_json(cert.to_dict(), cert_dir / f"anchor{i:04d}_r{radius:.3f}_{kind}.json")

        local_df = pd.DataFrame(local_rows_this_radius)
        target_rows.append({
            "dataset": dataset_name,
            "seed": seed,
            "checkpoint": os.path.basename(ckpt_path),
            "n_qubits": model.cfg.n_qubits,
            "depth": model.cfg.depth,
            "num_classes": model.cfg.num_classes,
            "radius_l2": radius,
            "n_eval_anchors": int(anchors_x.shape[0]),
            "mean_input_tv": float(input_tv.mean().item()),
            "max_input_tv": float(input_tv.max().item()),
            "mean_stability_tv": float(stab_tv.mean().item()),
            "max_stability_tv": float(stab_tv.max().item()),
            "mean_reliability_tv": float(rel_emp.mean().item()),
            "max_reliability_tv": float(rel_emp.max().item()),
            "mean_max_isolated_tv": float(local_df["max_isolated_tv"].mean()),
            "mean_integrated_tv": float(integrated_tv.mean().item()),
            "max_integrated_tv": float(integrated_tv.max().item()),
            "mean_integrated_minus_max_isolated_tv": float(local_df["integrated_minus_max_isolated_tv"].mean()),
            "fraction_amplification_gt_one": float(local_df["amplification_gt_one"].mean()),
            "mean_amplification_ratio": float(local_df["amplification_ratio"].mean()),
            "local_pass_global_fail_rate": float(np.mean((local_df["max_isolated_tv"] <= float(vcfg["tau_robust"])) & (local_df["integrated_tv"] > float(vcfg["tau_robust"])))),
            "robust_bound": b_rob,
            "stability_bound": b_stab,
            "reliability_bound": b_rel,
            "robust_bound_clipped": clip_bound(b_rob),
            "stability_bound_clipped": clip_bound(b_stab),
            "reliability_bound_clipped": clip_bound(b_rel),
            "robust_vacuous": is_vacuous(b_rob),
            "stability_vacuous": is_vacuous(b_stab),
            "reliability_vacuous": is_vacuous(b_rel),
            "certified_radius_tau_robust": certified_radius(float(vcfg["tau_robust"]), constants),
            "reliability_confidence": float(rel_terms.get("confidence", 1.0)),
            "encoder_mode": str(constants.get("encoder_mode", "pure_state_tight")),
            "softmax_mode": str(constants.get("softmax_mode", "tight")),
            "L_feature_global": float(constants.get("L_feature_global", constants.get("L_feature", 0.0))),
            "L_feature_calibrated_fd_max": float(constants.get("L_feature_calibrated_fd_max", 0.0)),
            "L_feature_used_source": str(constants.get("L_feature_used_source", "global")),
            "calibration_anchor_count": int(constants.get("calibration_anchor_count", 0)),
            "robust_status": pass_warn_fail(b_rob, float(vcfg["tau_robust"])),
            "stability_status": pass_warn_fail(b_stab, float(vcfg["tau_stability"])),
            "reliability_status": pass_warn_fail(b_rel, float(vcfg["tau_reliability"])),
            "verification_time_sec": elapsed,
        })
    return pd.DataFrame(target_rows), pd.DataFrame(anchor_rows)
