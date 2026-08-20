"""Certified *local* Lipschitz bounds for the classical feature map.

Motivation
----------
The global feature-map constant used by the default audit is the product of
layer spectral norms times the global activation slope bound
(``sup|tanh'| = 1``). For trained checkpoints this is one to three orders of
magnitude larger than the behaviour observed near the data (see Table 6 of
the paper), so the global robustness certificate is numerically vacuous
(``B_rob >= 1``). The experiments report a *diagnostic* finite-difference
local slope, but a finite-difference estimate is not a sound upper bound and
therefore cannot back a certificate.

This module closes that gap. It computes a **sound** Lipschitz upper bound of
the feature map ``x -> angle_scale * MLP(x)`` restricted to the closed
L2 ball ``{x : ||x - x0||_2 <= r}`` (intersected with the input box
``[lo, hi]^d``), using interval bound propagation (IBP):

    1. The L2 ball is over-approximated by the axis-aligned box
       ``[x0 - r, x0 + r]`` clipped to the input domain. Any L2-ball Lipschitz
       constant is <= the box Lipschitz constant, so this is conservative
       (sound) and the looseness is only the ball-vs-box gap.

    2. Pre-activations of each linear layer are propagated as intervals
       (``W^+ u + W^- l`` lower / ``W^+ u' ...`` upper, standard IBP).

    3. At each ``tanh`` the certified slope factor is
       ``s_layer = max_{z in [l_j, u_j]} |tanh'(z)|`` taken per coordinate and
       aggregated as an operator-norm bound on the diagonal Jacobian:
       ``|| diag(d) W ||_2 <= (max_j |d_j|) * ||W||_2``. Because
       ``tanh'(z) = 1 - tanh^2(z)`` is maximal at ``z = 0`` and decreasing in
       ``|z|``, the per-interval max is

           1                                if 0 in [l_j, u_j]
           tanh'(min(|l_j|, |u_j|))         otherwise.

       When the whole interval sits away from 0 this factor is < 1 and the
       product over layers shrinks the certified constant dramatically.

The returned constant is a rigorous Lipschitz upper bound of the feature map
over the stated ball: for all ``x, x' `` in the ball,
``||f(x) - f(x')||_2 <= L_local * ||x - x'||_2``. It is therefore admissible
as the ``L_feature`` premise of an end-to-end robustness certificate whose
scope is recorded as that ball. The certified radius is anchor-local: the
certificate is valid only for perturbations that stay inside the ball, which
the checker records as ``scope = "local"`` together with the anchor and r.

This is *not* the tightest possible certified Lipschitz bound (LipSDP /
full CROWN would be tighter), but it is sound, cheap, anchor-batched, and
already enough to make robustness certificates non-vacuous on the audited
checkpoints. The looseness is documented and the global bound remains the
conservative default.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .utils import spectral_norm_matrix
from .manifest import validate_anchor_tensor


def _tanh_prime(z: float) -> float:
    t = math.tanh(z)
    return 1.0 - t * t


def _tanh_slope_max_on_interval(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Per-coordinate max of |tanh'| over [lo, hi].

    tanh'(z) = 1 - tanh(z)^2 is even, peaks at z=0 (value 1), and decreases in
    |z|. So the max over an interval is 1 if the interval straddles 0, else
    tanh'(closest endpoint to 0).
    """
    straddles = (lo <= 0.0) & (hi >= 0.0)
    nearest = torch.minimum(lo.abs(), hi.abs())
    slope_away = 1.0 - torch.tanh(nearest) ** 2
    return torch.where(straddles, torch.ones_like(lo), slope_away)


def _linear_interval(
    lo: torch.Tensor, hi: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Propagate an input interval [lo, hi] (batched, shape [B, in]) through an
    affine layer using standard IBP: center/radius form.

        c = W @ center + b,   rad = |W| @ radius
        out_lo = c - rad,     out_hi = c + rad
    """
    center = 0.5 * (lo + hi)
    radius = 0.5 * (hi - lo)
    # Device-robust: align the layer weight/bias to the interval's device. The
    # validated anchors are CPU tensors while a deployed model may live on CUDA;
    # this guarantees the IBP matmul never mixes devices.
    w = weight.to(center.device)
    out_center = center @ w.t()
    out_radius = radius @ w.abs().t()
    if bias is not None:
        out_center = out_center + bias.to(out_center.device)
    return out_center - out_radius, out_center + out_radius


@dataclass
class LocalLipschitzResult:
    """A sound local Lipschitz bound and the provenance needed to audit it."""

    L_local: float                      # certified Lipschitz upper bound over the ball
    L_global: float                     # the global product-of-spectral-norms bound
    ratio_local_global: float
    radius_l2: float                    # ball radius this bound is valid for
    n_anchors: int
    per_anchor_L: List[float] = field(default_factory=list)
    layer_slope_factors: List[float] = field(default_factory=list)  # worst-case slope per tanh layer
    spectral_norms: List[float] = field(default_factory=list)
    angle_scale: float = 1.0
    method: str = "ibp_tanh_interval"
    scope: str = "local"
    sound: bool = True
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _linear_layers_and_acts(net: nn.Module) -> List[Tuple[nn.Linear, Optional[str]]]:
    """Walk a supported nn.Sequential feature net and pair each Linear with
    the activation that immediately follows it.

    The local certificate is deliberately narrow: Flatten, Linear, and Tanh
    only, with every Linear followed by Tanh except possibly the final layer.
    Any future architecture must get its own certified local-bound routine; we
    fall back to the global bound instead of silently certifying an unknown net.
    """
    if not isinstance(net, nn.Sequential):
        raise ValueError("feature net is not nn.Sequential")
    children = list(net.children())
    allowed = (nn.Flatten, nn.Linear, nn.Tanh)
    bad = [type(m).__name__ for m in children if not isinstance(m, allowed)]
    if bad:
        raise ValueError(f"unsupported module(s) in feature net: {bad}")
    pairs: List[Tuple[nn.Linear, Optional[str]]] = []
    i = 0
    while i < len(children):
        m = children[i]
        if isinstance(m, nn.Flatten):
            i += 1
            continue
        if isinstance(m, nn.Tanh):
            raise ValueError("Tanh without preceding Linear is unsupported")
        if isinstance(m, nn.Linear):
            if i + 1 < len(children):
                nxt = children[i + 1]
                if isinstance(nxt, nn.Tanh):
                    pairs.append((m, "tanh"))
                    i += 2
                    continue
                raise ValueError(f"Linear followed by unsupported module {type(nxt).__name__}")
            pairs.append((m, None))
            i += 1
            continue
        raise ValueError(f"unsupported feature module {type(m).__name__}")
    return pairs


@torch.no_grad()
def certify_feature_local_lipschitz(
    feature_map,
    anchors_x: torch.Tensor,
    radius_l2: float,
    input_lo: float = 0.0,
    input_hi: float = 1.0,
) -> LocalLipschitzResult:
    """Sound local Lipschitz upper bound of ``feature_map`` over the union of
    L2 balls of radius ``radius_l2`` around each anchor.

    ``feature_map`` is a :class:`verihyq.models.FeatureMap` (``angle_scale *
    Sequential(Flatten, Linear, Tanh, [Linear, Tanh])``). The returned
    ``L_local`` is the maximum certified per-anchor local constant, so it is a
    valid Lipschitz bound on every audited ball simultaneously and may be used
    as the ``L_feature`` premise for a *local-scope* robustness certificate.

    Only ``tanh`` activations are supported (the reference architecture). For
    any unsupported structure the function falls back to the global bound and
    sets ``sound=True`` (the global bound is always sound) with a note.
    """
    cfg = feature_map.cfg
    angle_scale = abs(float(cfg.angle_scale))
    net = feature_map.net

    # Global reference bound (product of spectral norms * angle_scale).
    global_L = feature_map.lipschitz_upper()

    try:
        pairs = _linear_layers_and_acts(net)
        if not pairs or any(act not in (None, "tanh") for _, act in pairs):
            raise ValueError("unsupported activation in feature map")
    except Exception as e:  # noqa: BLE001
        return LocalLipschitzResult(
            L_local=float(global_L), L_global=float(global_L),
            ratio_local_global=1.0, radius_l2=float(radius_l2),
            n_anchors=int(anchors_x.shape[0]) if anchors_x.numel() else 0,
            angle_scale=angle_scale, method="fallback_global", scope="global",
            sound=True, note=f"falling back to global bound: {e}",
        )

    spectral = [spectral_norm_matrix(lin.weight) for lin, _ in pairs]

    # Validate that anchors are in the declared input coordinate domain.
    # Defaults [0,1] match the current data pipeline; normalized datasets must
    # pass the correct bounds from their manifest/spec.
    x = validate_anchor_tensor(
        anchors_x, input_dim=int(cfg.input_dim),
        input_lo=float(input_lo), input_hi=float(input_hi), strict_domain=True,
    )
    B = x.shape[0]
    if B == 0:
        return LocalLipschitzResult(
            L_local=float(global_L), L_global=float(global_L),
            ratio_local_global=1.0, radius_l2=float(max(radius_l2, 0.0)),
            n_anchors=0, spectral_norms=[float(s) for s in spectral],
            angle_scale=angle_scale, method="fallback_global", scope="global",
            sound=True, note="no anchors supplied; returning global bound",
        )
    r = float(max(radius_l2, 0.0))

    # Box over-approximation of each L2 ball, clipped to the input domain.
    lo = torch.clamp(x - r, min=float(input_lo))
    hi = torch.clamp(x + r, max=float(input_hi))

    # Run the IBP on the anchors' device. ``validate_anchor_tensor`` returns CPU
    # tensors, while the model (and thus its weights) may live on CUDA; aligning
    # weights/biases to ``x.device`` avoids a cross-device matmul error.
    dev = x.device
    weights = [lin.weight.detach().float().to(dev) for lin, _ in pairs]

    # Sound local bound. The true feature-map Jacobian over the ball is
    #   J(x) = angle_scale * diag(t'_L) W_L ... diag(t'_1) W_1
    # with per-coordinate 0 <= t'_i,j <= d_i,j, where d_i,j is the certified
    # max of |tanh'| over layer i's IBP pre-activation interval (1 for layers
    # with no activation). By submultiplicativity,
    #   ||J(x)||_2 <= angle_scale * prod_i || diag(d_i) W_i ||_2.
    # For a single factor, ||diag(d) W||_2^2 = lambda_max(W^T diag(d)^2 W) is
    # monotone nondecreasing in each non-negative d_j, so plugging the
    # certified per-coordinate maxima d_i is a rigorous upper bound on that
    # factor. This keeps the within-layer coordinate structure (a single
    # straddling coordinate only enlarges one row of diag(d_i) W_i, not the
    # whole layer factor) while avoiding any cross-layer sign hazard, since the
    # bound is a product of independently-valid per-layer operator norms.
    #
    # We compute the per-layer factor with the certified per-anchor diagonal,
    # then take the worst layer factor across anchors; the product of
    # worst-case-across-anchors per-layer factors upper-bounds every anchor's
    # product and is therefore valid for the whole audited anchor set.

    diag_slopes: List[torch.Tensor] = []  # per layer: [B, out_i], certified d_i
    cur_lo, cur_hi = lo, hi
    for li, (lin, act) in enumerate(pairs):
        cur_lo, cur_hi = _linear_interval(
            cur_lo, cur_hi, weights[li],
            lin.bias.detach().float().to(dev) if lin.bias is not None else None,
        )
        if act == "tanh":
            d = _tanh_slope_max_on_interval(cur_lo, cur_hi)  # [B, out]
            diag_slopes.append(d)
            cur_lo, cur_hi = torch.tanh(cur_lo), torch.tanh(cur_hi)
        else:
            diag_slopes.append(torch.ones(B, weights[li].shape[0], dtype=torch.float32, device=dev))

    # Per-anchor product of certified per-layer diag-spectral-norms.
    per_anchor_L = torch.full((B,), angle_scale, dtype=torch.float64)
    layer_factor_report = [float(s) for s in spectral]  # worst-anchor per-layer factor
    for li in range(len(pairs)):
        W = weights[li]
        d = diag_slopes[li]  # [B, out]
        worst_factor_li = 0.0
        factors_bi = torch.empty(B, dtype=torch.float64)
        for bi in range(B):
            DW = d[bi].unsqueeze(1).to(W.dtype) * W  # diag(d) @ W
            f = float(torch.linalg.matrix_norm(DW, ord=2).item())
            factors_bi[bi] = f
            worst_factor_li = max(worst_factor_li, f)
        per_anchor_L *= factors_bi
        layer_factor_report[li] = worst_factor_li

    L_local = float(per_anchor_L.max().item())
    # The per-layer diag bound is always <= the plain spectral-norm product
    # (since d_i <= 1), so it never exceeds the global bound; clamp defensively.
    L_local = min(L_local, float(global_L))
    per_list = [float(min(v, global_L)) for v in per_anchor_L.tolist()]
    ratio = float(L_local / global_L) if global_L > 0 else 1.0

    return LocalLipschitzResult(
        L_local=L_local,
        L_global=float(global_L),
        ratio_local_global=ratio,
        radius_l2=r,
        n_anchors=B,
        per_anchor_L=per_list,
        layer_slope_factors=layer_factor_report,
        spectral_norms=[float(s) for s in spectral],
        angle_scale=angle_scale,
        method="ibp_tanh_diag_spectral_product",
        scope="local",
        sound=True,
        note=(
            "sound local Lipschitz upper bound: product of certified per-layer "
            "||diag(tanh'_max) W||_2 factors over the box over-approximation of "
            f"the L2 ball(s) of radius {r}; valid only within that ball"
        ),
    )


@torch.no_grad()
def local_constants(
    model,
    anchors_x: torch.Tensor,
    radius_l2: float,
    *,
    noise_eta: float = 1.0,
    encoder_mode: str = "pure_state_tight",
    softmax_mode: str = "tight",
    input_lo: float = 0.0,
    input_hi: float = 1.0,
) -> Tuple[Dict[str, float], LocalLipschitzResult]:
    """Assemble the certified-constant dictionary with the **local** feature
    Lipschitz constant substituted for the global one.

    Returns ``(constants, local_result)``. The constants dict is drop-in
    compatible with :func:`verihyq.bounds.robustness_chain` and friends; only
    ``L_feature`` changes (and the recorded provenance fields). All quantum-side
    constants are analytic and global, so they are unchanged.
    """
    res = certify_feature_local_lipschitz(
        model.feature, anchors_x, radius_l2, input_lo=input_lo, input_hi=input_hi
    )
    from .bounds import assemble_constants

    constants = assemble_constants(
        l_feature=res.L_local,
        n_qubits=model.cfg.n_qubits,
        num_classes=model.cfg.num_classes,
        l_readout=spectral_norm_matrix(model.readout.weight),
        eta=float(noise_eta),
        alpha=1.0,
        encoder_mode=encoder_mode,
        softmax_mode=softmax_mode,
        depth=model.cfg.depth,
    )
    constants["L_feature_global"] = res.L_global
    constants["L_feature_local"] = res.L_local
    constants["L_feature_local_ratio"] = res.ratio_local_global
    constants["constant_source"] = "local_ibp"
    constants["local_scope_radius_l2"] = res.radius_l2
    return constants, res
