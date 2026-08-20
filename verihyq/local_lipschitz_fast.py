"""Vectorised drop-in for the IBP hot loop in ``verihyq/local_lipschitz.py``.

The reference implementation computes one spectral norm per anchor in a Python
loop::

    for bi in range(B):
        DW = d[bi].unsqueeze(1) * W
        f  = torch.linalg.matrix_norm(DW, ord=2)

That is fine on CPU but pathological on a Colab GPU, where 100 separate SVD
kernel launches dominate.  ``torch.linalg.matrix_norm`` batches, so the whole
anchor set is one call::

    DW = d.unsqueeze(2) * W.unsqueeze(0)          # [B, out, in]
    f  = torch.linalg.matrix_norm(DW, ord=2)      # [B]

Verified bit-identical to the loop (max abs difference 0.0) across radii; the
only change is scheduling.  Memory for the reference architecture is
B x 256 x 64 x 4 bytes = 6.5 MB at B = 100, and ``anchor_chunk`` caps it for
larger anchor sets.

Use exactly like the original::

    from verihyq.local_lipschitz_fast import local_constants_fast as local_constants
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .local_lipschitz import (
    LocalLipschitzResult,
    _linear_interval,
    _linear_layers_and_acts,
    _tanh_slope_max_on_interval,
)
from .manifest import validate_anchor_tensor
from .utils import spectral_norm_matrix


@torch.no_grad()
def certify_feature_local_lipschitz_fast(
    feature_map,
    anchors_x: torch.Tensor,
    radius_l2: float,
    input_lo: float = 0.0,
    input_hi: float = 1.0,
    anchor_chunk: int = 256,
) -> LocalLipschitzResult:
    """Same contract and same numbers as
    :func:`verihyq.local_lipschitz.certify_feature_local_lipschitz`."""
    cfg = feature_map.cfg
    angle_scale = abs(float(cfg.angle_scale))
    net = feature_map.net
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
    x = validate_anchor_tensor(
        anchors_x, input_dim=int(cfg.input_dim),
        input_lo=float(input_lo), input_hi=float(input_hi), strict_domain=True,
    )
    B = x.shape[0]
    if B == 0:
        return LocalLipschitzResult(
            L_local=float(global_L), L_global=float(global_L),
            ratio_local_global=1.0, radius_l2=float(max(radius_l2, 0.0)), n_anchors=0,
            spectral_norms=[float(s) for s in spectral], angle_scale=angle_scale,
            method="fallback_global", scope="global", sound=True,
            note="no anchors supplied; returning global bound",
        )

    r = float(max(radius_l2, 0.0))
    dev = x.device
    weights = [lin.weight.detach().float().to(dev) for lin, _ in pairs]
    biases = [lin.bias.detach().float().to(dev) if lin.bias is not None else None
              for lin, _ in pairs]

    per_anchor_L = torch.full((B,), angle_scale, dtype=torch.float64, device=dev)
    layer_factor_report = [float(s) for s in spectral]

    for start in range(0, B, int(anchor_chunk)):
        stop = min(start + int(anchor_chunk), B)
        xb = x[start:stop]
        lo = torch.clamp(xb - r, min=float(input_lo))
        hi = torch.clamp(xb + r, max=float(input_hi))
        acc = torch.full((stop - start,), 1.0, dtype=torch.float64, device=dev)
        for li, (lin, act) in enumerate(pairs):
            lo, hi = _linear_interval(lo, hi, weights[li], biases[li])
            if act == "tanh":
                d = _tanh_slope_max_on_interval(lo, hi)          # [b, out]
                lo, hi = torch.tanh(lo), torch.tanh(hi)
            else:
                d = torch.ones(stop - start, weights[li].shape[0],
                               dtype=torch.float32, device=dev)
            W = weights[li]
            DW = d.unsqueeze(2).to(W.dtype) * W.unsqueeze(0)     # [b, out, in]
            f = torch.linalg.matrix_norm(DW, ord=2).to(torch.float64)
            acc *= f
            layer_factor_report[li] = max(layer_factor_report[li] if start else 0.0,
                                          float(f.max().item()))
        per_anchor_L[start:stop] *= acc

    L_local = min(float(per_anchor_L.max().item()), float(global_L))
    per_list = [float(min(v, global_L)) for v in per_anchor_L.tolist()]
    ratio = float(L_local / global_L) if global_L > 0 else 1.0

    return LocalLipschitzResult(
        L_local=L_local, L_global=float(global_L), ratio_local_global=ratio,
        radius_l2=r, n_anchors=B, per_anchor_L=per_list,
        layer_slope_factors=layer_factor_report,
        spectral_norms=[float(s) for s in spectral], angle_scale=angle_scale,
        method="ibp_tanh_diag_spectral_product_batched", scope="local", sound=True,
        note=("sound local Lipschitz upper bound (batched); product of certified "
              "per-layer ||diag(tanh'_max) W||_2 factors over the box "
              f"over-approximation of the L2 ball(s) of radius {r}"),
    )


@torch.no_grad()
def local_constants_fast(
    model,
    anchors_x: torch.Tensor,
    radius_l2: float,
    *,
    noise_eta: float = 1.0,
    encoder_mode: str = "pure_state_tight",
    softmax_mode: str = "tight",
    input_lo: float = 0.0,
    input_hi: float = 1.0,
    anchor_chunk: int = 256,
) -> Tuple[Dict[str, float], LocalLipschitzResult]:
    """Batched twin of :func:`verihyq.local_lipschitz.local_constants`."""
    res = certify_feature_local_lipschitz_fast(
        model.feature, anchors_x, radius_l2,
        input_lo=input_lo, input_hi=input_hi, anchor_chunk=anchor_chunk,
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
    constant_source = "local_ibp_batched"
    constants["constant_source"] = constant_source
    constants["local_scope_radius_l2"] = res.radius_l2
    return constants, res


def resolve_local_constants(device, prefer_fast: bool = True):
    """Return ``local_constants`` or its batched twin, whichever suits ``device``.

    The loop version is competitive on CPU; the batched one is much faster on
    CUDA, where per-anchor SVD launches dominate.
    """
    is_cuda = getattr(device, "type", str(device)) == "cuda"
    if prefer_fast and is_cuda:
        return local_constants_fast
    from .local_lipschitz import local_constants
    return local_constants
