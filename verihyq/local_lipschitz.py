"""Certified local Lipschitz bounds for the classical feature map."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .utils import spectral_norm_matrix
from .manifest import validate_anchor_tensor


def _tanh_slope_max_on_interval(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    straddles = (lo <= 0.0) & (hi >= 0.0)
    nearest = torch.minimum(lo.abs(), hi.abs())
    slope_away = 1.0 - torch.tanh(nearest) ** 2
    return torch.where(straddles, torch.ones_like(lo), slope_away)


def _linear_interval(lo: torch.Tensor, hi: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    center = 0.5 * (lo + hi)
    radius = 0.5 * (hi - lo)
    w = weight.to(center.device)
    out_center = center @ w.t()
    out_radius = radius @ w.abs().t()
    if bias is not None:
        out_center = out_center + bias.to(out_center.device)
    return out_center - out_radius, out_center + out_radius


@dataclass
class LocalLipschitzResult:
    L_local: float
    L_global: float
    ratio_local_global: float
    radius_l2: float
    n_anchors: int
    per_anchor_L: List[float] = field(default_factory=list)
    layer_slope_factors: List[float] = field(default_factory=list)
    spectral_norms: List[float] = field(default_factory=list)
    angle_scale: float = 1.0
    method: str = "ibp_tanh_interval"
    scope: str = "local"
    sound: bool = True
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _linear_layers_and_acts(net: nn.Module) -> List[Tuple[nn.Linear, Optional[str]]]:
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
def certify_feature_local_lipschitz(feature_map, anchors_x: torch.Tensor, radius_l2: float, input_lo: float = 0.0, input_hi: float = 1.0) -> LocalLipschitzResult:
    cfg = feature_map.cfg
    angle_scale = abs(float(cfg.angle_scale))
    net = feature_map.net
    global_L = feature_map.lipschitz_upper()
    try:
        pairs = _linear_layers_and_acts(net)
        if not pairs:
            raise ValueError("empty feature network")
    except Exception as e:
        return LocalLipschitzResult(float(global_L), float(global_L), 1.0, float(radius_l2), int(anchors_x.shape[0]) if anchors_x.numel() else 0, angle_scale=angle_scale, method="fallback_global", scope="global", note=f"falling back to global bound: {e}")

    spectral = [spectral_norm_matrix(lin.weight) for lin, _ in pairs]
    x = validate_anchor_tensor(anchors_x, input_dim=int(cfg.input_dim), input_lo=float(input_lo), input_hi=float(input_hi), strict_domain=True)
    B = x.shape[0]
    if B == 0:
        return LocalLipschitzResult(float(global_L), float(global_L), 1.0, float(max(radius_l2, 0.0)), 0, spectral_norms=[float(s) for s in spectral], angle_scale=angle_scale, method="fallback_global", scope="global", note="no anchors supplied; returning global bound")
    r = float(max(radius_l2, 0.0))
    lo = torch.clamp(x - r, min=float(input_lo))
    hi = torch.clamp(x + r, max=float(input_hi))
    dev = x.device
    weights = [lin.weight.detach().float().to(dev) for lin, _ in pairs]
    diag_slopes: List[torch.Tensor] = []
    cur_lo, cur_hi = lo, hi
    for li, (lin, act) in enumerate(pairs):
        cur_lo, cur_hi = _linear_interval(cur_lo, cur_hi, weights[li], lin.bias.detach().float().to(dev) if lin.bias is not None else None)
        if act == "tanh":
            d = _tanh_slope_max_on_interval(cur_lo, cur_hi)
            diag_slopes.append(d)
            cur_lo, cur_hi = torch.tanh(cur_lo), torch.tanh(cur_hi)
        else:
            diag_slopes.append(torch.ones(B, weights[li].shape[0], dtype=torch.float32, device=dev))

    per_anchor_L = torch.full((B,), angle_scale, dtype=torch.float64)
    layer_factor_report = [float(s) for s in spectral]
    for li in range(len(pairs)):
        W = weights[li]
        d = diag_slopes[li]
        factors_bi = torch.empty(B, dtype=torch.float64)
        worst = 0.0
        for bi in range(B):
            DW = d[bi].unsqueeze(1).to(W.dtype) * W
            f = float(torch.linalg.matrix_norm(DW, ord=2).item())
            factors_bi[bi] = f
            worst = max(worst, f)
        per_anchor_L *= factors_bi
        layer_factor_report[li] = worst

    L_local = min(float(per_anchor_L.max().item()), float(global_L))
    per_list = [float(min(v, global_L)) for v in per_anchor_L.tolist()]
    ratio = float(L_local / global_L) if global_L > 0 else 1.0
    return LocalLipschitzResult(L_local, float(global_L), ratio, r, B, per_list, layer_factor_report, [float(s) for s in spectral], angle_scale, "ibp_tanh_diag_spectral_product", "local", True, f"sound local Lipschitz upper bound over box over-approximations of L2 balls of radius {r}; valid only within that scope")


@torch.no_grad()
def local_constants(model, anchors_x: torch.Tensor, radius_l2: float, *, noise_eta: float = 1.0, encoder_mode: str = "pure_state_tight", softmax_mode: str = "tight", input_lo: float = 0.0, input_hi: float = 1.0) -> Tuple[Dict[str, float], LocalLipschitzResult]:
    res = certify_feature_local_lipschitz(model.feature, anchors_x, radius_l2, input_lo=input_lo, input_hi=input_hi)
    from .bounds import assemble_constants
    constants = assemble_constants(l_feature=res.L_local, n_qubits=model.cfg.n_qubits, num_classes=model.cfg.num_classes, l_readout=spectral_norm_matrix(model.readout.weight), eta=float(noise_eta), alpha=1.0, encoder_mode=encoder_mode, softmax_mode=softmax_mode, depth=model.cfg.depth)
    constants["L_feature_global"] = res.L_global
    constants["L_feature_local"] = res.L_local
    constants["L_feature_local_ratio"] = res.ratio_local_global
    constants["constant_source"] = "local_ibp"
    constants["local_scope_radius_l2"] = res.radius_l2
    return constants, res
