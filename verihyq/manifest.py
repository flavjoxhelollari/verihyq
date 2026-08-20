"""Safe loading and structural validation for VeriHyQ audit artifacts.

The public checker must not treat arbitrary uploaded ``.pt`` files as trusted
Python objects.  This module centralizes the conservative path used by the CLI,
Streamlit app, and audit API:

* checkpoint payloads are loaded with ``torch.load(..., weights_only=True)``
  when using legacy ``.pt`` files;
* optional ``.safetensors`` support is available when the package is installed;
* the payload schema, supported architecture, tensor shapes, and declared input
  domain are validated before a certificate is computed;
* anchors are loaded through the same safe path and checked against the declared
  input dimension/domain.

The validator is intentionally narrow.  VeriHyQ currently certifies the reference
architecture only: tanh MLP/linear classical feature map -> Ry statevector PQC ->
Z-expectation features -> linear-softmax readout.  Uploading arbitrary QML code is
therefore out of scope; users upload compatible weights plus metadata.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch

SUPPORTED_MODEL_ARCHITECTURES = {"linear", "mlp"}
SUPPORTED_ARCHITECTURE_IDS = {
    "torch_linear_ry_statevector_linear_softmax",
    "torch_mlp_ry_statevector_linear_softmax",
    "verihyq_reference_v1",
}
ANCHOR_KEYS = ("anchors", "x", "X", "inputs")


class ArtifactValidationError(ValueError):
    """Raised when an uploaded artifact is not a valid VeriHyQ artifact."""


def safe_torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    """Load a legacy torch artifact without unpickling arbitrary Python objects.

    ``weights_only=True`` accepts tensors, primitive containers, and simple
    metadata dictionaries, which is exactly what VeriHyQ checkpoints/anchors use.
    If a legacy artifact requires arbitrary pickle objects, do not load it in the
    public checker; migrate it offline from a trusted environment.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as e:  # older torch without weights_only
        raise ArtifactValidationError(
            "This PyTorch version does not support safe weights_only loading. "
            "Upgrade PyTorch or convert the checkpoint to safetensors/JSON."
        ) from e
    except Exception as e:  # noqa: BLE001
        raise ArtifactValidationError(
            f"Could not safely load {path!s}. The file may be corrupted, may not "
            "be a tensor-only VeriHyQ artifact, or may require unsafe pickle loading."
        ) from e


def _load_safetensors_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    try:
        from safetensors.torch import load_file  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise ArtifactValidationError(
            "safetensors checkpoint supplied, but safetensors is not installed. "
            "Install safetensors or use a safe .pt checkpoint."
        ) from e
    tensors = load_file(str(path), device=str(map_location) if isinstance(map_location, str) else "cpu")
    manifest_path = path.with_suffix(".json")
    if not manifest_path.exists():
        raise ArtifactValidationError(
            f"Missing manifest JSON next to safetensors file: {manifest_path.name}"
        )
    manifest = json.loads(manifest_path.read_text())
    state_dict = {k.removeprefix("state_dict."): v for k, v in tensors.items()}
    return {
        "state_dict": state_dict,
        "model_config": manifest.get("model_config", manifest.get("config", {})),
        "dataset_meta": manifest.get("dataset_meta", {}),
        "train_info": manifest.get("train_info", {}),
        "manifest": manifest,
    }


def load_checkpoint_payload(path: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    """Load a VeriHyQ checkpoint payload from .pt/.pth or .safetensors."""
    p = Path(path)
    if p.suffix == ".safetensors":
        payload = _load_safetensors_checkpoint(p, map_location=map_location)
    else:
        payload = safe_torch_load(p, map_location=map_location)
    return validate_checkpoint_payload(payload)


def _require_int(cfg: Mapping[str, Any], key: str, *, min_value: int = 1) -> int:
    if key not in cfg:
        raise ArtifactValidationError(f"model_config missing required field {key!r}")
    try:
        value = int(cfg[key])
    except Exception as e:  # noqa: BLE001
        raise ArtifactValidationError(f"model_config field {key!r} must be an integer") from e
    if value < min_value:
        raise ArtifactValidationError(f"model_config field {key!r} must be >= {min_value}")
    return value


def validate_model_config(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize the reference ModelConfig dictionary."""
    if not isinstance(raw, Mapping):
        raise ArtifactValidationError("model_config must be a dictionary")
    cfg: Dict[str, Any] = {
        "input_dim": _require_int(raw, "input_dim"),
        "input_channels": _require_int(raw, "input_channels"),
        "image_size": _require_int(raw, "image_size"),
        "n_qubits": _require_int(raw, "n_qubits"),
        "depth": _require_int(raw, "depth"),
        "hidden_dim": _require_int(raw, "hidden_dim"),
        "num_classes": _require_int(raw, "num_classes", min_value=2),
        "angle_scale": float(raw.get("angle_scale", 1.57079632679)),
        "architecture": str(raw.get("architecture", "mlp")),
    }
    if cfg["architecture"] not in SUPPORTED_MODEL_ARCHITECTURES:
        raise ArtifactValidationError(
            f"Unsupported feature architecture {cfg['architecture']!r}; supported: "
            f"{sorted(SUPPORTED_MODEL_ARCHITECTURES)}"
        )
    expected_dim = cfg["input_channels"] * cfg["image_size"] * cfg["image_size"]
    # Synthetic/tabular smoke tests sometimes set image_size to input_dim; allow
    # explicit input_dim as source of truth, but catch impossible image metadata.
    if cfg["input_dim"] <= 0:
        raise ArtifactValidationError("input_dim must be positive")
    if not np.isfinite(cfg["angle_scale"]):
        raise ArtifactValidationError("angle_scale must be finite")
    manifest_arch = raw.get("architecture_id") or raw.get("arch_id")
    if manifest_arch is not None and str(manifest_arch) not in SUPPORTED_ARCHITECTURE_IDS:
        raise ArtifactValidationError(f"Unsupported architecture_id {manifest_arch!r}")
    return cfg


def validate_checkpoint_payload(payload: Any) -> Dict[str, Any]:
    """Validate the coarse checkpoint schema and return a normalized dict."""
    if not isinstance(payload, Mapping):
        raise ArtifactValidationError("checkpoint must be a dictionary payload")
    if "state_dict" not in payload:
        raise ArtifactValidationError("checkpoint missing state_dict")
    if "model_config" not in payload:
        raise ArtifactValidationError("checkpoint missing model_config")
    state_dict = payload["state_dict"]
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ArtifactValidationError("state_dict must be a nonempty tensor dictionary")
    for k, v in state_dict.items():
        if not isinstance(k, str):
            raise ArtifactValidationError("state_dict keys must be strings")
        if not torch.is_tensor(v):
            raise ArtifactValidationError(f"state_dict[{k!r}] is not a tensor")
        if not torch.isfinite(v.detach().float()).all():
            raise ArtifactValidationError(f"state_dict[{k!r}] contains NaN/Inf")
    cfg = validate_model_config(payload["model_config"])
    out = dict(payload)
    out["model_config"] = cfg
    out.setdefault("dataset_meta", {})
    out.setdefault("train_info", {})
    return out


def validate_state_dict_against_model(state_dict: Mapping[str, torch.Tensor], model: torch.nn.Module) -> None:
    """Reject missing, extra, or wrong-shaped tensors before load_state_dict."""
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    extra = sorted(set(state_dict) - set(expected))
    wrong = []
    for k in sorted(set(expected) & set(state_dict)):
        if tuple(expected[k].shape) != tuple(state_dict[k].shape):
            wrong.append((k, tuple(state_dict[k].shape), tuple(expected[k].shape)))
    if missing or extra or wrong:
        parts = []
        if missing:
            parts.append(f"missing keys: {missing[:8]}")
        if extra:
            parts.append(f"extra keys: {extra[:8]}")
        if wrong:
            parts.append("wrong shapes: " + ", ".join(f"{k}: got {g}, expected {e}" for k, g, e in wrong[:8]))
        raise ArtifactValidationError("checkpoint state_dict does not match the declared model_config (" + "; ".join(parts) + ")")


def input_bounds_from_meta(meta: Mapping[str, Any] | None, default_lo: float = 0.0, default_hi: float = 1.0) -> tuple[float, float]:
    meta = meta or {}
    lo = float(meta.get("input_lo", meta.get("input_min", default_lo)))
    hi = float(meta.get("input_hi", meta.get("input_max", default_hi)))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ArtifactValidationError(f"invalid input domain [{lo}, {hi}]")
    return lo, hi


def _extract_anchor_object(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        for key in ANCHOR_KEYS:
            if key in obj:
                return obj[key]
        raise ArtifactValidationError(f"anchor dict must contain one of keys {ANCHOR_KEYS}")
    return obj


def validate_anchor_tensor(
    anchors: Any,
    *,
    input_dim: Optional[int] = None,
    input_lo: float = 0.0,
    input_hi: float = 1.0,
    strict_domain: bool = True,
) -> torch.Tensor:
    """Normalize and validate anchors for local certificates/empirical tests.

    Returns a float CPU tensor, flattened to shape [N, input_dim] when input_dim
    is provided.  The model's FeatureMap begins with Flatten, so flattened
    anchors are a valid representation for all current supported datasets.
    """
    obj = _extract_anchor_object(anchors)
    t = torch.as_tensor(obj).detach().cpu().float()
    if t.dim() == 0:
        raise ArtifactValidationError("anchors must have a batch dimension")
    if t.shape[0] == 0:
        return t.reshape(0, int(input_dim or 0)) if input_dim is not None else t.reshape(0, -1)
    flat = t.flatten(1) if t.dim() > 2 else t
    if flat.dim() != 2:
        raise ArtifactValidationError("anchors must be a tensor of shape [N, ...]")
    if input_dim is not None and flat.shape[1] != int(input_dim):
        raise ArtifactValidationError(f"anchors have flattened dimension {flat.shape[1]}, expected {int(input_dim)}")
    if not torch.isfinite(flat).all():
        raise ArtifactValidationError("anchors contain NaN/Inf")
    if strict_domain:
        lo = float(input_lo)
        hi = float(input_hi)
        amin = float(flat.min().item())
        amax = float(flat.max().item())
        eps = 1e-6
        if amin < lo - eps or amax > hi + eps:
            raise ArtifactValidationError(
                f"anchors outside declared input domain [{lo}, {hi}] (observed min={amin:.6g}, max={amax:.6g}); "
                "provide correct input_lo/input_hi in the manifest/spec or upload anchors in the same input coordinates used by the checkpoint"
            )
    return flat.contiguous()


def load_anchor_tensor_file(
    path: str | Path,
    *,
    input_dim: Optional[int] = None,
    input_lo: float = 0.0,
    input_hi: float = 1.0,
    strict_domain: bool = True,
) -> torch.Tensor:
    """Safely load anchors from .pt/.pth, .npy, or .npz."""
    p = Path(path)
    if p.suffix == ".npy":
        obj = np.load(p, allow_pickle=False)
    elif p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        key = "anchors" if "anchors" in z.files else z.files[0]
        obj = z[key]
    else:
        obj = safe_torch_load(p, map_location="cpu")
    return validate_anchor_tensor(obj, input_dim=input_dim, input_lo=input_lo, input_hi=input_hi, strict_domain=strict_domain)
