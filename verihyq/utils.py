from __future__ import annotations

import datetime as _dt
import json
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def load_yaml(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False


def get_device(device_cfg: str = "auto") -> torch.device:
    if str(device_cfg).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


class EnhancedJSONEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if is_dataclass(obj):
            return asdict(obj)
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        return super().default(obj)


def save_json(obj: Any, path: str | os.PathLike) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, cls=EnhancedJSONEncoder)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def spectral_norm_matrix(w: torch.Tensor) -> float:
    with torch.no_grad():
        w2 = w.detach().float().reshape(w.shape[0], -1).cpu()
        try:
            return float(torch.linalg.matrix_norm(w2, ord=2).item())
        except Exception:
            return float(torch.linalg.svdvals(w2)[0].item())


def pass_warn_fail(value: float, tau: float, warn_factor: float = 1.15) -> str:
    value = float(value)
    tau = float(tau)
    if value <= tau:
        return "PASS"
    if value <= warn_factor * tau:
        return "WARN"
    return "FAIL"


def total_variation_np(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum(axis=-1))


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def print_header(title: str) -> None:
    print("\n" + "=" * 100, flush=True)
    print(title, flush=True)
    print("=" * 100, flush=True)
