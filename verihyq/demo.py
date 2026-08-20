"""Small deterministic artifacts for the public VeriHyQ checker demo."""
from __future__ import annotations

from pathlib import Path

import torch

from .models import ModelConfig, HybridQMLClassifier, checkpoint_payload


def create_demo_checkpoint(path: str | Path) -> Path:
    """Create a tiny deterministic, tensor-only VeriHyQ checkpoint.

    The demo is not a trained benchmark model and is intentionally labelled as
    such in the UI. It exists only so visitors can exercise the certificate
    workflow without uploading a file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    cfg = ModelConfig(
        input_dim=4,
        input_channels=1,
        image_size=2,
        n_qubits=4,
        depth=2,
        hidden_dim=8,
        num_classes=2,
        angle_scale=1.0,
        architecture="mlp",
    )
    model = HybridQMLClassifier(cfg)
    payload = checkpoint_payload(
        model,
        {
            "name": "demo_synthetic",
            "input_dim": 4,
            "input_channels": 1,
            "image_size": 2,
            "num_classes": 2,
            "input_lo": 0.0,
            "input_hi": 1.0,
        },
        {"seed": 7, "note": "synthetic public checker demo; not a benchmark result"},
    )
    torch.save(payload, path)
    return path


def demo_anchors(n: int = 16) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(17)
    return torch.rand((int(n), 4), generator=g)
