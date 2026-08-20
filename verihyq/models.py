from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .statevector import (
    apply_cnot,
    apply_single_qubit_gate,
    initial_zero_state,
    measurement_probs,
    mix_with_uniform,
    ry_matrix,
    rz_matrix,
    sample_z_expectations_from_probs,
    z_expectations,
)
from .bounds import assemble_constants
from .utils import spectral_norm_matrix
from .manifest import (
    ArtifactValidationError,
    load_checkpoint_payload,
    validate_state_dict_against_model,
)


@dataclass
class ModelConfig:
    input_dim: int
    input_channels: int
    image_size: int
    n_qubits: int = 4
    depth: int = 2
    hidden_dim: int = 256
    num_classes: int = 2
    angle_scale: float = 1.57079632679
    architecture: str = "mlp"


class FeatureMap(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.architecture == "linear":
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(cfg.input_dim, cfg.n_qubits), nn.Tanh())
        elif cfg.architecture == "mlp":
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(cfg.input_dim, cfg.hidden_dim),
                nn.Tanh(),
                nn.Linear(cfg.hidden_dim, cfg.n_qubits),
                nn.Tanh(),
            )
        else:
            raise ValueError(f"Unsupported architecture: {cfg.architecture}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cfg.angle_scale * self.net(x)

    def lipschitz_upper(self) -> float:
        prod = abs(float(self.cfg.angle_scale))
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                prod *= spectral_norm_matrix(m.weight)
        return float(prod)


class TorchPQC(nn.Module):
    def __init__(self, n_qubits: int, depth: int):
        super().__init__()
        self.n_qubits = int(n_qubits)
        self.depth = int(depth)
        self.weights = nn.Parameter(0.15 * torch.randn(self.depth, self.n_qubits, 3))

    def forward_state(self, angles: torch.Tensor) -> torch.Tensor:
        bsz = angles.shape[0]
        n = self.n_qubits
        state = initial_zero_state(bsz, n, angles.device, angles.dtype)
        for w in range(n):
            state = apply_single_qubit_gate(state, ry_matrix(angles[:, w]), w, n)
        for layer in range(self.depth):
            for w in range(n):
                state = apply_single_qubit_gate(state, ry_matrix(self.weights[layer, w, 0]), w, n)
                state = apply_single_qubit_gate(state, rz_matrix(self.weights[layer, w, 1]), w, n)
                state = apply_single_qubit_gate(state, ry_matrix(self.weights[layer, w, 2]), w, n)
            if n > 1:
                for w in range(n - 1):
                    state = apply_cnot(state, w, w + 1, n)
                state = apply_cnot(state, n - 1, 0, n)
        return state

    def expectations(self, angles: torch.Tensor, eta: float = 1.0) -> torch.Tensor:
        state = self.forward_state(angles)
        return float(eta) * z_expectations(state, self.n_qubits)

    def measurement_probs(self, angles: torch.Tensor, eta: float = 1.0) -> torch.Tensor:
        state = self.forward_state(angles)
        probs = measurement_probs(state)
        if eta < 1.0:
            probs = mix_with_uniform(probs, eta=float(eta))
        return probs


class HybridQMLClassifier(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.feature = FeatureMap(cfg)
        self.pqc = TorchPQC(cfg.n_qubits, cfg.depth)
        self.readout = nn.Linear(cfg.n_qubits, cfg.num_classes)

    def forward(self, x: torch.Tensor, noise_eta: float = 1.0) -> torch.Tensor:
        angles = self.feature(x)
        z = self.pqc.expectations(angles, eta=noise_eta)
        return self.readout(z)

    @torch.no_grad()
    def label_probs(self, x: torch.Tensor, noise_eta: float = 1.0) -> torch.Tensor:
        return F.softmax(self.forward(x, noise_eta=noise_eta), dim=1)

    @torch.no_grad()
    def label_probs_finite_shot(self, x: torch.Tensor, shots: int, noise_eta: float = 1.0) -> torch.Tensor:
        angles = self.feature(x)
        probs_bits = self.pqc.measurement_probs(angles, eta=noise_eta)
        z_hat = sample_z_expectations_from_probs(probs_bits, self.cfg.n_qubits, shots=int(shots))
        return F.softmax(self.readout(z_hat), dim=1)

    def constants(
        self,
        noise_eta: float = 1.0,
        encoder_mode: str = "pure_state_tight",
        softmax_mode: str = "tight",
    ) -> Dict[str, float]:
        """Certified constants for the audit chain (see verihyq.bounds).

        The feature map folds the angle scale alpha into L_feature
        (lipschitz_upper multiplies by angle_scale), so alpha=1.0 is passed
        to assemble_constants. The reference state is |0...0>, a pure
        product state, so encoder_mode='pure_state_tight' is sound; pass
        'legacy_sqrtd' to reproduce the looser draft constants.
        """
        return assemble_constants(
            l_feature=self.feature.lipschitz_upper(),
            n_qubits=self.cfg.n_qubits,
            num_classes=self.cfg.num_classes,
            l_readout=spectral_norm_matrix(self.readout.weight),
            eta=float(noise_eta),
            alpha=1.0,
            encoder_mode=encoder_mode,
            softmax_mode=softmax_mode,
            depth=self.cfg.depth,
        )

    def clone(self):
        return copy.deepcopy(self)


def make_model_from_meta(meta: Dict, model_cfg: Dict, n_qubits: int, depth: int) -> HybridQMLClassifier:
    cfg = ModelConfig(
        input_dim=int(meta["input_dim"]),
        input_channels=int(meta.get("input_channels", 1)),
        image_size=int(meta.get("image_size", meta["input_dim"])),
        n_qubits=int(n_qubits),
        depth=int(depth),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        num_classes=int(meta.get("num_classes", model_cfg.get("readout_classes", 2))),
        angle_scale=float(model_cfg.get("angle_scale", 1.57079632679)),
        architecture=str(model_cfg.get("architecture", "mlp")),
    )
    return HybridQMLClassifier(cfg)


def checkpoint_payload(model: HybridQMLClassifier, meta: Dict, train_info: Dict) -> Dict:
    """Tensor-only checkpoint payload accepted by the safe loader.

    The optional manifest fields make uploaded artifacts self-describing without
    requiring arbitrary Python objects.  ``torch.save`` is still used for local
    experiments, but loading is done with ``weights_only=True`` by
    :func:`load_checkpoint_model`.
    """
    arch_id = f"torch_{model.cfg.architecture}_ry_statevector_linear_softmax"
    dataset_meta = dict(meta or {})
    dataset_meta.setdefault("input_lo", 0.0)
    dataset_meta.setdefault("input_hi", 1.0)
    return {
        "schema_version": "verihyq-checkpoint-v1",
        "architecture_id": arch_id,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": {**model.cfg.__dict__, "architecture_id": arch_id},
        "dataset_meta": dataset_meta,
        "train_info": dict(train_info or {}),
        "manifest": {
            "schema_version": "verihyq-manifest-v1",
            "architecture_id": arch_id,
            "dataset_name": dataset_meta.get("name", "unknown"),
            "input_shape": [model.cfg.input_channels, model.cfg.image_size, model.cfg.image_size],
            "input_dim": model.cfg.input_dim,
            "num_classes": model.cfg.num_classes,
            "n_qubits": model.cfg.n_qubits,
            "depth": model.cfg.depth,
            "angle_scale": model.cfg.angle_scale,
        },
    }


def load_checkpoint_model(path: str, device: torch.device) -> tuple[HybridQMLClassifier, Dict]:
    """Safely load and structurally validate a VeriHyQ checkpoint.

    This does not execute arbitrary pickle code.  Legacy ``.pt`` files are
    loaded with ``weights_only=True``; safetensors bundles are supported when
    the optional dependency is installed.
    """
    ckpt = load_checkpoint_payload(path, map_location=device)
    cfg = ModelConfig(**{k: ckpt["model_config"][k] for k in ModelConfig.__dataclass_fields__.keys()})
    model = HybridQMLClassifier(cfg).to(device)
    validate_state_dict_against_model(ckpt["state_dict"], model)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, ckpt
