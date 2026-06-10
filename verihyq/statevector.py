from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import torch


def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float64, torch.complex128):
        return torch.complex128
    return torch.complex64


def initial_zero_state(batch: int, n_qubits: int, device: torch.device, dtype: torch.dtype = torch.float32):
    cdtype = _complex_dtype(dtype)
    dim = 2 ** n_qubits
    state = torch.zeros(batch, dim, dtype=cdtype, device=device)
    state[:, 0] = 1.0 + 0.0j
    return state


def ry_matrix(theta: torch.Tensor):
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    z = torch.zeros_like(c)
    return torch.stack([
        torch.stack([c, -s], dim=-1),
        torch.stack([s, c], dim=-1),
    ], dim=-2).to(_complex_dtype(theta.dtype))


def rz_matrix(theta: torch.Tensor):
    cdtype = _complex_dtype(theta.dtype)
    exp_neg = torch.exp(-0.5j * theta.to(cdtype))
    exp_pos = torch.exp(0.5j * theta.to(cdtype))
    z = torch.zeros_like(exp_neg)
    return torch.stack([
        torch.stack([exp_neg, z], dim=-1),
        torch.stack([z, exp_pos], dim=-1),
    ], dim=-2)


def apply_single_qubit_gate(state: torch.Tensor, gate: torch.Tensor, wire: int, n_qubits: int) -> torch.Tensor:
    # state: [B, 2**n], gate: [2,2] or [B,2,2]
    bsz = state.shape[0]
    psi = state.reshape(bsz, *([2] * n_qubits))
    axes = list(range(1, n_qubits + 1))
    target_axis = wire + 1
    perm = [0] + [a for a in axes if a != target_axis] + [target_axis]
    inv_perm = [0] * len(perm)
    for i, p in enumerate(perm):
        inv_perm[p] = i
    psi_p = psi.permute(perm).reshape(bsz, -1, 2)
    if gate.dim() == 2:
        out = torch.einsum('ij,bnj->bni', gate.to(state.dtype), psi_p)
    elif gate.dim() == 3:
        out = torch.einsum('bij,bnj->bni', gate.to(state.dtype), psi_p)
    else:
        raise ValueError('gate must have shape [2,2] or [B,2,2]')
    out = out.reshape(bsz, *([2] * (n_qubits - 1)), 2).permute(inv_perm).reshape(bsz, 2 ** n_qubits)
    return out


@lru_cache(maxsize=128)
def _cnot_perm_tuple(n_qubits: int, control: int, target: int) -> Tuple[int, ...]:
    dim = 2 ** n_qubits
    perm = []
    c_pos = n_qubits - 1 - control
    t_pos = n_qubits - 1 - target
    for j in range(dim):
        if ((j >> c_pos) & 1) == 1:
            perm.append(j ^ (1 << t_pos))
        else:
            perm.append(j)
    return tuple(perm)


def apply_cnot(state: torch.Tensor, control: int, target: int, n_qubits: int) -> torch.Tensor:
    perm = torch.tensor(_cnot_perm_tuple(n_qubits, control, target), device=state.device, dtype=torch.long)
    return state.index_select(dim=1, index=perm)


def z_expectations(state: torch.Tensor, n_qubits: int) -> torch.Tensor:
    probs = (state.real ** 2 + state.imag ** 2)
    dim = 2 ** n_qubits
    vals = []
    idx = torch.arange(dim, device=state.device)
    for w in range(n_qubits):
        bit_pos = n_qubits - 1 - w
        z = torch.where(((idx >> bit_pos) & 1) == 0, 1.0, -1.0).to(probs.dtype)
        vals.append((probs * z[None, :]).sum(dim=1))
    return torch.stack(vals, dim=1)


def measurement_probs(state: torch.Tensor) -> torch.Tensor:
    probs = (state.real ** 2 + state.imag ** 2)
    return probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-12)


def bitstring_z_values(n_qubits: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dim = 2 ** n_qubits
    idx = torch.arange(dim, device=device)
    vals = []
    for w in range(n_qubits):
        bit_pos = n_qubits - 1 - w
        z = torch.where(((idx >> bit_pos) & 1) == 0, 1.0, -1.0).to(dtype)
        vals.append(z)
    return torch.stack(vals, dim=1)  # [dim, n_qubits]


def sample_z_expectations_from_probs(probs: torch.Tensor, n_qubits: int, shots: int) -> torch.Tensor:
    # probs: [B, dim]. Returns [B,n_qubits] sample means of Z expectations.
    bsz, dim = probs.shape
    indices = torch.multinomial(probs, num_samples=shots, replacement=True)
    z_vals = bitstring_z_values(n_qubits, probs.device, probs.dtype)  # [dim,n]
    sampled = z_vals[indices]  # [B,shots,n]
    return sampled.mean(dim=1)


def mix_with_uniform(probs: torch.Tensor, eta: float) -> torch.Tensor:
    dim = probs.shape[1]
    return eta * probs + (1.0 - eta) * torch.full_like(probs, 1.0 / dim)
