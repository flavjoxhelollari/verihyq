from __future__ import annotations

import torch
import torch.nn.functional as F


def tv_torch(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.abs(p - q).sum(dim=1)


def project_l2(delta: torch.Tensor, radius: float) -> torch.Tensor:
    flat = delta.reshape(delta.shape[0], -1)
    norm = flat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    factor = torch.clamp(float(radius) / norm, max=1.0)
    return (flat * factor).reshape_as(delta)


def random_l2_delta_like(x: torch.Tensor, radius: float) -> torch.Tensor:
    d = torch.randn_like(x)
    flat = d.reshape(d.shape[0], -1)
    norm = flat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    u = torch.rand(x.shape[0], 1, device=x.device, dtype=x.dtype)
    scale = float(radius) * u.pow(1.0 / flat.shape[1])
    return (flat / norm * scale).reshape_as(x)


@torch.no_grad()
def random_search_tv(model, x: torch.Tensor, radius: float, trials: int = 128) -> torch.Tensor:
    model.eval()
    p0 = model.label_probs(x)
    best = torch.zeros(x.shape[0], device=x.device)
    for _ in range(trials):
        delta = random_l2_delta_like(x, radius)
        x_adv = torch.clamp(x + delta, 0.0, 1.0)
        p = model.label_probs(x_adv)
        best = torch.maximum(best, tv_torch(p0, p))
    return best


def pgd_max_tv(model, x: torch.Tensor, radius: float, steps: int = 40, restarts: int = 3, step_scale: float = 2.5) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        p0 = model.label_probs(x).detach()
    best = torch.zeros(x.shape[0], device=x.device)
    step = float(radius) * step_scale / max(steps, 1)
    for _ in range(restarts):
        delta = random_l2_delta_like(x, radius).detach()
        for _ in range(steps):
            delta.requires_grad_(True)
            p = F.softmax(model(torch.clamp(x + delta, 0.0, 1.0)), dim=1)
            loss = tv_torch(p0, p).sum()
            grad = torch.autograd.grad(loss, delta, only_inputs=True)[0]
            gflat = grad.reshape(grad.shape[0], -1)
            gnorm = gflat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            delta = delta.detach() + step * (gflat / gnorm).reshape_as(delta)
            delta = project_l2(delta, radius).detach()
        with torch.no_grad():
            p = model.label_probs(torch.clamp(x + delta, 0.0, 1.0))
            best = torch.maximum(best, tv_torch(p0, p))
    return best


def pgd_classification_accuracy(model, loader, device: torch.device, radius: float, steps: int = 40, restarts: int = 1) -> float:
    total = 0
    correct = 0
    for x, y in loader:
        x = x.to(device)
        y = torch.as_tensor(y, device=device).long()
        # maximize CE loss.
        best_delta = torch.zeros_like(x)
        best_loss = torch.full((x.shape[0],), -1e9, device=device)
        step = radius * 2.5 / max(steps, 1)
        for _ in range(restarts):
            delta = random_l2_delta_like(x, radius).detach()
            for _ in range(steps):
                delta.requires_grad_(True)
                logits = model(torch.clamp(x + delta, 0.0, 1.0))
                loss = F.cross_entropy(logits, y, reduction='sum')
                grad = torch.autograd.grad(loss, delta, only_inputs=True)[0]
                gflat = grad.reshape(grad.shape[0], -1)
                gnorm = gflat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
                delta = delta.detach() + step * (gflat / gnorm).reshape_as(delta)
                delta = project_l2(delta, radius).detach()
            with torch.no_grad():
                losses = F.cross_entropy(model(torch.clamp(x + delta, 0, 1)), y, reduction='none')
                mask = losses > best_loss
                best_loss[mask] = losses[mask]
                best_delta[mask] = delta[mask]
        with torch.no_grad():
            pred = model(torch.clamp(x + best_delta, 0, 1)).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / max(total, 1)
