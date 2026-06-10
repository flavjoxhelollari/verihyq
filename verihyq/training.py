from __future__ import annotations

import time
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _autocast_context(device: torch.device, enabled: bool):
    try:
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    except Exception:
        from torch.cuda.amp import autocast
        return autocast(enabled=enabled)


def _grad_scaler(device: torch.device, enabled: bool):
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except Exception:
        from torch.cuda.amp import GradScaler
        return GradScaler(enabled=enabled)


def _macro_metrics(y_true, y_pred, num_classes: int) -> tuple[float, float]:
    recalls = []
    f1s = []
    for c in range(int(num_classes)):
        tp = sum((yt == c and yp == c) for yt, yp in zip(y_true, y_pred))
        fp = sum((yt != c and yp == c) for yt, yp in zip(y_true, y_pred))
        fn = sum((yt == c and yp != c) for yt, yp in zip(y_true, y_pred))
        support = sum(yt == c for yt in y_true)
        recall = tp / max(support, 1)
        precision = tp / max(tp + fp, 1)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        recalls.append(recall)
        f1s.append(f1)
    return float(sum(recalls) / max(len(recalls), 1)), float(sum(f1s) / max(len(f1s), 1))


def evaluate(model, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device).long()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            pred = logits.argmax(dim=1)
            total += y.numel()
            correct += (pred == y).sum().item()
            loss_sum += float(loss.item()) * y.numel()
            y_true.extend(y.detach().cpu().tolist())
            y_pred.extend(pred.detach().cpu().tolist())
    acc = correct / max(total, 1)
    num_classes = int(getattr(model, 'cfg').num_classes) if hasattr(model, 'cfg') else (max(y_true) + 1 if y_true else 1)
    bal, macro_f1 = _macro_metrics(y_true, y_pred, num_classes)
    return {"loss": loss_sum / max(total, 1), "accuracy": acc, "balanced_accuracy": bal, "macro_f1": macro_f1}


def train_one_model(model, train_loader, val_loader, device, cfg: Dict, verbose: bool = True) -> Tuple[torch.nn.Module, Dict]:
    epochs = int(cfg["training"].get("epochs", 10))
    lr = float(cfg["training"].get("lr", 1e-3))
    wd = float(cfg["training"].get("weight_decay", 0.0))
    amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    patience = int(cfg["training"].get("early_stop_patience", 5))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    scaler = _grad_scaler(device, amp)

    best_state = None
    best_val = -1.0
    best_epoch = 0
    no_improve = 0
    history = []
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        correct = 0
        loss_sum = 0.0
        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device).long()
            opt.zero_grad(set_to_none=True)
            with _autocast_context(device, amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            pred = logits.detach().argmax(dim=1)
            total += y.numel()
            correct += (pred == y).sum().item()
            loss_sum += float(loss.detach().item()) * y.numel()
        sched.step()
        train_metrics = {"loss": loss_sum / max(total, 1), "accuracy": correct / max(total, 1)}
        val_metrics = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": train_metrics["loss"], "train_acc": train_metrics["accuracy"], "val_loss": val_metrics["loss"], "val_acc": val_metrics["accuracy"], "val_macro_f1": val_metrics["macro_f1"]}
        history.append(row)
        if verbose:
            print(f"epoch={epoch:03d} train_acc={train_metrics['accuracy']:.4f} val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f}", flush=True)
        score = float(val_metrics["balanced_accuracy"])
        if score > best_val:
            best_val = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            if verbose:
                print(f"early stop at epoch {epoch}; best epoch {best_epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.time() - start
    return model, {"best_val_balanced_acc": float(best_val), "best_val_acc": float(best_val), "best_epoch": int(best_epoch), "elapsed_sec": float(elapsed), "history": history}
