from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset, random_split

from .utils import set_seed


@dataclass
class DatasetMeta:
    name: str
    display_name: str
    input_dim: int
    input_channels: int
    image_size: int
    num_classes: int
    class_values: List[int]
    train_size: int
    val_size: int
    test_size: int
    family: str


class RemapDataset(Dataset):
    """Generic class remapper for binary and multiclass torchvision datasets."""

    def __init__(self, base: Dataset, class_values: Sequence[int]):
        self.base = base
        self.class_values = [int(c) for c in class_values]
        self.class_to_new = {c: i for i, c in enumerate(self.class_values)}
        self.indices: List[int] = []
        self.targets: List[int] = []
        raw_targets = getattr(base, "targets", None)
        if raw_targets is None:
            raw_targets = getattr(base, "labels", None)
        if raw_targets is None:
            raw_targets = [base[i][1] for i in range(len(base))]
        if torch.is_tensor(raw_targets):
            raw_targets = raw_targets.cpu().numpy().tolist()
        for i, y in enumerate(raw_targets):
            y_int = int(y)
            if y_int in self.class_to_new:
                self.indices.append(i)
                self.targets.append(self.class_to_new[y_int])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        x, _ = self.base[self.indices[idx]]
        return x, int(self.targets[idx])


class TargetSubset(Dataset):
    """Subset that exposes remapped targets for balanced sampling."""

    def __init__(self, ds: Dataset, indices: Sequence[int], targets: Sequence[int]):
        self.ds = ds
        self.indices = list(map(int, indices))
        self.targets = [int(targets[i]) for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.ds[self.indices[idx]]


def _targets_of(ds: Dataset) -> np.ndarray:
    if hasattr(ds, "targets"):
        return np.asarray(getattr(ds, "targets"), dtype=int)
    return np.asarray([int(ds[i][1]) for i in range(len(ds))], dtype=int)


def balanced_subset(ds: Dataset, per_class: int | None, seed: int) -> Dataset:
    if per_class is None:
        return ds
    y = _targets_of(ds)
    rng = np.random.default_rng(int(seed))
    chosen: List[int] = []
    for c in sorted(np.unique(y).tolist()):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        chosen.extend(idx[: min(int(per_class), len(idx))].tolist())
    rng.shuffle(chosen)
    return TargetSubset(ds, chosen, y)


def _default_real_spec(name: str) -> Tuple[str, List[int], int, int]:
    specs = {
        "mnist38": ("mnist", [3, 8], 1, 28),
        "mnist358": ("mnist", [3, 5, 8], 1, 28),
        "mnist0345": ("mnist", [0, 3, 4, 5], 1, 28),
        "fashion_top_shirt": ("fashionmnist", [0, 6], 1, 28),
        "fashion_3class": ("fashionmnist", [0, 2, 6], 1, 28),
        "cifar10_catdog": ("cifar10", [3, 5], 3, 32),
        "cifar10_air_auto_bird": ("cifar10", [0, 1, 2], 3, 32),
    }
    if name not in specs:
        raise ValueError(f"Unknown dataset '{name}'. Provide family/classes in the config or use a supported name.")
    return specs[name]


def _make_transforms(family: str, train: bool):
    import torchvision.transforms as T

    if family in {"mnist", "fashionmnist"}:
        return T.Compose([T.ToTensor()])
    if family == "cifar10":
        if train:
            return T.Compose([T.RandomHorizontalFlip(), T.ToTensor()])
        return T.Compose([T.ToTensor()])
    raise ValueError(f"Unsupported torchvision family: {family}")


def _load_torchvision_family(family: str, data_dir: str, train: bool, transform):
    import torchvision

    if family == "mnist":
        return torchvision.datasets.MNIST(data_dir, train=train, download=True, transform=transform)
    if family == "fashionmnist":
        return torchvision.datasets.FashionMNIST(data_dir, train=train, download=True, transform=transform)
    if family == "cifar10":
        return torchvision.datasets.CIFAR10(data_dir, train=train, download=True, transform=transform)
    raise ValueError(f"Unsupported torchvision family: {family}")


def make_synthetic_dataset(
    num_classes: int,
    n_per_class: int,
    input_dim: int,
    seed: int,
    noise: float = 0.18,
    as_image: bool = True,
) -> TensorDataset:
    """Offline separable dataset for smoke tests. Values are clipped to [0,1]."""
    rng = np.random.default_rng(int(seed))
    centers = rng.uniform(0.2, 0.8, size=(int(num_classes), int(input_dim))).astype("float32")
    xs, ys = [], []
    for c in range(int(num_classes)):
        x = centers[c][None, :] + float(noise) * rng.normal(size=(int(n_per_class), int(input_dim))).astype("float32")
        x = np.clip(x, 0.0, 1.0)
        xs.append(x)
        ys.append(np.full(int(n_per_class), c, dtype="int64"))
    x_all = torch.tensor(np.concatenate(xs, axis=0), dtype=torch.float32)
    y_all = torch.tensor(np.concatenate(ys, axis=0), dtype=torch.long)
    perm = torch.randperm(x_all.shape[0], generator=torch.Generator().manual_seed(int(seed)))
    x_all, y_all = x_all[perm], y_all[perm]
    if as_image:
        side = int(np.sqrt(input_dim))
        if side * side == input_dim:
            x_all = x_all.reshape(-1, 1, side, side)
    return TensorDataset(x_all, y_all)


def load_dataset_pair(cfg: Dict, dataset_cfg: Dict, seed: int) -> Tuple[Dataset, Dataset, Dict]:
    name = str(dataset_cfg["name"])
    family = str(dataset_cfg.get("family", "auto"))
    data_dir = str(cfg.get("data_dir", "./data"))

    if name.startswith("synthetic") or family == "synthetic":
        num_classes = int(dataset_cfg.get("num_classes", 3 if "k3" in name or "3" in name else 2))
        input_dim = int(dataset_cfg.get("input_dim", 64))
        n_train = int(dataset_cfg.get("train_subset_per_class", dataset_cfg.get("n_train_per_class", 128)))
        n_test = int(dataset_cfg.get("test_subset_per_class", dataset_cfg.get("n_test_per_class", 64)))
        train_ds = make_synthetic_dataset(num_classes, n_train, input_dim, seed=seed, noise=float(dataset_cfg.get("noise", 0.18)))
        test_ds = make_synthetic_dataset(num_classes, n_test, input_dim, seed=seed + 10_000, noise=float(dataset_cfg.get("noise", 0.18)))
        side = int(np.sqrt(input_dim))
        image_size = side if side * side == input_dim else input_dim
        meta = {
            "name": name,
            "display_name": dataset_cfg.get("display_name", name),
            "family": "synthetic",
            "input_channels": 1,
            "image_size": image_size,
            "input_dim": input_dim,
            "num_classes": num_classes,
            "class_values": list(range(num_classes)),
        }
        return train_ds, test_ds, meta

    if family == "auto":
        family, class_values, channels, image_size = _default_real_spec(name)
    else:
        class_values = [int(c) for c in dataset_cfg.get("classes", [])]
        if not class_values:
            _, class_values, _, _ = _default_real_spec(name)
        channels = int(dataset_cfg.get("input_channels", 3 if family == "cifar10" else 1))
        image_size = int(dataset_cfg.get("image_size", 32 if family == "cifar10" else 28))

    train_base = _load_torchvision_family(family, data_dir, True, _make_transforms(family, True))
    test_base = _load_torchvision_family(family, data_dir, False, _make_transforms(family, False))
    train_remap = RemapDataset(train_base, class_values)
    test_remap = RemapDataset(test_base, class_values)
    train_ds = balanced_subset(train_remap, dataset_cfg.get("train_subset_per_class"), seed)
    test_ds = balanced_subset(test_remap, dataset_cfg.get("test_subset_per_class"), seed + 1000)
    meta = {
        "name": name,
        "display_name": dataset_cfg.get("display_name", name),
        "family": family,
        "input_channels": channels,
        "image_size": image_size,
        "input_dim": channels * image_size * image_size,
        "num_classes": len(class_values),
        "class_values": class_values,
    }
    return train_ds, test_ds, meta


def make_loaders(cfg: Dict, dataset_cfg: Dict, seed: int):
    set_seed(seed)
    batch_size = int(cfg["training"].get("batch_size", 128))
    val_fraction = float(cfg["training"].get("val_fraction", 0.15))
    num_workers = int(cfg.get("num_workers", 2))
    train_ds_raw, test_ds, meta = load_dataset_pair(cfg, dataset_cfg, seed)

    n_total = len(train_ds_raw)
    n_val = max(1, int(val_fraction * n_total))
    n_train = max(1, n_total - n_val)
    if n_train + n_val > n_total:
        n_val = n_total - n_train
    train_ds, val_ds = random_split(train_ds_raw, [n_train, n_val], generator=torch.Generator().manual_seed(int(seed)))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    meta.update({"train_size": len(train_ds), "val_size": len(val_ds), "test_size": len(test_ds)})
    return train_loader, val_loader, test_loader, meta


def collect_loader_tensors(loader: DataLoader, device: torch.device, max_items: int | None = None):
    xs, ys = [], []
    n = 0
    for x, y in loader:
        xs.append(x)
        ys.append(torch.as_tensor(y).long())
        n += x.shape[0]
        if max_items is not None and n >= int(max_items):
            break
    x = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    if max_items is not None:
        x = x[: int(max_items)]
        y = y[: int(max_items)]
    return x.to(device), y.to(device)
