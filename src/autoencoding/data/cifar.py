from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from ..config import Config, ResolvedPaths

logger = logging.getLogger(__name__)


class RemappedSubset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, base: Dataset[tuple[torch.Tensor, int]], indices: list[int], label_map: dict[int, int]):
        self.base = base
        self.indices = indices
        self.label_map = label_map

        targets: list[int] = []
        for i in indices:
            _, y = base[i]
            if not isinstance(y, int):
                raise TypeError("数据集标签类型异常：期望 int")
            if y not in label_map:
                raise ValueError("过滤后的样本出现未映射的标签，说明过滤/映射逻辑有误")
            targets.append(label_map[y])
        self.targets = targets

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        x, y = self.base[self.indices[idx]]
        if not isinstance(y, int):
            raise TypeError("数据集标签类型异常：期望 int")
        if y not in self.label_map:
            raise ValueError("样本标签未在 label_map 中，说明过滤/映射逻辑有误")
        return x, self.label_map[y]


def _ensure_rw_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if not os.access(path, os.R_OK | os.W_OK):
        raise PermissionError(f"数据目录不可读写：{str(path)!r}")


def _parse_subset_classes(
    dataset_name: str, subset_classes: list[Any] | None, all_class_names: list[str]
) -> list[int]:
    if subset_classes is None:
        if dataset_name == "cifar10":
            return list(range(10))
        raise ValueError("dataset=cifar100 时必须提供 data.subset_classes（长度必须为 10）")

    if len(subset_classes) != 10:
        raise ValueError(f"data.subset_classes 长度必须为 10，当前={len(subset_classes)}")

    selected: list[int] = []
    for item in subset_classes:
        if isinstance(item, int):
            if not (0 <= item < len(all_class_names)):
                raise ValueError(f"类别 index 越界：{item}，有效范围=[0,{len(all_class_names)-1}]")
            selected.append(item)
        elif isinstance(item, str):
            if item not in all_class_names:
                raise ValueError(f"未知类别名：{item!r}，可选：{all_class_names}")
            selected.append(all_class_names.index(item))
        else:
            raise TypeError("data.subset_classes 仅允许 int 或 str")

    if len(set(selected)) != 10:
        raise ValueError("data.subset_classes 出现重复类别，必须是 10 个互不重复的类别")

    if dataset_name == "cifar10" and set(selected) != set(range(10)):
        raise ValueError("dataset=cifar10 时若提供 data.subset_classes，必须包含其全部 10 类（只是重排）")

    return selected


def _make_label_map(selected: list[int]) -> dict[int, int]:
    return {orig: new for new, orig in enumerate(selected)}


def _filter_indices(targets: list[int], selected_set: set[int]) -> list[int]:
    return [i for i, t in enumerate(targets) if t in selected_set]


def _stratified_split_indices(y: list[int], val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    per_class: dict[int, list[int]] = {}
    for idx, label in enumerate(y):
        per_class.setdefault(label, []).append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []

    rng = random.Random(seed)
    for c in sorted(per_class.keys()):
        cls = per_class[c]
        rng.shuffle(cls)
        n = len(cls)
        n_val = int(n * val_ratio)
        if n_val <= 0 or n_val >= n:
            raise ValueError(
                f"分层切分失败：类别 {c} 样本数={n}，val_ratio={val_ratio} 导致 val 或 train 为空"
            )
        val_idx.extend(cls[:n_val])
        train_idx.extend(cls[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


@dataclass(frozen=True)
class CIFARSplits:
    train: Dataset[tuple[torch.Tensor, int]]
    val: Dataset[tuple[torch.Tensor, int]]
    test: Dataset[tuple[torch.Tensor, int]]
    class_mapping: dict[str, Any]
    split_counts: dict[str, dict[int, int]]


def build_cifar_splits(cfg: Config, paths: ResolvedPaths) -> CIFARSplits:
    dataset_name = cfg.get("data.dataset")
    data_root = Path(cfg.get("data.root"))
    _ensure_rw_dir(data_root)

    tfm = transforms.ToTensor()

    if dataset_name == "cifar10":
        train_base = datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=tfm)
        test_base = datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=tfm)
    else:
        train_base = datasets.CIFAR100(root=str(data_root), train=True, download=True, transform=tfm)
        test_base = datasets.CIFAR100(root=str(data_root), train=False, download=True, transform=tfm)

    all_class_names: list[str] = list(getattr(train_base, "classes"))
    subset_classes = cfg.raw.get("data", {}).get("subset_classes")
    selected = _parse_subset_classes(dataset_name, subset_classes, all_class_names)
    label_map = _make_label_map(selected)

    selected_set = set(selected)
    train_indices = _filter_indices(list(getattr(train_base, "targets")), selected_set)
    test_indices = _filter_indices(list(getattr(test_base, "targets")), selected_set)

    train_filtered = RemappedSubset(train_base, train_indices, label_map)
    test_filtered = RemappedSubset(test_base, test_indices, label_map)

    val_ratio = float(cfg.get("split.val_ratio"))
    seed = int(cfg.get("split.seed"))
    split_train_idx, split_val_idx = _stratified_split_indices(train_filtered.targets, val_ratio, seed)

    train_ds = torch.utils.data.Subset(train_filtered, split_train_idx)
    val_ds = torch.utils.data.Subset(train_filtered, split_val_idx)
    test_ds = test_filtered

    split_counts: dict[str, dict[int, int]] = {"train": {}, "val": {}, "test": {}}
    for split_name, y in [
        ("train", [train_filtered.targets[i] for i in split_train_idx]),
        ("val", [train_filtered.targets[i] for i in split_val_idx]),
        ("test", test_filtered.targets),
    ]:
        counts: dict[int, int] = {c: 0 for c in range(10)}
        for t in y:
            counts[int(t)] += 1
        if any(v <= 0 for v in counts.values()):
            raise ValueError(f"{split_name} 中存在样本数为 0 的类别，分层切分逻辑有误或 val_ratio 不合理")
        split_counts[split_name] = counts

    class_mapping: dict[str, Any] = {
        "dataset": dataset_name,
        "selected_orig_indices": selected,
        "orig_to_new": {str(k): int(v) for k, v in label_map.items()},
        "new_to_orig": {str(int(v)): int(k) for k, v in label_map.items()},
        "new_to_orig_name": {str(i): all_class_names[orig] for i, orig in enumerate(selected)},
    }

    paths.class_mapping_json.parent.mkdir(parents=True, exist_ok=True)
    with paths.class_mapping_json.open("w", encoding="utf-8") as f:
        json.dump(class_mapping, f, ensure_ascii=False, indent=2)
    with paths.split_counts_json.open("w", encoding="utf-8") as f:
        json.dump(
            {k: {str(c): int(n) for c, n in v.items()} for k, v in split_counts.items()},
            f,
            ensure_ascii=False,
            indent=2,
        )

    logger.info("类别映射已保存：%s", str(paths.class_mapping_json))
    logger.info("划分统计已保存：%s", str(paths.split_counts_json))
    logger.info(
        "数据规模：train=%d val=%d test=%d",
        len(train_ds),
        len(val_ds),
        len(test_ds),
    )
    return CIFARSplits(train=train_ds, val=val_ds, test=test_ds, class_mapping=class_mapping, split_counts=split_counts)


def build_dataloaders(
    cfg: Config, splits: CIFARSplits
) -> tuple[DataLoader[tuple[torch.Tensor, int]], DataLoader[tuple[torch.Tensor, int]], DataLoader[tuple[torch.Tensor, int]]]:
    batch_size = int(cfg.get("loader.batch_size"))
    num_workers = int(cfg.get("loader.num_workers"))
    seed = int(cfg.get("split.seed"))

    # MPS 不支持 pin_memory，只在 CUDA 上启用
    device_str = str(cfg.get("runtime.device"))
    pin_memory = device_str == "cuda"

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        splits.train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=g,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        splits.val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        splits.test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
