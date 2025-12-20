from __future__ import annotations

import json
import logging
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .logging_utils import init_logging


def _get_in(d: dict[str, Any], path: Iterable[str]) -> Any:
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            raise KeyError("缺少配置字段：" + ".".join(path))
        cur = cur[key]
    return cur


def _set_in(d: dict[str, Any], path: Iterable[str], value: Any) -> None:
    cur: Any = d
    keys = list(path)
    for key in keys[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[keys[-1]] = value


@dataclass(frozen=True)
class ResolvedPaths:
    output_dir: Path
    run_log: Path
    config_json: Path
    metrics_json: Path
    ckpt_best: Path
    class_mapping_json: Path
    split_counts_json: Path
    centroids_npy: Path
    centroid_counts_json: Path
    latents_train_npz: Path
    latents_val_npz: Path
    latents_test_npz: Path


class Config:
    def __init__(
        self,
        raw: dict[str, Any],
        *,
        config_path: Path | None = None,
        run_name: str | None = None,
        device_override: str | None = None,
    ) -> None:
        self.raw = deepcopy(raw)
        self.config_path = config_path
        self.run_name = run_name

        if device_override is not None:
            _set_in(self.raw, ["runtime", "device"], device_override)

    @staticmethod
    def load(path: str | os.PathLike[str], *, run_name: str | None = None, device: str | None = None) -> "Config":
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return Config(raw, config_path=config_path, run_name=run_name, device_override=device)

    def get(self, dotted: str) -> Any:
        return _get_in(self.raw, dotted.split("."))

    def output_dir(self) -> Path:
        base = Path(self.get("output.dir"))
        return base / self.run_name if self.run_name else base

    def paths(self) -> ResolvedPaths:
        out = self.output_dir()
        return ResolvedPaths(
            output_dir=out,
            run_log=out / "run.log",
            config_json=out / "config.json",
            metrics_json=out / "metrics.json",
            ckpt_best=out / "ckpt_best.pt",
            class_mapping_json=out / "class_mapping.json",
            split_counts_json=out / "split_counts.json",
            centroids_npy=out / "centroids.npy",
            centroid_counts_json=out / "centroid_counts.json",
            latents_train_npz=out / "latents_train.npz",
            latents_val_npz=out / "latents_val.npz",
            latents_test_npz=out / "latents_test.npz",
        )

    def validate(self) -> None:
        dataset = self.get("data.dataset")
        if dataset not in {"cifar10", "cifar100"}:
            raise ValueError(f"data.dataset 只能是 cifar10 或 cifar100，当前={dataset!r}")

        root = self.get("data.root")
        if not isinstance(root, str) or not root.strip():
            raise ValueError("data.root 必须是非空字符串")

        subset_classes = self.raw.get("data", {}).get("subset_classes")
        if subset_classes is None:
            if dataset != "cifar10":
                raise ValueError("dataset=cifar100 时必须提供 data.subset_classes（长度必须为 10）")
        else:
            if not isinstance(subset_classes, list):
                raise ValueError("data.subset_classes 必须是 list")
            if len(subset_classes) != 10:
                raise ValueError(f"data.subset_classes 长度必须为 10，当前={len(subset_classes)}")

        val_ratio = self.get("split.val_ratio")
        if not isinstance(val_ratio, (int, float)) or not (0.0 < float(val_ratio) < 1.0):
            raise ValueError(f"split.val_ratio 必须在 (0,1)，当前={val_ratio!r}")

        seed = self.get("split.seed")
        if not isinstance(seed, int):
            raise ValueError("split.seed 必须是 int")

        batch_size = self.get("loader.batch_size")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("loader.batch_size 必须是正整数")

        num_workers = self.get("loader.num_workers")
        if not isinstance(num_workers, int) or num_workers < 0:
            raise ValueError("loader.num_workers 必须是非负整数")

        latent_dim = self.get("model.latent_dim")
        if not isinstance(latent_dim, int) or latent_dim <= 0:
            raise ValueError("model.latent_dim 必须是正整数")

        kind = self.raw.get("model", {}).get("kind", "ae")
        if kind not in {"ae", "vae", "label_ae"}:
            raise ValueError("model.kind 只能是 'ae'|'vae'|'label_ae'（不提供则默认为 'ae'）")

        latent_key = self.get("model.latent_key")
        if kind in ("ae", "label_ae"):
            if latent_key != "z":
                raise ValueError(f"{kind} 阶段 model.latent_key 必须为 'z'")
        else:
            if latent_key not in {"z", "mu"}:
                raise ValueError("VAE 阶段 model.latent_key 只能是 'z' 或 'mu'")

        epochs = self.get("train.epochs")
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("train.epochs 必须是正整数")

        lr = self.get("train.lr")
        if not isinstance(lr, (int, float)) or float(lr) <= 0:
            raise ValueError("train.lr 必须是正数")

        if kind == "vae":
            beta = self.raw.get("train", {}).get("beta")
            if beta is None:
                raise ValueError("VAE 训练需要提供 train.beta（KL 权重峰值）")
            if not isinstance(beta, (int, float)) or float(beta) < 0:
                raise ValueError("train.beta 必须是非负数")
            beta_schedule = self.raw.get("train", {}).get("beta_schedule")
            if beta_schedule is not None:
                if not isinstance(beta_schedule, dict):
                    raise ValueError("train.beta_schedule 必须是 dict 或不提供")
                name = beta_schedule.get("name")
                if name not in {"warmup", "sine"}:
                    raise ValueError("train.beta_schedule.name 只能是 'warmup' 或 'sine'")
                if name == "warmup":
                    warmup_epochs = beta_schedule.get("warmup_epochs")
                    if not isinstance(warmup_epochs, int) or warmup_epochs < 0:
                        raise ValueError("train.beta_schedule.warmup_epochs 必须是非负整数")

        scheduler = self.raw.get("train", {}).get("scheduler")
        if scheduler is not None:
            if not isinstance(scheduler, dict):
                raise ValueError("train.scheduler 必须是 dict 或不提供")
            name = scheduler.get("name")
            if name not in {"none", "cosine"}:
                raise ValueError("train.scheduler.name 只能是 'none' 或 'cosine'")
            if name == "cosine":
                t_max = scheduler.get("t_max", epochs)
                if not isinstance(t_max, int) or t_max <= 0:
                    raise ValueError("train.scheduler.t_max 必须是正整数（默认等于 train.epochs）")
                eta_min = scheduler.get("eta_min", 0.0)
                if not isinstance(eta_min, (int, float)) or float(eta_min) < 0:
                    raise ValueError("train.scheduler.eta_min 必须是非负数（默认 0.0）")

        early_stopping = self.raw.get("train", {}).get("early_stopping")
        if early_stopping is not None:
            if not isinstance(early_stopping, dict):
                raise ValueError("train.early_stopping 必须是 dict 或不提供")
            patience = early_stopping.get("patience")
            if not isinstance(patience, int) or patience <= 0:
                raise ValueError("train.early_stopping.patience 必须是正整数")
            min_delta = early_stopping.get("min_delta", 0.0)
            if not isinstance(min_delta, (int, float)) or float(min_delta) < 0:
                raise ValueError("train.early_stopping.min_delta 必须是非负数（默认 0.0）")

        device = self.get("runtime.device")
        if device not in {"cuda", "mps", "cpu"}:
            raise ValueError("runtime.device 只能是 'cuda'|'mps'|'cpu'")
        output_dir = self.output_dir()
        if output_dir.exists() and not output_dir.is_dir():
            raise ValueError(f"output.dir 不是目录：{str(output_dir)!r}")

        centroid_split = self.get("centroid.split")
        if centroid_split not in {"train", "trainval"}:
            raise ValueError("centroid.split 只能是 'train' 或 'trainval'")

        pairs = self.get("hybrid.pairs")
        if not isinstance(pairs, list) or not pairs:
            raise ValueError("hybrid.pairs 必须是非空 list，例如 [[0,1],[2,3]]")
        seen: set[tuple[int, int]] = set()
        for pair in pairs:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(isinstance(x, int) for x in pair)
            ):
                raise ValueError("hybrid.pairs 中每个元素必须是长度为 2 的 int list")
            a, b = pair
            if a == b:
                raise ValueError("hybrid.pairs 中不允许出现相同类别的 pair")
            if not (0 <= a <= 9 and 0 <= b <= 9):
                raise ValueError("hybrid.pairs 的类别 id 必须在 [0,9]")
            key = tuple(sorted((a, b)))
            if key in seen:
                raise ValueError(f"hybrid.pairs 出现重复 pair：{pair}")
            seen.add(key)

        alphas = self.get("hybrid.alphas")
        if not isinstance(alphas, list) or not alphas:
            raise ValueError("hybrid.alphas 必须是非空 list，例如 [0.0,0.5,1.0]")
        for a in alphas:
            if not isinstance(a, (int, float)) or not (0.0 <= float(a) <= 1.0):
                raise ValueError("hybrid.alphas 中每个 alpha 必须在 [0,1]")

        method = self.get("viz.method")
        if method not in {"pca", "tsne"}:
            raise ValueError("viz.method 只能是 'pca' 或 'tsne'")
        n_per_class = self.get("viz.n_per_class")
        if not isinstance(n_per_class, int) or n_per_class <= 0:
            raise ValueError("viz.n_per_class 必须是正整数")

        if method == "tsne":
            try:
                import sklearn  # noqa: F401
            except ImportError as e:  # pragma: no cover
                raise ImportError("viz.method=tsne 需要安装 scikit-learn（sklearn）") from e
            perplexity = self.get("viz.tsne.perplexity")
            if not isinstance(perplexity, (int, float)) or float(perplexity) <= 0:
                raise ValueError("viz.tsne.perplexity 必须是正数")
            rs = self.get("viz.tsne.random_state")
            if not isinstance(rs, int):
                raise ValueError("viz.tsne.random_state 必须是 int")

    def prepare_output_dir(self) -> Path:
        out = self.output_dir()
        out.mkdir(parents=True, exist_ok=True)
        return out

    def setup_logging(self) -> None:
        paths = self.paths()
        init_logging(paths.run_log)
        logging.getLogger(__name__).info("日志已初始化，输出目录：%s", str(paths.output_dir))

    def save_config(self) -> None:
        paths = self.paths()
        with paths.config_json.open("w", encoding="utf-8") as f:
            json.dump(self.raw, f, ensure_ascii=False, indent=2)
