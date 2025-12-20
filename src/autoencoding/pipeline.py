from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config, ResolvedPaths
from .data.cifar import build_cifar_splits
from .hybrid import decode_latents, find_closest_to_centroid, interpolate, save_hybrid_grid
from .latent import (
    Latents,
    compute_centroids,
    collect_latents,
    load_latents_npz,
    sample_per_class,
    save_centroids,
    save_latents_npz,
)
from .models.ae import CIFARAutoencoder
from .models.vae import CIFARVariationalAutoencoder
from .models.supervised_ae import CIFARLabelAutoencoder
from .train import resolve_device, set_global_seed
from .viz.embed import embed, save_scatter

logger = logging.getLogger(__name__)


def build_paths_for_output_dir(output_dir: Path) -> ResolvedPaths:
    out = output_dir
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


def load_cfg_from_output_dir(output_dir: Path, *, device: str | None = None) -> Config:
    config_json = output_dir / "config.json"
    if not config_json.exists():
        raise FileNotFoundError(f"在训练结果目录中找不到 config.json：{str(config_json)!r}")
    return Config.load(config_json, run_name=None, device=device)


def _model_kind(cfg: Config) -> str:
    return str(cfg.raw.get("model", {}).get("kind", "ae"))


def _require_kind(cfg: Config, expected_kind: str | None) -> None:
    if expected_kind is None:
        return
    kind = _model_kind(cfg)
    if kind != expected_kind:
        raise ValueError(f"当前输出目录的 model.kind={kind!r}，与期望 {expected_kind!r} 不一致")


def _build_eval_loader(dataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    pin_memory = device.type == "cuda"
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)


def _ensure_latents(npz_path: Path, loader: DataLoader, model: torch.nn.Module, latent_key: str, device: torch.device) -> Latents:
    if npz_path.exists():
        return load_latents_npz(npz_path)
    logger.info("latents 文件不存在，开始抽取并保存：%s", str(npz_path))
    lat = collect_latents(loader, model, latent_key, device=device)
    save_latents_npz(npz_path, lat)
    return lat


def load_model_for_inference(cfg: Config, paths: ResolvedPaths, *, device: torch.device) -> torch.nn.Module:
    if not paths.ckpt_best.exists():
        raise FileNotFoundError(f"ckpt_best.pt 不存在：{str(paths.ckpt_best)!r}（请先训练）")
    ckpt = torch.load(paths.ckpt_best, map_location="cpu")

    latent_dim = int(cfg.get("model.latent_dim"))
    kind = _model_kind(cfg)
    if kind == "ae":
        model: torch.nn.Module = CIFARAutoencoder(latent_dim=latent_dim)
    elif kind == "vae":
        model = CIFARVariationalAutoencoder(latent_dim=latent_dim)
    elif kind == "label_ae":
        model = CIFARLabelAutoencoder(latent_dim=latent_dim, num_classes=10)
    else:
        raise ValueError(f"未知 model.kind：{kind!r}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    return model


@dataclass(frozen=True)
class PostprocessResult:
    output_dir: Path
    centroids_path: Path
    viz_path: Path | None


@dataclass(frozen=True)
class InferenceContext:
    cfg: Config
    paths: ResolvedPaths
    device: torch.device
    model: torch.nn.Module


def build_inference_context_from_output_dir(
    output_dir: str | Path,
    *,
    expected_kind: str | None = None,
    device_override: str | None = None,
) -> InferenceContext:
    out = Path(output_dir).resolve()
    if not out.exists():
        raise FileNotFoundError(f"训练结果目录不存在：{str(out)!r}")

    cfg = load_cfg_from_output_dir(out, device=device_override)
    _require_kind(cfg, expected_kind)

    paths = build_paths_for_output_dir(out)
    cfg.setup_logging()

    seed = int(cfg.get("split.seed"))
    set_global_seed(seed)
    device = resolve_device(str(cfg.get("runtime.device")))
    logger.info("运行设备：%s", str(device))

    model = load_model_for_inference(cfg, paths, device=device)
    return InferenceContext(cfg=cfg, paths=paths, device=device, model=model)


def compute_centroids_from_output_dir(
    output_dir: str | Path,
    *,
    expected_kind: str | None = None,
    device_override: str | None = None,
) -> Path:
    ctx = build_inference_context_from_output_dir(output_dir, expected_kind=expected_kind, device_override=device_override)
    cfg, paths, device, model = ctx.cfg, ctx.paths, ctx.device, ctx.model

    splits = build_cifar_splits(cfg, paths)
    batch_size = int(cfg.get("loader.batch_size"))
    num_workers = int(cfg.get("loader.num_workers"))
    train_loader = _build_eval_loader(splits.train, batch_size, num_workers, device)
    val_loader = _build_eval_loader(splits.val, batch_size, num_workers, device)
    test_loader = _build_eval_loader(splits.test, batch_size, num_workers, device)

    latent_key = str(cfg.get("model.latent_key"))
    train_lat = _ensure_latents(paths.latents_train_npz, train_loader, model, latent_key, device)
    val_lat = _ensure_latents(paths.latents_val_npz, val_loader, model, latent_key, device)
    test_lat = _ensure_latents(paths.latents_test_npz, test_loader, model, latent_key, device)

    split_mode = str(cfg.get("centroid.split"))
    if split_mode == "train":
        Z_cent = train_lat.Z
        y_cent = train_lat.y
    elif split_mode == "trainval":
        Z_cent = np.concatenate([train_lat.Z, val_lat.Z], axis=0)
        y_cent = np.concatenate([train_lat.y, val_lat.y], axis=0)
    else:
        raise ValueError(f"未知 centroid.split：{split_mode!r}")

    centroids = compute_centroids(Z_cent, y_cent, num_classes=10)
    save_centroids(paths.centroids_npy, paths.centroid_counts_json, centroids)
    return paths.centroids_npy


def make_hybrids_from_output_dir(
    output_dir: str | Path,
    *,
    expected_kind: str | None = None,
    device_override: str | None = None,
) -> None:
    ctx = build_inference_context_from_output_dir(output_dir, expected_kind=expected_kind, device_override=device_override)
    cfg, paths, device, model = ctx.cfg, ctx.paths, ctx.device, ctx.model

    if not paths.centroids_npy.exists():
        raise FileNotFoundError(f"centroids.npy 不存在：{str(paths.centroids_npy)!r}（请先计算 centroid）")
    centroids_arr = np.load(paths.centroids_npy).astype(np.float32)
    if centroids_arr.ndim != 2 or centroids_arr.shape[0] != 10:
        raise ValueError(f"centroids.npy 形状错误：{centroids_arr.shape}，期望 [10, latent_dim]")

    split_mode = str(cfg.get("centroid.split"))
    if split_mode == "train":
        lat_path = paths.latents_train_npz
        if not lat_path.exists():
            raise FileNotFoundError(f"{lat_path.name} 不存在，请先运行 make_centroids.py")
        lat = load_latents_npz(lat_path)
    elif split_mode == "trainval":
        if not paths.latents_train_npz.exists() or not paths.latents_val_npz.exists():
            raise FileNotFoundError("需要 latents_train.npz 和 latents_val.npz 来计算 trainval 的最近样本")
        train_lat = load_latents_npz(paths.latents_train_npz)
        val_lat = load_latents_npz(paths.latents_val_npz)
        lat = Latents(Z=np.concatenate([train_lat.Z, val_lat.Z], axis=0), y=np.concatenate([train_lat.y, val_lat.y], axis=0))
    else:
        raise ValueError(f"未知 centroid.split：{split_mode!r}")

    pairs = cfg.get("hybrid.pairs")
    alphas = [float(a) for a in cfg.get("hybrid.alphas")]
    for pair in pairs:
        a, b = int(pair[0]), int(pair[1])
        z_a = find_closest_to_centroid(lat.Z, lat.y, centroids_arr, a)
        z_b = find_closest_to_centroid(lat.Z, lat.y, centroids_arr, b)
        Z_interp = interpolate(z_a, z_b, alphas, method="lerp")
        imgs = decode_latents(model, Z_interp, device=device, batch_size=256)
        out_path = paths.output_dir / f"hybrid_pair_{a}_{b}.png"
        save_hybrid_grid(imgs, out_path, nrow=len(alphas))


def visualize_latent_from_output_dir(
    output_dir: str | Path,
    *,
    expected_kind: str | None = None,
    device_override: str | None = None,
) -> Path:
    ctx = build_inference_context_from_output_dir(output_dir, expected_kind=expected_kind, device_override=device_override)
    cfg, paths, device, model = ctx.cfg, ctx.paths, ctx.device, ctx.model

    if not paths.centroids_npy.exists():
        raise FileNotFoundError(f"centroids.npy 不存在：{str(paths.centroids_npy)!r}（请先计算 centroid）")
    centroids_arr = np.load(paths.centroids_npy).astype(np.float32)

    split = str(cfg.raw.get("viz", {}).get("split", "test"))
    if split not in {"train", "val", "test"}:
        raise ValueError("viz.split 只能是 train/val/test（默认 test）")

    if split == "train":
        lat_path = paths.latents_train_npz
    elif split == "val":
        lat_path = paths.latents_val_npz
    else:
        lat_path = paths.latents_test_npz

    if lat_path.exists():
        lat = load_latents_npz(lat_path)
    else:
        splits = build_cifar_splits(cfg, paths)
        batch_size = int(cfg.get("loader.batch_size"))
        num_workers = int(cfg.get("loader.num_workers"))
        if split == "train":
            ds = splits.train
        elif split == "val":
            ds = splits.val
        else:
            ds = splits.test
        loader = _build_eval_loader(ds, batch_size, num_workers, device)
        lat = _ensure_latents(lat_path, loader, model, str(cfg.get("model.latent_key")), device)

    seed = int(cfg.get("split.seed"))
    lat_s = sample_per_class(lat.Z, lat.y, int(cfg.get("viz.n_per_class")), seed)
    method = str(cfg.get("viz.method"))
    if method == "tsne":
        res = embed(
            lat_s.Z,
            lat_s.y,
            centroids_arr,
            method=method,
            tsne_perplexity=float(cfg.get("viz.tsne.perplexity")),
            tsne_random_state=int(cfg.get("viz.tsne.random_state")),
        )
        viz_path = paths.output_dir / "tsne.png"
        title = "t-SNE（包含 centroid）"
    else:
        res = embed(lat_s.Z, lat_s.y, centroids_arr, method="pca")
        viz_path = paths.output_dir / "pca.png"
        title = "PCA（包含 centroid）"

    save_scatter(res.coords, lat_s.y, res.centroid_coords, out_path=viz_path, title=title)
    return viz_path


def run_postprocess_from_output_dir(
    output_dir: str | Path,
    *,
    expected_kind: str | None = None,
    device_override: str | None = None,
) -> PostprocessResult:
    centroids_path = compute_centroids_from_output_dir(output_dir, expected_kind=expected_kind, device_override=device_override)
    make_hybrids_from_output_dir(output_dir, expected_kind=expected_kind, device_override=device_override)
    viz_path = visualize_latent_from_output_dir(output_dir, expected_kind=expected_kind, device_override=device_override)

    out = Path(output_dir).resolve()
    return PostprocessResult(output_dir=out, centroids_path=centroids_path, viz_path=viz_path)
