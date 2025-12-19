from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid

logger = logging.getLogger(__name__)


def find_closest_to_centroid(Z: np.ndarray, y: np.ndarray, centroids: np.ndarray, class_idx: int) -> np.ndarray:
    """找到最接近指定类别 centroid 的真实样本 latent"""
    if Z.ndim != 2 or y.ndim != 1:
        raise ValueError("find_closest_to_centroid 输入形状错误：期望 Z=[N,D], y=[N]")
    if centroids.ndim != 2 or centroids.shape[0] <= class_idx:
        raise ValueError(f"centroids 形状错误或 class_idx 越界：centroids.shape={centroids.shape}, class_idx={class_idx}")
    
    # 筛选出该类别的所有样本
    class_mask = y == class_idx
    if not np.any(class_mask):
        raise ValueError(f"类别 {class_idx} 没有样本")
    
    Z_class = Z[class_mask]
    centroid = centroids[class_idx]
    
    # 计算每个样本到 centroid 的距离（L2 距离）
    distances = np.linalg.norm(Z_class - centroid, axis=1)
    
    # 找到距离最小的样本
    closest_idx = np.argmin(distances)
    return Z_class[closest_idx]


def interpolate(a: np.ndarray, b: np.ndarray, alphas: list[float], *, method: str = "lerp") -> np.ndarray:
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("interpolate 输入形状错误：期望 a,b 为同形状的一维向量")
    if method != "lerp":
        raise ValueError("当前仅支持 lerp（为未来 slerp 预留接口）")

    A = a[None, :]
    B = b[None, :]
    alpha = np.asarray(alphas, dtype=np.float32)[:, None]
    return (1.0 - alpha) * A + alpha * B


def decode_latents(
    model: torch.nn.Module,
    Z: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    if Z.ndim != 2:
        raise ValueError("decode_latents 输入形状错误：期望 [N, latent_dim]")
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正整数")

    model.eval()
    outs: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, Z.shape[0], batch_size):
            z = torch.from_numpy(Z[i : i + batch_size]).to(device)
            x_hat = model.decode(z)
            outs.append(x_hat.detach().cpu())
    return torch.cat(outs, dim=0) if outs else torch.empty((0, 3, 32, 32))


def save_hybrid_grid(images: torch.Tensor, out_path: Path, *, nrow: int) -> None:
    if images.ndim != 4 or images.shape[1:] != (3, 32, 32):
        raise ValueError("hybrid 可视化输入形状错误：期望 [N,3,32,32]")

    grid = make_grid(images, nrow=nrow, padding=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(8.0, nrow * 1.2), 3.0))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info("hybrid 图已保存：%s", str(out_path))
