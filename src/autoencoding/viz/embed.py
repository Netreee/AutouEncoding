from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def _pca_fit(Z: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    if Z.ndim != 2:
        raise ValueError("PCA 输入形状错误：期望 [N,D]")
    if n_components <= 0 or n_components > Z.shape[1]:
        raise ValueError("PCA n_components 参数非法")

    X = Z.astype(np.float64, copy=False)
    mean = X.mean(axis=0, keepdims=True)
    X = X - mean
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    W = vt[:n_components].T  # [D, n_components]
    return mean.astype(np.float64, copy=False), W.astype(np.float64, copy=False)


def _pca_transform(Z: np.ndarray, mean: np.ndarray, W: np.ndarray) -> np.ndarray:
    X = Z.astype(np.float64, copy=False)
    X = X - mean
    return (X @ W).astype(np.float32, copy=False)


@dataclass(frozen=True)
class EmbedResult:
    coords: np.ndarray  # [N,2]
    centroid_coords: np.ndarray  # [K,2]


def embed(
    Z: np.ndarray,
    y: np.ndarray,
    centroids: np.ndarray,
    *,
    method: str,
    tsne_perplexity: float | None = None,
    tsne_random_state: int | None = None,
) -> EmbedResult:
    if Z.ndim != 2 or y.ndim != 1 or Z.shape[0] != y.shape[0]:
        raise ValueError("embed 输入形状错误：期望 Z=[N,D], y=[N]")
    if centroids.ndim != 2 or centroids.shape[1] != Z.shape[1]:
        raise ValueError("embed centroid 形状错误：期望 [K,D] 且 D 与 Z 一致")

    if method == "pca":
        all_Z = np.concatenate([Z, centroids], axis=0)
        mean, W = _pca_fit(all_Z, 2)
        all_2 = _pca_transform(all_Z, mean, W)
        coords = all_2[: Z.shape[0]]
        centroid_coords = all_2[Z.shape[0] :]
        return EmbedResult(coords=coords, centroid_coords=centroid_coords)

    if method != "tsne":
        raise ValueError("method 只能是 pca 或 tsne")

    try:
        from sklearn.manifold import TSNE
    except ImportError as e:  # pragma: no cover
        raise ImportError("t-SNE 需要安装 scikit-learn（sklearn）") from e

    if tsne_perplexity is None or tsne_random_state is None:
        raise ValueError("tsne 需要提供 tsne_perplexity 与 tsne_random_state")

    all_Z = np.concatenate([Z, centroids], axis=0)
    mean, W = _pca_fit(all_Z, min(50, all_Z.shape[1]))
    all_50 = _pca_transform(all_Z, mean, W)

    tsne = TSNE(
        n_components=2,
        perplexity=float(tsne_perplexity),
        random_state=int(tsne_random_state),
        init="pca",
        learning_rate="auto",
    )
    all_2 = tsne.fit_transform(all_50).astype(np.float32, copy=False)
    coords = all_2[: Z.shape[0]]
    centroid_coords = all_2[Z.shape[0] :]
    return EmbedResult(coords=coords, centroid_coords=centroid_coords)


def save_scatter(
    coords: np.ndarray,
    y: np.ndarray,
    centroid_coords: np.ndarray,
    *,
    out_path: Path,
    title: str,
) -> None:
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords 形状错误：期望 [N,2]")
    if centroid_coords.ndim != 2 or centroid_coords.shape[1] != 2:
        raise ValueError("centroid_coords 形状错误：期望 [K,2]")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    plt.title(title)
    cmap = plt.get_cmap("tab10")
    for c in range(10):
        idx = np.nonzero(y == c)[0]
        if idx.size == 0:
            continue
        plt.scatter(coords[idx, 0], coords[idx, 1], s=10, alpha=0.75, color=cmap(c), label=str(c))
    plt.scatter(
        centroid_coords[:, 0],
        centroid_coords[:, 1],
        s=160,
        marker="X",
        color="black",
        label="centroid",
    )
    plt.legend(markerscale=2, fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info("可视化图已保存：%s", str(out_path))
