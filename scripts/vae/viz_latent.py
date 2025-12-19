from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.pipeline import visualize_latent_from_output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="对所选 10 类 latent 做 PCA / t-SNE 可视化（VAE 版本，包含 centroid）。")
    parser.add_argument("output_dir", type=str, help="训练结果目录路径（包含 config.json 和 centroids.npy）")
    args = parser.parse_args()
    visualize_latent_from_output_dir(args.output_dir, expected_kind="vae")


if __name__ == "__main__":
    main()

