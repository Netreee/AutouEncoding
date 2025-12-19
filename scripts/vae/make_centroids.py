from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.pipeline import compute_centroids_from_output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="计算并保存 10 类 centroid（VAE 版本，支持 train / trainval）。")
    parser.add_argument("output_dir", type=str, help="训练结果目录路径（包含 config.json 和 ckpt_best.pt）")
    args = parser.parse_args()
    compute_centroids_from_output_dir(args.output_dir, expected_kind="vae")


if __name__ == "__main__":
    main()

