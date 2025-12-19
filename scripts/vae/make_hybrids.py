from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.pipeline import make_hybrids_from_output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="对 centroid pair 做插值并解码生成 hybrid 图（VAE 版本）。")
    parser.add_argument("output_dir", type=str, help="训练结果目录路径（包含 config.json、ckpt_best.pt 和 centroids.npy）")
    args = parser.parse_args()
    make_hybrids_from_output_dir(args.output_dir, expected_kind="vae")


if __name__ == "__main__":
    main()

