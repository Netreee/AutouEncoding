from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.config import Config
from autoencoding.pipeline import run_postprocess_from_output_dir
from autoencoding.train import train_vae


def main() -> None:
    parser = argparse.ArgumentParser(description="单次跑通（VAE）：训练 -> centroid -> hybrid -> PCA/t-SNE 可视化。")
    parser.add_argument("--config", required=True, help="配置文件路径（json），例如 configs/cifar10_vae.json")
    parser.add_argument("--run-name", default=None, help="可选：在 output.dir 下追加子目录作为本次 run 名称")
    parser.add_argument("--device", default=None, help="可选：覆盖 runtime.device（cuda|mps|cpu）")
    args = parser.parse_args()

    if args.run_name is None:
        config_path = Path(args.config)
        config_name = config_path.stem
        tz_utc8 = timezone(timedelta(hours=8))
        timestamp = datetime.now(tz_utc8).strftime("%Y%m%d_%H%M%S")
        args.run_name = f"{config_name}_{timestamp}"

    cfg = Config.load(args.config, run_name=args.run_name, device=args.device)
    kind = cfg.raw.get("model", {}).get("kind", "ae")
    if kind != "vae":
        raise ValueError("vae/run_all.py 仅支持 model.kind=vae")
    paths = cfg.paths()
    train_vae(cfg, paths)
    run_postprocess_from_output_dir(paths.output_dir, expected_kind="vae")


if __name__ == "__main__":
    main()

