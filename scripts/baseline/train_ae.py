from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.config import Config
from autoencoding.train import train_autoencoder


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 CIFAR(RGB) Autoencoder，并输出重建可视化与 checkpoint。")
    parser.add_argument("--config", required=True, help="配置文件路径（json）")
    parser.add_argument("--run-name", default=None, help="可选：在 output.dir 下追加子目录作为本次 run 名称（默认：配置文件名+UTC+8时间戳）")
    parser.add_argument("--device", default=None, help="可选：覆盖 runtime.device（cuda|mps|cpu）")
    args = parser.parse_args()

    if args.run_name is None:
        config_path = Path(args.config)
        config_name = config_path.stem
        # UTC+8
        tz_utc8 = timezone(timedelta(hours=8))
        timestamp = datetime.now(tz_utc8).strftime("%Y%m%d_%H%M%S")
        args.run_name = f"{config_name}_{timestamp}"

    cfg = Config.load(args.config, run_name=args.run_name, device=args.device)
    kind = cfg.raw.get("model", {}).get("kind", "ae")
    if kind != "ae":
        raise ValueError("baseline/train_ae.py 仅支持 model.kind=ae")
    paths = cfg.paths()
    train_autoencoder(cfg, paths)


if __name__ == "__main__":
    main()
