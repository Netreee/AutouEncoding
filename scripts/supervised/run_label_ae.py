from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.config import Config
from autoencoding.pipeline import run_postprocess_from_output_dir
from autoencoding.train import train_label_ae

logger = logging.getLogger(__name__)


def _default_run_name(config_path: Path) -> str:
    tz_utc8 = timezone(timedelta(hours=8))
    timestamp = datetime.now(tz_utc8).strftime("%Y%m%d_%H%M%S")
    return f"{config_path.stem}_{timestamp}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Label-AE 训练流水线。")
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--run-name", default=None, help="run名称")
    parser.add_argument("--device", default=None, help="设备")
    args = parser.parse_args()

    if args.run_name is None:
        args.run_name = _default_run_name(Path(args.config))

    cfg = Config.load(args.config, run_name=args.run_name, device=args.device)
    kind = cfg.raw.get("model", {}).get("kind", "label_ae")
    if kind != "label_ae":
        raise ValueError("scripts/supervised/run_label_ae.py 仅支持 model.kind=label_ae")
    
    paths = cfg.paths()
    train_label_ae(cfg, paths)
    
    # Postprocess: Centroids, Hybrids, Viz
    run_postprocess_from_output_dir(paths.output_dir, expected_kind="label_ae")


if __name__ == "__main__":
    main()
