from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.config import Config
from autoencoding.pipeline import run_postprocess_from_output_dir
from autoencoding.train import train_autoencoder

logger = logging.getLogger(__name__)


def _default_run_name(config_path: Path) -> str:
    tz_utc8 = timezone(timedelta(hours=8))
    timestamp = datetime.now(tz_utc8).strftime("%Y%m%d_%H%M%S")
    return f"{config_path.stem}_{timestamp}"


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


def main() -> None:
    parser = argparse.ArgumentParser(description="单次跑通：训练 -> centroid -> hybrid -> PCA/t-SNE 可视化。")
    parser.add_argument("--config", required=True, help="配置文件路径（json），例如 configs/cifar10.json")
    parser.add_argument("--run-name", default=None, help="可选：在 output.dir 下追加子目录作为本次 run 名称")
    parser.add_argument("--device", default=None, help="可选：覆盖 runtime.device（cuda|mps|cpu）")
    args = parser.parse_args()

    if args.run_name is None:
        args.run_name = _default_run_name(Path(args.config))

    cfg = Config.load(args.config, run_name=args.run_name, device=args.device)
    kind = cfg.raw.get("model", {}).get("kind", "ae")
    if kind != "ae":
        raise ValueError("baseline/run_all.py 仅支持 model.kind=ae")
    paths = cfg.paths()
    train_autoencoder(cfg, paths)
    run_postprocess_from_output_dir(paths.output_dir, expected_kind="ae")


if __name__ == "__main__":
    main()
