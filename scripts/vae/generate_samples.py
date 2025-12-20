from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.config import Config
from autoencoding.pipeline import load_model_for_inference, build_paths_for_output_dir
from autoencoding.train import resolve_device, set_global_seed


def generate_from_prior(output_dir: Path, n_samples: int = 64, nrow: int = 8) -> None:
    """从标准正态分布采样生成图片 (VAE 专属能力)。"""
    paths = build_paths_for_output_dir(output_dir)
    cfg = Config.load(paths.config_json)
    
    device = resolve_device(str(cfg.get("runtime.device")))
    model = load_model_for_inference(cfg, paths, device=device)
    model.eval()

    latent_dim = int(cfg.get("model.latent_dim"))
    
    print(f"正在从先验分布 N(0, I) 采样 {n_samples} 张图片...")
    
    # 采样 z ~ N(0, 1)
    z = torch.randn(n_samples, latent_dim, device=device)
    
    with torch.no_grad():
        x_gen = model.decode(z)
    
    out_path = output_dir / "vae_prior_samples.png"
    save_image(x_gen, out_path, nrow=nrow, padding=2)
    print(f"采样生成图已保存：{out_path}")


def interpolate_random(output_dir: Path, n_steps: int = 10) -> None:
    """随机选取两个点进行插值，展示 Latent 连续性。"""
    paths = build_paths_for_output_dir(output_dir)
    cfg = Config.load(paths.config_json)
    device = resolve_device(str(cfg.get("runtime.device")))
    model = load_model_for_inference(cfg, paths, device=device)
    latent_dim = int(cfg.get("model.latent_dim"))

    # 随机生成两个端点
    z1 = torch.randn(1, latent_dim, device=device)
    z2 = torch.randn(1, latent_dim, device=device)

    alphas = torch.linspace(0, 1, n_steps, device=device).view(-1, 1)
    z_interp = z1 * (1 - alphas) + z2 * alphas # 线性插值

    with torch.no_grad():
        x_interp = model.decode(z_interp)

    out_path = output_dir / "vae_random_interpolation.png"
    save_image(x_interp, out_path, nrow=n_steps, padding=0)
    print(f"随机插值图已保存：{out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="VAE 特性分析：先验采样与随机插值。")
    parser.add_argument("output_dir", type=str, help="VAE 训练结果目录")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.exists():
        raise FileNotFoundError(f"目录不存在：{out_dir}")

    generate_from_prior(out_dir)
    interpolate_random(out_dir)


if __name__ == "__main__":
    main()
