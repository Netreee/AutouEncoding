from __future__ import annotations

import json
import matplotlib.pyplot as plt
import torch
import numpy as np
from pathlib import Path
from torchvision.utils import make_grid, save_image
import sys

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoencoding.config import Config
from autoencoding.pipeline import load_model_for_inference, build_paths_for_output_dir
from autoencoding.train import resolve_device, set_global_seed
from autoencoding.latent import collect_latents

# Setup paths
base_dir = Path("outputs")
out_dir = Path("arti/figures")
out_dir.mkdir(parents=True, exist_ok=True)

runs = {
    "ae": base_dir / "cifar10_20251220_013040",
    "label_ae": base_dir / "cifar10_label_ae_20251220_152047",
    "vae": base_dir / "cifar10_vae_20251220_012939",
}

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

def load_metrics(path):
    with open(path / "metrics.json") as f:
        return json.load(f)

def plot_vae_dynamics():
    """图表 A: VAE 训练四联图"""
    print("Generating VAE dynamics plot...")
    m = load_metrics(runs["vae"])
    epochs = [x["epoch"] for x in m["epochs"]]
    recon = [x["val_recon_loss"] for x in m["epochs"]]
    kl = [x["val_kl_loss"] for x in m["epochs"]]
    beta = [x.get("beta", 0) for x in m["epochs"]]
    beta_kl = [b * k for b, k in zip(beta, kl)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Recon
    axes[0, 0].plot(epochs, recon, 'b-')
    axes[0, 0].set_title("Reconstruction Loss")
    axes[0, 0].grid(True, alpha=0.3)

    # KL (Raw)
    axes[0, 1].plot(epochs, kl, 'g-')
    axes[0, 1].set_title("Raw KL Divergence")
    axes[0, 1].grid(True, alpha=0.3)

    # Beta
    axes[1, 0].plot(epochs, beta, 'r--')
    axes[1, 0].set_title("Beta Schedule")
    axes[1, 0].grid(True, alpha=0.3)

    # Beta * KL (Effective Regularization)
    axes[1, 1].plot(epochs, beta_kl, 'k-')
    axes[1, 1].set_title("Effective Regularization (Beta * KL)")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "vae_dynamics_quad.png", dpi=150)
    plt.close()

def generate_recon_grid():
    """图表 B: 重建对比图 (Original / AE / Label-AE / VAE)"""
    print("Generating Reconstruction comparison grid...")
    
    # Load one batch of test data using one config
    # We just need data, so any config works
    cfg = Config.load(runs["ae"] / "config.json", device=str(device))
    from autoencoding.data.cifar import build_cifar_splits, build_dataloaders
    splits = build_cifar_splits(cfg, build_paths_for_output_dir(runs["ae"]))
    # Use test set, batch size 8
    loader = torch.utils.data.DataLoader(splits.test, batch_size=8, shuffle=True) 
    
    # Get fixed batch
    x_orig, _ = next(iter(loader))
    x_orig = x_orig.to(device)

    # Load models
    models = {}
    for name, path in runs.items():
        c = Config.load(path / "config.json", device=str(device))
        p = build_paths_for_output_dir(path)
        m = load_model_for_inference(c, p, device=device)
        m.eval()
        models[name] = m

    # Inference
    with torch.no_grad():
        # AE
        out_ae = models["ae"](x_orig)["x_hat"]
        
        # Label-AE
        out_label = models["label_ae"](x_orig)["x_hat"]
        
        # VAE (use mu for cleaner recon)
        enc_vae = models["vae"].encode(x_orig)
        out_vae = models["vae"].decode(enc_vae["mu"])

    # Stack rows: Orig, AE, Label-AE, VAE
    # x_orig [8, 3, 32, 32]
    combined = torch.cat([x_orig, out_ae, out_label, out_vae], dim=0)
    # make_grid expects [N, C, H, W], we have [32, 3, 32, 32]. nrow=8 means 8 cols (images), 4 rows.
    grid = make_grid(combined, nrow=8, padding=2)
    save_image(grid, out_dir / "recon_comparison.png")

def generate_nearest_neighbors():
    """图表 D: 最近邻检索面板 (Using Label-AE)"""
    print("Generating Nearest Neighbors retrieval...")
    
    # Use Label-AE as it has best semantic space
    path = runs["label_ae"]
    cfg = Config.load(path / "config.json", device=str(device))
    paths = build_paths_for_output_dir(path)
    model = load_model_for_inference(cfg, paths, device=device)
    model.eval()

    # Load test set
    from autoencoding.data.cifar import build_cifar_splits
    splits = build_cifar_splits(cfg, paths)
    test_loader = torch.utils.data.DataLoader(splits.test, batch_size=128, shuffle=False)

    # Collect all latents and images
    # NOTE: Collecting all test images might be heavy, CIFAR10 test is 10k images.
    # We will collect latents and keep indices, then fetch images on demand or just keep them if mem allows.
    # 10k * 32*32*3 * 4bytes ~= 12MB. Safe.
    
    all_z = []
    all_imgs = []
    
    print("Encoding test set...")
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            z = model.encode(x)["z"] # Label-AE returns z
            all_z.append(z.cpu())
            all_imgs.append(x.cpu())
    
    Z = torch.cat(all_z, dim=0) # [10000, 128]
    X = torch.cat(all_imgs, dim=0) # [10000, 3, 32, 32]

    # Select queries (random)
    n_queries = 6
    # Fixed indices for reproducibility if possible, or random
    indices = torch.randperm(len(Z))[:n_queries]
    
    results = []
    
    for idx in indices:
        query_z = Z[idx].unsqueeze(0) # [1, 128]
        dists = torch.cdist(query_z, Z) # [1, 10000]
        
        # Get top 6 (1st is itself)
        _, topk = dists.topk(6, largest=False)
        topk = topk.squeeze(0) # [6]
        
        # Collect images: Query | N1 | N2 | N3 | N4 | N5
        row_imgs = X[topk]
        results.append(row_imgs)

    # Stack all rows
    final_grid = torch.cat(results, dim=0) # [36, 3, 32, 32]
    save_image(make_grid(final_grid, nrow=6, padding=2), out_dir / "retrieval_neighbors.png")

if __name__ == "__main__":
    plot_vae_dynamics()
    generate_recon_grid()
    generate_nearest_neighbors()
    print("Done.")
