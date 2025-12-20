import json
import matplotlib.pyplot as plt
from pathlib import Path

# Setup paths
base_dir = Path("outputs")
paths = {
    "Baseline AE": base_dir / "cifar10_20251220_013040",
    "Label-AE": base_dir / "cifar10_label_ae_20251220_152047",
    "VAE": base_dir / "cifar10_vae_20251220_012939",
}

out_dir = Path("arti/figures")
out_dir.mkdir(parents=True, exist_ok=True)

# Load metrics
data = {}
for name, p in paths.items():
    if not p.exists():
        print(f"Warning: {p} does not exist, skipping")
        continue
    with open(p / "metrics.json") as f:
        data[name] = json.load(f)

# Plot 1: Loss Comparison (Reconstruction)
plt.figure(figsize=(10, 6))
# Baseline AE: 'val_loss' is pure recon (MSE)
if "Baseline AE" in data:
    epochs = [e["epoch"] for e in data["Baseline AE"]["epochs"]]
    val_loss = [e["val_loss"] for e in data["Baseline AE"]["epochs"]]
    plt.plot(epochs, val_loss, label="Baseline AE (Recon)", linestyle="--")

# Label-AE: 'val_recon_loss'
if "Label-AE" in data:
    epochs = [e["epoch"] for e in data["Label-AE"]["epochs"]]
    val_loss = [e["val_recon_loss"] for e in data["Label-AE"]["epochs"]]
    plt.plot(epochs, val_loss, label="Label-AE (Recon)", linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Validation MSE Loss")
plt.title("Reconstruction Loss Comparison")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(out_dir / "loss_comparison.png", dpi=300)
plt.close()

# Plot 2: VAE Dynamics (KL vs Recon)
if "VAE" in data:
    epochs = [e["epoch"] for e in data["VAE"]["epochs"]]
    recon = [e["val_recon_loss"] for e in data["VAE"]["epochs"]]
    kl = [e["val_kl_loss"] for e in data["VAE"]["epochs"]]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Reconstruction Loss', color=color)
    ax1.plot(epochs, recon, color=color, label="Recon Loss")
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis
    color = 'tab:blue'
    ax2.set_ylabel('KL Divergence', color=color)  # we already handled x-label with ax1
    ax2.plot(epochs, kl, color=color, linestyle='--', label="KL Divergence")
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("VAE Training Dynamics: Recon vs KL")
    fig.tight_layout()  # otherwise the right y-label is slightly clipped
    plt.savefig(out_dir / "vae_dynamics.png", dpi=300)
    plt.close()

# Plot 3: Probe Accuracy (Bar Chart)
# Hardcoded from previous probe analysis results for stability
probes = {
    "Baseline AE": {"Linear": 0.40, "Non-Linear (MLP)": 0.52},
    "VAE": {"Linear": 0.41, "Non-Linear (MLP)": 0.52},
    "Label-AE": {"Linear": 0.82, "Non-Linear (MLP)": 0.85}, # Approx from logs
}

names = list(probes.keys())
linear_scores = [probes[n]["Linear"] for n in names]
mlp_scores = [probes[n]["Non-Linear (MLP)"] for n in names]

x = range(len(names))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar([i - width/2 for i in x], linear_scores, width, label='Linear Probe (LogReg)')
plt.bar([i + width/2 for i in x], mlp_scores, width, label='Non-Linear Probe (MLP)')

plt.ylabel('Test Accuracy')
plt.title('Latent Space Semantics: Probe Accuracy Comparison')
plt.xticks(x, names)
plt.legend()
plt.ylim(0, 1.0)
plt.grid(axis='y', alpha=0.3)

for i, v in enumerate(linear_scores):
    plt.text(i - width/2, v + 0.01, f"{v:.2f}", ha='center')
for i, v in enumerate(mlp_scores):
    plt.text(i + width/2, v + 0.01, f"{v:.2f}", ha='center')

plt.savefig(out_dir / "probe_comparison.png", dpi=300)
plt.close()