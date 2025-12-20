from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.utils import make_grid

from .config import Config, ResolvedPaths
from .data.cifar import build_cifar_splits, build_dataloaders
from .models.ae import CIFARAutoencoder
from .models.vae import CIFARVariationalAutoencoder
from .models.supervised_ae import CIFARLabelAutoencoder

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("请求使用 cuda，但 torch.cuda.is_available() 为 False")
        return torch.device("cuda")
    if device == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise ValueError("请求使用 mps，但 torch.backends.mps.is_available() 为 False")
        return torch.device("mps")
    raise ValueError(f"未知 device：{device!r}")


def _save_recon_grid(x: torch.Tensor, x_hat: torch.Tensor, out_path: Path, n: int = 8) -> None:
    if x.ndim != 4 or x_hat.ndim != 4:
        raise ValueError("重建可视化输入张量维度错误：期望 [B,3,32,32]")
    if x.shape[1:] != (3, 32, 32) or x_hat.shape[1:] != (3, 32, 32):
        raise ValueError("重建可视化输入张量形状错误：期望 [B,3,32,32]")

    x = x[:n].detach().cpu()
    x_hat = x_hat[:n].detach().cpu()
    stacked = torch.cat([x, x_hat], dim=0)
    grid = make_grid(stacked, nrow=n, padding=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(n * 1.2, 3.0))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _recon_loss_mse_mean(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.mean((x_hat - x) ** 2)


def _recon_loss_mse_sum_per_sample(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # 对每个样本把像素误差求和，再对 batch 求平均，便于与 KL(sum over dim) 量级接近
    per = torch.sum((x_hat - x) ** 2, dim=(1, 2, 3))
    return per.mean()


@dataclass(frozen=True)
class TrainResult:
    best_epoch: int
    best_val_loss: float


def _beta_for_epoch(cfg: Config, epoch: int, epochs: int) -> float:
    beta_max = float(cfg.raw.get("train", {}).get("beta", 0.0))
    schedule = cfg.raw.get("train", {}).get("beta_schedule")
    if not isinstance(schedule, dict):
        # 默认 baseline：KL warm-up（不上下震荡）
        warmup_epochs = max(0, min(10, int(round(epochs * 0.1))))
        if warmup_epochs <= 0:
            return beta_max
        t = min(1.0, float(epoch - 1) / float(warmup_epochs))
        return beta_max * t

    name = schedule.get("name")
    if name == "warmup":
        warmup_epochs = int(schedule.get("warmup_epochs", 0))
        if warmup_epochs <= 0:
            return beta_max
        t = min(1.0, float(epoch - 1) / float(warmup_epochs))
        return beta_max * t

    if name != "sine":
        raise ValueError("未知 beta_schedule.name（当前仅支持 warmup/sine）")

    if epochs <= 1:
        return beta_max
    t = float(epoch - 1) / float(epochs - 1)
    return beta_max * float(np.sin(np.pi * t))


def _kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    # 返回一个标量（batch mean）
    kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    # 数值上理论应 >= 0；接近 0 时可能出现极小负数，做一次截断避免困扰
    return kl.mean().clamp_min(0.0)


def train_autoencoder(cfg: Config, paths: ResolvedPaths) -> TrainResult:
    kind = cfg.raw.get("model", {}).get("kind", "ae")
    if kind != "ae":
        raise ValueError("train_autoencoder 仅用于 AE（model.kind=ae）")
    return _train(cfg, paths, kind="ae")


def train_vae(cfg: Config, paths: ResolvedPaths) -> TrainResult:
    kind = cfg.raw.get("model", {}).get("kind", "ae")
    if kind != "vae":
        raise ValueError("train_vae 仅用于 VAE（model.kind=vae）")
    return _train(cfg, paths, kind="vae")


def train_label_ae(cfg: Config, paths: ResolvedPaths) -> TrainResult:
    kind = cfg.raw.get("model", {}).get("kind", "label_ae")
    if kind != "label_ae":
        raise ValueError("train_label_ae 仅用于 Label-AE（model.kind=label_ae）")
    return _train(cfg, paths, kind="label_ae")


def _train(cfg: Config, paths: ResolvedPaths, *, kind: str) -> TrainResult:
    cfg.validate()
    cfg.prepare_output_dir()
    cfg.setup_logging()
    cfg.save_config()

    seed = int(cfg.get("split.seed"))
    set_global_seed(seed)

    device = resolve_device(str(cfg.get("runtime.device")))
    logger.info("训练设备：%s", str(device))

    splits = build_cifar_splits(cfg, paths)
    train_loader, val_loader, _test_loader = build_dataloaders(cfg, splits)

    latent_dim = int(cfg.get("model.latent_dim"))
    if kind == "ae":
        model: torch.nn.Module = CIFARAutoencoder(latent_dim=latent_dim).to(device)
    elif kind == "vae":
        model = CIFARVariationalAutoencoder(latent_dim=latent_dim).to(device)
    elif kind == "label_ae":
        model = CIFARLabelAutoencoder(latent_dim=latent_dim, num_classes=10).to(device)
    else:
        raise ValueError(f"未知 kind：{kind!r}")
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("train.lr")))

    scheduler_cfg = cfg.raw.get("train", {}).get("scheduler")
    scheduler: CosineAnnealingLR | None = None
    if isinstance(scheduler_cfg, dict) and scheduler_cfg.get("name") == "cosine":
        t_max = int(scheduler_cfg.get("t_max", int(cfg.get("train.epochs"))))
        eta_min = float(scheduler_cfg.get("eta_min", 0.0))
        scheduler = CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
        logger.info("已启用 CosineAnnealingLR：T_max=%d eta_min=%.6g", t_max, eta_min)
    else:
        logger.info("未启用学习率调度器")

    es_cfg = cfg.raw.get("train", {}).get("early_stopping")
    early_stop_enabled = isinstance(es_cfg, dict)
    if early_stop_enabled:
        patience = int(es_cfg["patience"])
        min_delta = float(es_cfg.get("min_delta", 0.0))
        logger.info("已启用 EarlyStopping：patience=%d min_delta=%.6g", patience, min_delta)
    else:
        patience = 0
        min_delta = 0.0
        logger.info("未启用 EarlyStopping")

    bad_epochs = 0
    monitor_key = "val_loss" if kind == "ae" else "val_recon_loss"
    best_monitor = float("inf")

    viz_x, _ = next(iter(val_loader))
    viz_x = viz_x.to(device)

    epochs = int(cfg.get("train.epochs"))
    metrics: dict[str, object] = {"epochs": [], "best_epoch": 0, "best_val_loss": float("inf")}

    aux_weight = float(cfg.raw.get("train", {}).get("aux_weight", 1.0))
    ce_loss_fn = nn.CrossEntropyLoss()

    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        lr = float(optimizer.param_groups[0]["lr"])
        beta = _beta_for_epoch(cfg, epoch, epochs) if kind == "vae" else None

        model.train()
        train_losses: list[float] = []
        train_recon_losses: list[float] = []
        train_kl_losses: list[float] = []
        train_cls_losses: list[float] = []
        train_accs: list[float] = []

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            x_hat = out["x_hat"]
            if x_hat.shape != x.shape:
                raise ValueError(f"模型输出形状错误：x_hat={tuple(x_hat.shape)} x={tuple(x.shape)}")

            recon = _recon_loss_mse_sum_per_sample(x_hat, x) if kind == "vae" else _recon_loss_mse_mean(x_hat, x)
            
            loss = recon
            
            if kind == "vae":
                if beta is None:
                    raise ValueError("VAE 训练 beta 计算失败")
                if "mu" not in out or "logvar" not in out:
                    raise KeyError("VAE 输出缺少 mu/logvar")
                kl = _kl_divergence(out["mu"], out["logvar"])
                loss = loss + float(beta) * kl
                train_recon_losses.append(float(recon.detach().cpu().item()))
                train_kl_losses.append(float(kl.detach().cpu().item()))
            
            if kind == "label_ae":
                if "logits" not in out:
                    raise KeyError("Label-AE 输出缺少 logits")
                logits = out["logits"]
                cls_loss = ce_loss_fn(logits, y)
                loss = loss + aux_weight * cls_loss
                
                train_recon_losses.append(float(recon.detach().cpu().item()))
                train_cls_losses.append(float(cls_loss.detach().cpu().item()))
                
                # Acc
                pred = logits.argmax(dim=1)
                acc = (pred == y).float().mean().item()
                train_accs.append(acc)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu().item()))

        model.eval()
        val_losses: list[float] = []
        val_recon_losses: list[float] = []
        val_kl_losses: list[float] = []
        val_cls_losses: list[float] = []
        val_accs: list[float] = []

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                out = model(x)
                if kind == "vae":
                    if "mu" not in out:
                        raise KeyError("VAE 输出缺少 mu")
                    x_hat_eval = model.decode(out["mu"])
                else:
                    x_hat_eval = out["x_hat"]

                recon = _recon_loss_mse_sum_per_sample(x_hat_eval, x) if kind == "vae" else _recon_loss_mse_mean(x_hat_eval, x)
                
                loss = recon
                
                if kind == "vae":
                    if beta is None:
                        raise ValueError("VAE 验证 beta 计算失败")
                    if "mu" not in out or "logvar" not in out:
                        raise KeyError("VAE 输出缺少 mu/logvar")
                    kl = _kl_divergence(out["mu"], out["logvar"])
                    loss = loss + float(beta) * kl
                    val_recon_losses.append(float(recon.detach().cpu().item()))
                    val_kl_losses.append(float(kl.detach().cpu().item()))
                
                if kind == "label_ae":
                    if "logits" not in out:
                        raise KeyError("Label-AE 输出缺少 logits")
                    logits = out["logits"]
                    cls_loss = ce_loss_fn(logits, y)
                    loss = loss + aux_weight * cls_loss
                    
                    val_recon_losses.append(float(recon.detach().cpu().item()))
                    val_cls_losses.append(float(cls_loss.detach().cpu().item()))
                    pred = logits.argmax(dim=1)
                    val_accs.append((pred == y).float().mean().item())

                val_losses.append(float(loss.detach().cpu().item()))

            if kind == "vae":
                viz_out = model(viz_x)
                if "mu" not in viz_out:
                    raise KeyError("VAE 输出缺少 mu")
                viz_x_hat = model.decode(viz_out["mu"])
            else:
                viz_x_hat = model(viz_x)["x_hat"]

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        val_recon = float(np.mean(val_recon_losses)) if val_recon_losses else float("nan")
        val_kl = float(np.mean(val_kl_losses)) if val_kl_losses else float("nan")
        val_cls = float(np.mean(val_cls_losses)) if val_cls_losses else float("nan")
        val_acc = float(np.mean(val_accs)) if val_accs else float("nan")

        logger.info(
            "Epoch %d/%d | train_loss=%.6f | val_loss=%.6f | lr=%.6g%s",
            epoch,
            epochs,
            train_loss,
            val_loss,
            lr,
            (f" | beta={beta:.6g}" if beta is not None else ""),
        )
        if beta is not None:
            train_recon = float(np.mean(train_recon_losses)) if train_recon_losses else float("nan")
            train_kl = float(np.mean(train_kl_losses)) if train_kl_losses else float("nan")
            logger.info(
                "VAE 详情 | train_recon=%.6f train_kl=%.6f | val_recon=%.6f val_kl=%.6f | monitor=%s",
                train_recon,
                train_kl,
                val_recon,
                val_kl,
                monitor_key,
            )
        
        if kind == "label_ae":
            train_recon = float(np.mean(train_recon_losses)) if train_recon_losses else float("nan")
            train_cls = float(np.mean(train_cls_losses)) if train_cls_losses else float("nan")
            train_acc = float(np.mean(train_accs)) if train_accs else float("nan")
            logger.info(
                "Label-AE 详情 | train_recon=%.4f train_cls=%.4f train_acc=%.4f | val_recon=%.4f val_cls=%.4f val_acc=%.4f",
                train_recon, train_cls, train_acc, val_recon, val_cls, val_acc
            )

        recon_path = paths.output_dir / f"recon_epoch_{epoch}.png"
        _save_recon_grid(viz_x, viz_x_hat, recon_path, n=min(8, viz_x.shape[0]))
        logger.info("重建图已保存：%s", str(recon_path))

        row: dict[str, object] = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr}
        if beta is not None:
            row["beta"] = float(beta)
            row["train_recon_loss"] = float(np.mean(train_recon_losses)) if train_recon_losses else float("nan")
            row["train_kl_loss"] = float(np.mean(train_kl_losses)) if train_kl_losses else float("nan")
            row["val_recon_loss"] = val_recon
            row["val_kl_loss"] = val_kl
        
        if kind == "label_ae":
            row["train_recon_loss"] = float(np.mean(train_recon_losses)) if train_recon_losses else float("nan")
            row["train_cls_loss"] = float(np.mean(train_cls_losses)) if train_cls_losses else float("nan")
            row["train_acc"] = float(np.mean(train_accs)) if train_accs else float("nan")
            row["val_recon_loss"] = val_recon
            row["val_cls_loss"] = val_cls
            row["val_acc"] = val_acc

        metrics["epochs"].append(row)  # type: ignore[call-arg]

        monitor_value = val_loss if monitor_key == "val_loss" else val_recon
        improved = monitor_value < (best_monitor - min_delta)
        if improved:
            best_val = val_loss
            best_monitor = monitor_value
            best_epoch = epoch
            bad_epochs = 0
            ckpt = {
                "epoch": epoch,
                "best_val_loss": best_val,
                "best_monitor_key": monitor_key,
                "best_monitor_value": float(best_monitor),
                "model_state_dict": model.state_dict(),
                "config": cfg.raw,
            }
            torch.save(ckpt, paths.ckpt_best)
            logger.info("最佳 checkpoint 已保存：%s", str(paths.ckpt_best))
        else:
            if early_stop_enabled:
                bad_epochs += 1

        if scheduler is not None:
            scheduler.step()
            lr_next = float(optimizer.param_groups[0]["lr"])
            logger.info("学习率调度：lr_next=%.6g", lr_next)

        if early_stop_enabled and bad_epochs >= patience:
            logger.info("触发 EarlyStopping：连续 %d 个 epoch 未改进，提前停止于 epoch=%d", bad_epochs, epoch)
            metrics["stopped_early"] = True
            metrics["stop_epoch"] = epoch
            break

    metrics["best_epoch"] = best_epoch
    metrics["best_val_loss"] = best_val
    metrics["monitor_key"] = monitor_key
    metrics["best_monitor_value"] = float(best_monitor) if best_epoch > 0 else None
    metrics.setdefault("stopped_early", False)
    with paths.metrics_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    logger.info("训练指标已保存：%s", str(paths.metrics_json))

    return TrainResult(best_epoch=best_epoch, best_val_loss=float(best_val))
