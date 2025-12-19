from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 复用 probe 的公共工具
from probe.common import eval_split, load_latents, standardize_infer, standardize_train


def _load_all_latents(out_dir: Path, train_split: str) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    train_path = out_dir / "latents_train.npz"
    val_path = out_dir / "latents_val.npz"
    test_path = out_dir / "latents_test.npz"

    if train_split == "train":
        X_train, y_train = load_latents(train_path)
    else:
        Xt, yt = load_latents(train_path)
        Xv, yv = load_latents(val_path)
        X_train = np.concatenate([Xt, Xv], axis=0)
        y_train = np.concatenate([yt, yv], axis=0)

    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if val_path.exists():
        splits["val"] = load_latents(val_path)
    if test_path.exists():
        splits["test"] = load_latents(test_path)
    return X_train, y_train, splits


def _collect_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "probe": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def probe_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    C: float = 1.0,
    max_iter: int = 5000,
    solver: str = "lbfgs",
    clip: float = 0.0,
) -> Dict[str, dict[str, float]]:
    Xn, scaler = standardize_train(X_train, clip=clip)
    clf = LogisticRegression(
        max_iter=max_iter,
        C=C,
        n_jobs=-1,
        multi_class="multinomial",
        solver=solver,
    )
    clf.fit(Xn, y_train)

    def predict(X: np.ndarray) -> np.ndarray:
        Xs = standardize_infer(X, scaler, clip=clip)
        return clf.predict(Xs)

    results = {"train": _collect_metrics("logreg", y_train, predict(X_train))}
    for name, (X, y) in splits.items():
        results[name] = _collect_metrics("logreg", y, predict(X))
    return results


def probe_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    ks: Iterable[int] = (1, 3, 5, 7),
    clip: float = 0.0,
) -> Dict[str, dict[str, float]]:
    Xn, scaler = standardize_train(X_train, clip=clip)
    std_splits = {name: (standardize_infer(X, scaler, clip=clip), y) for name, (X, y) in splits.items()}

    results: Dict[str, dict[str, float]] = {}
    for k in ks:
        clf = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        clf.fit(Xn, y_train)
        results[f"train_k{k}"] = _collect_metrics(f"knn_k{k}", y_train, clf.predict(Xn))
        for name, (Xs, y) in std_splits.items():
            results[f"{name}_k{k}"] = _collect_metrics(f"knn_k{k}", y, clf.predict(Xs))
    return results


def probe_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_estimators: int = 200,
    max_depth: int | None = None,
    clip: float = 0.0,
) -> Dict[str, dict[str, float]]:
    Xn, scaler = standardize_train(X_train, clip=clip)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(Xn, y_train)

    def predict(X: np.ndarray) -> np.ndarray:
        Xs = standardize_infer(X, scaler, clip=clip)
        return clf.predict(Xs)

    results = {"train": _collect_metrics("rf", y_train, predict(X_train))}
    for name, (X, y) in splits.items():
        results[name] = _collect_metrics("rf", y, predict(X))
    return results


class _MLPProbe(nn.Module):
    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def probe_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    clip: float = 0.0,
    lr: float = 1e-3,
    batch_size: int = 512,
    epochs: int = 20,
    dropout: float = 0.2,
) -> Dict[str, dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xn, scaler = standardize_train(X_train, clip=clip)
    X_train_t = torch.from_numpy(Xn.astype(np.float32))
    y_train_t = torch.from_numpy(y_train.astype(np.int64))
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    model = _MLPProbe(dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().cpu())
        if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            print(f"[MLP] epoch {epoch}/{epochs} loss={total_loss/len(train_loader):.4f}")

    def predict_np(X: np.ndarray) -> np.ndarray:
        Xs = standardize_infer(X, scaler, clip=clip)
        xt = torch.from_numpy(Xs.astype(np.float32)).to(device)
        with torch.no_grad():
            logits = model(xt)
            pred = logits.argmax(dim=1).cpu().numpy()
        return pred

    results = {"train": _collect_metrics("mlp", y_train, predict_np(X_train))}
    for name, (X, y) in splits.items():
        results[name] = _collect_metrics("mlp", y, predict_np(X))
    return results


def format_table(rows: list[dict[str, str]]) -> str:
    """Return markdown table string."""
    if not rows:
        return ""
    headers = rows[0].keys()
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="一键运行所有 probe，并输出表格。")
    parser.add_argument("output_dir", type=str, help="训练结果目录（包含 latents_*.npz）")
    parser.add_argument("--train-split", choices=["train", "trainval"], default="train", help="训练用的数据 split")
    parser.add_argument("--clip", type=float, default=0.0, help="标准化前裁剪 latent 的绝对值上限；0 表示不裁剪")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    X_train, y_train, splits = _load_all_latents(out_dir, args.train_split)

    results_rows: list[dict[str, str]] = []

    # 1) LogReg
    logreg_res = probe_logreg(X_train, y_train, splits, C=1.0, max_iter=5000, solver="lbfgs", clip=args.clip)
    for split, m in logreg_res.items():
        results_rows.append({"probe": f"logreg", "split": split, "acc": f"{m['accuracy']:.4f}", "macro_f1": f"{m['macro_f1']:.4f}"})

    # 2) kNN (k=1,3,5,7,10)
    knn_res = probe_knn(X_train, y_train, splits, ks=(1, 3, 5, 7, 10), clip=args.clip)
    for split, m in knn_res.items():
        results_rows.append({"probe": m["probe"], "split": split.replace("_k", " k"), "acc": f"{m['accuracy']:.4f}", "macro_f1": f"{m['macro_f1']:.4f}"})

    # 3) Random Forest
    rf_res = probe_random_forest(X_train, y_train, splits, n_estimators=200, max_depth=None, clip=args.clip)
    for split, m in rf_res.items():
        results_rows.append({"probe": "rf", "split": split, "acc": f"{m['accuracy']:.4f}", "macro_f1": f"{m['macro_f1']:.4f}"})

    # 4) MLP
    mlp_res = probe_mlp(X_train, y_train, splits, clip=args.clip, lr=1e-3, batch_size=512, epochs=20, dropout=0.2)
    for split, m in mlp_res.items():
        results_rows.append({"probe": "mlp", "split": split, "acc": f"{m['accuracy']:.4f}", "macro_f1": f"{m['macro_f1']:.4f}"})

    table = format_table(results_rows)
    out_path = out_dir / "probe_results.md"
    out_path.write_text(table, encoding="utf-8")
    print("\n=== Probe Results ===")
    print(table)
    print(f"\n结果已保存：{out_path}")


if __name__ == "__main__":
    main()

