from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from probe.common import load_latents
from probe.knn_probe import run_knn
from probe.logreg_probe import run_logreg
from probe.mlp_probe import run_mlp
from probe.rf_probe import run_random_forest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe 评估（LogReg / kNN / RandomForest / MLP）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("output_dir", type=str, help="训练结果目录（包含 latents_*.npz）")
    parser.add_argument("--train-split", choices=["train", "trainval"], default="train", help="使用的训练 split")
    parser.add_argument("--probe", choices=["logreg", "knn", "rf", "mlp"], default="logreg", help="选择探针类型")
    parser.add_argument("--clip", type=float, default=0.0, help="标准化前裁剪 latent 的绝对值上限；0 表示不裁剪")

    # logreg
    parser.add_argument("--C", type=float, default=1.0, help="LogReg 正则系数倒数")
    parser.add_argument("--max-iter", type=int, default=5000, help="LogReg 最大迭代步数")
    parser.add_argument("--solver", choices=["lbfgs", "saga"], default="lbfgs", help="LogReg 求解器")

    # knn
    parser.add_argument("--knn-ks", type=str, default="1,3,5,7", help="kNN 的 k 列表，逗号分隔")

    # random forest
    parser.add_argument("--rf-trees", type=int, default=200, help="RandomForest n_estimators")
    parser.add_argument("--rf-max-depth", type=int, default=None, help="RandomForest max_depth")

    # mlp
    parser.add_argument("--mlp-lr", type=float, default=1e-3, help="MLP 学习率")
    parser.add_argument("--mlp-batch-size", type=int, default=512, help="MLP batch size")
    parser.add_argument("--mlp-epochs", type=int, default=20, help="MLP 训练轮数")
    parser.add_argument("--mlp-dropout", type=float, default=0.2, help="MLP dropout")

    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    train_path = out_dir / "latents_train.npz"
    val_path = out_dir / "latents_val.npz"
    test_path = out_dir / "latents_test.npz"

    # 加载训练数据
    if args.train_split == "train":
        X_train, y_train = load_latents(train_path)
    else:
        Xt, yt = load_latents(train_path)
        Xv, yv = load_latents(val_path)
        X_train = np.concatenate([Xt, Xv], axis=0)
        y_train = np.concatenate([yt, yv], axis=0)

    # 准备评估 splits
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if val_path.exists():
        splits["val"] = load_latents(val_path)
    if test_path.exists():
        splits["test"] = load_latents(test_path)

    if args.probe == "logreg":
        run_logreg(
            X_train,
            y_train,
            splits,
            C=args.C,
            max_iter=args.max_iter,
            solver=args.solver,
            clip=args.clip,
        )
    elif args.probe == "knn":
        ks = [int(k) for k in args.knn_ks.split(",") if k.strip()]
        run_knn(X_train, y_train, splits, ks=ks, clip=args.clip)
    elif args.probe == "rf":
        run_random_forest(
            X_train,
            y_train,
            splits,
            n_estimators=args.rf_trees,
            max_depth=args.rf_max_depth,
            clip=args.clip,
        )
    elif args.probe == "mlp":
        run_mlp(
            X_train,
            y_train,
            splits,
            clip=args.clip,
            lr=args.mlp_lr,
            batch_size=args.mlp_batch_size,
            epochs=args.mlp_epochs,
            dropout=args.mlp_dropout,
        )


if __name__ == "__main__":
    main()

