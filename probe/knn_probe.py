from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from .common import eval_split, standardize_infer, standardize_train


def run_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    ks: Iterable[int],
    clip: float,
) -> None:
    Xn, scaler = standardize_train(X_train, clip=clip)
    std_splits = {name: (standardize_infer(X, scaler, clip=clip), y) for name, (X, y) in splits.items()}

    for k in ks:
        clf = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        clf.fit(Xn, y_train)
        print(f"[kNN] k={k} clip={clip}")
        pred_train = clf.predict(Xn)
        acc_train = (pred_train == y_train).mean()
        # macro_f1 on train
        from sklearn.metrics import f1_score

        f1_train = f1_score(y_train, pred_train, average="macro")
        print(f"[train] accuracy={acc_train:.4f} | macro_f1={f1_train:.4f}")
        for name, (Xs, y) in std_splits.items():
            pred = clf.predict(Xs)
            acc = (pred == y).mean()
            f1 = f1_score(y, pred, average="macro")
            print(f"[{name}] accuracy={acc:.4f} | macro_f1={f1:.4f}")


