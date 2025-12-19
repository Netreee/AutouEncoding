from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .common import eval_split, standardize_infer, standardize_train


def run_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_estimators: int,
    max_depth: int | None,
    clip: float,
) -> None:
    # 虽然 RF 对尺度不敏感，但保持标准化一致
    Xn, scaler = standardize_train(X_train, clip=clip)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(Xn, y_train)

    def predict_fn(X: np.ndarray) -> np.ndarray:
        Xs = standardize_infer(X, scaler, clip=clip)
        return clf.predict(Xs)

    print(f"[RandomForest] trees={n_estimators} max_depth={max_depth} clip={clip}")
    eval_split("train", X_train, y_train, predict_fn)
    for name, (X, y) in splits.items():
        eval_split(name, X, y, predict_fn)


