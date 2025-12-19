from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .common import eval_split, standardize_infer, standardize_train


def run_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    C: float,
    max_iter: int,
    solver: str,
    clip: float,
) -> None:
    Xn, scaler = standardize_train(X_train, clip=clip)
    clf = LogisticRegression(
        max_iter=max_iter,
        C=C,
        n_jobs=-1,
        multi_class="multinomial",
        solver=solver,
    )
    clf.fit(Xn, y_train)

    def predict_fn(X: np.ndarray) -> np.ndarray:
        Xs = standardize_infer(X, scaler, clip=clip)
        return clf.predict(Xs)

    print(f"[LogReg] C={C} solver={solver} max_iter={max_iter} clip={clip}")
    eval_split("train", X_train, y_train, predict_fn)
    for name, (X, y) in splits.items():
        eval_split(name, X, y, predict_fn)


