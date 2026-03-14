import numpy as np
from sklearn.metrics import mean_squared_error


def sparsity_ratio(w):
    if w.size == 0:
        return 0.0
    return (np.abs(w) < 1e-8).sum() / w.size


def mse(X, y, w):
    pred = X @ w
    return mean_squared_error(y, pred)


def summary_metrics(X_train, y_train, X_test, y_test, w):
    return {
        "train_mse": mse(X_train, y_train, w),
        "test_mse": mse(X_test, y_test, w),
        "sparsity": sparsity_ratio(w),
        "nnz": int((np.abs(w) >= 1e-8).sum()),
    }
