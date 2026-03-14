import numpy as np


def soft_threshold(x: np.ndarray, thresh: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)


def lasso_objective(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    residual = X @ w - y
    return 0.5 * np.dot(residual, residual) + lam * np.linalg.norm(w, 1)


def gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    return X.T @ (X @ w - y)


def _lipschitz_estimate(X):
    # spectral norm squared
    return (np.linalg.norm(X, ord=2) ** 2) + 1e-12


def gradient_descent(X, y, step_size=None, max_iter=500, tol=1e-6):
    if step_size is None:
        step_size = 1e-4
    w = np.zeros(X.shape[1])
    history = []
    for k in range(max_iter):
        grad = gradient(X, y, w)
        grad = np.clip(grad, -1e3, 1e3)
        w_new = w - step_size * grad
        rel_change = np.linalg.norm(w_new - w) / max(1.0, np.linalg.norm(w))
        w = w_new
        history.append((k, rel_change))
        if rel_change < tol:
            break
    return w, history


def proximal_gradient_descent(X, y, lam=0.1, step_size=None, max_iter=500, tol=1e-6):
    if step_size is None:
        L = _lipschitz_estimate(X)
        step_size = 1.0 / (L + 1e-12)
    w = np.zeros(X.shape[1])
    history = []
    for k in range(max_iter):
        grad = gradient(X, y, w)
        w_temp = w - step_size * grad
        w_new = soft_threshold(w_temp, step_size * lam)
        rel_change = np.linalg.norm(w_new - w) / max(1.0, np.linalg.norm(w))
        obj = lasso_objective(X, y, w_new, lam)
        history.append((k, obj))
        w = w_new
        if rel_change < tol:
            break
    return w, history


def fista(X, y, lam=0.1, step_size=None, max_iter=500, tol=1e-6):
    if step_size is None:
        L = _lipschitz_estimate(X)
        step_size = 1.0 / (L + 1e-12)
    w = np.zeros(X.shape[1])
    z = w.copy()
    t = 1.0
    history = []
    for k in range(max_iter):
        grad = gradient(X, y, z)
        w_new = soft_threshold(z - step_size * grad, step_size * lam)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + (t - 1) / t_new * (w_new - w)
        rel_change = np.linalg.norm(w_new - w) / max(1.0, np.linalg.norm(w))
        obj = lasso_objective(X, y, w_new, lam)
        history.append((k, obj))
        w, t = w_new, t_new
        if rel_change < tol:
            break
    return w, history


def dynamic_soft_threshold_proximal(
    X,
    y,
    lam=0.1,
    step_size=None,
    alpha=0.5,
    max_iter=600,
    tol=1e-6,
):
    """
    Proximal gradient with per-coordinate dynamic thresholds.
    Threshold scales with 1 / (|w_i| + eps), encouraging early pruning
    of tiny coefficients and gentler shrinkage on larger ones.
    """
    if step_size is None:
        L = _lipschitz_estimate(X)
        step_size = 1.0 / (L + 1e-12)
    eps = 1e-8
    w = np.zeros(X.shape[1])
    history = []
    for k in range(max_iter):
        grad = gradient(X, y, w)
        w_temp = w - step_size * grad
        dynamic_thresh = step_size * lam * (1.0 + alpha / (np.abs(w) + eps))
        w_new = soft_threshold(w_temp, dynamic_thresh)
        rel_change = np.linalg.norm(w_new - w) / max(1.0, np.linalg.norm(w))
        obj = lasso_objective(X, y, w_new, lam)
        history.append((k, obj))
        w = w_new
        if rel_change < tol:
            break
    return w, history


def adaptive_proximal_gradient(
    X,
    y,
    lam=0.1,
    step_size=1e-2,
    beta=0.9,
    rho=0.95,
    lam_decay=0.995,
    lam_min=1e-4,
    max_iter=800,
    tol=1e-6,
):
    w = np.zeros(X.shape[1])
    momentum = np.zeros_like(w)
    second_moment = np.zeros_like(w)
    history = []
    lam_t = lam
    eps = 1e-8
    for k in range(max_iter):
        grad = gradient(X, y, w)
        second_moment = rho * second_moment + (1 - rho) * grad * grad
        adaptive_lr = step_size / (np.sqrt(second_moment) + eps)
        momentum = beta * momentum + adaptive_lr * grad
        w_temp = w - momentum
        lam_t = max(lam_min, lam_t * lam_decay)
        w_new = soft_threshold(w_temp, adaptive_lr * lam_t)
        rel_change = np.linalg.norm(w_new - w) / max(1.0, np.linalg.norm(w))
        obj = lasso_objective(X, y, w_new, lam_t)
        history.append((k, obj, lam_t))
        w = w_new
        if rel_change < tol:
            break
    return w, history
