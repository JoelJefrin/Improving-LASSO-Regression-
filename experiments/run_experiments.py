import time
import json
import pathlib
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src import algorithms as algo
from src import data as data_utils
from src import metrics
from sklearn.linear_model import Lasso, Ridge

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_baselines(X_train, y_train, X_test, y_test, lam=0.1):
    results = []

    def record(name, w, history, runtime):
        m = metrics.summary_metrics(X_train, y_train, X_test, y_test, w)
        results.append(
            {
                "algorithm": name,
                "runtime_sec": runtime,
                "train_mse": m["train_mse"],
                "test_mse": m["test_mse"],
                "sparsity": m["sparsity"],
                "nnz": m["nnz"],
                "history": history,
            }
        )

    t0 = time.perf_counter()
    w_pgd, hist_pgd = algo.proximal_gradient_descent(
        X_train, y_train, lam=lam, max_iter=400
    )
    record("Proximal Gradient", w_pgd, hist_pgd, time.perf_counter() - t0)

    t0 = time.perf_counter()
    w_fista, hist_fista = algo.fista(X_train, y_train, lam=lam, max_iter=400)
    record("FISTA", w_fista, hist_fista, time.perf_counter() - t0)

    t0 = time.perf_counter()
    w_adapt, hist_adapt = algo.adaptive_proximal_gradient(
        X_train,
        y_train,
        lam=lam,
        step_size=5e-3,
        beta=0.9,
        rho=0.95,
        lam_decay=0.997,
        lam_min=1e-4,
        max_iter=600,
    )
    record("Adaptive Proximal", w_adapt, hist_adapt, time.perf_counter() - t0)

    t0 = time.perf_counter()
    w_dyn, hist_dyn = algo.dynamic_soft_threshold_proximal(
        X_train, y_train, lam=lam, alpha=0.5, max_iter=500
    )
    record(
        "Dynamic Soft-Threshold (ours)",
        w_dyn,
        hist_dyn,
        time.perf_counter() - t0,
    )

    t0 = time.perf_counter()
    sk_lasso = Lasso(alpha=lam, max_iter=2000)
    sk_lasso.fit(X_train, y_train)
    w_skl = sk_lasso.coef_
    record("sklearn Lasso", w_skl, [], time.perf_counter() - t0)

    t0 = time.perf_counter()
    sk_ridge = Ridge(alpha=lam)
    sk_ridge.fit(X_train, y_train)
    w_ridge = sk_ridge.coef_
    record("sklearn Ridge", w_ridge, [], time.perf_counter() - t0)

    return results


def plot_loss_histories(results, title_prefix, outfile):
    plt.figure(figsize=(7, 4))
    for res in results:
        if not res["history"]:
            continue
        hist = res["history"]
        if len(hist[0]) == 2:
            steps, objs = zip(*hist)
        else:
            steps, objs, _ = zip(*hist)
        plt.plot(steps, objs, label=res["algorithm"])
    plt.xlabel("Iteration")
    plt.ylabel("Objective")
    plt.title(f"{title_prefix} Loss vs Iterations")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()


def plot_runtime_bar(results, outfile):
    plt.figure(figsize=(6, 3))
    names = [r["algorithm"] for r in results]
    runtimes = [r["runtime_sec"] for r in results]
    plt.bar(names, runtimes, color="#4c72b0")
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Seconds")
    plt.title("Runtime Comparison")
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()


def plot_sparsity_lambda(X_train, y_train, outfile):
    lambdas = np.geomspace(1e-3, 1.0, num=8)
    sparsities = []
    mses = []
    for lam in lambdas:
        w, _ = algo.proximal_gradient_descent(X_train, y_train, lam=lam, max_iter=300)
        sparsities.append(metrics.sparsity_ratio(w))
        mses.append(metrics.mse(X_train, y_train, w))
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.set_xscale("log")
    ax1.plot(lambdas, sparsities, marker="o", color="#1f77b4")
    ax1.set_xlabel("lambda")
    ax1.set_ylabel("Sparsity ratio", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(lambdas, mses, marker="s", color="#d62728")
    ax2.set_ylabel("Train MSE", color="#d62728")
    plt.title("Sparsity & Error vs Lambda (PGD)")
    fig.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close(fig)


def save_summary(results, outfile):
    rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k != "history"}
        rows.append(row)
    pd.DataFrame(rows).to_csv(outfile, index=False)


def main():
    np.random.seed(0)

    # House Prices dataset (OpenML 42165)
    (Xtr, ytr), (Xte, yte), feature_names = data_utils.house_prices_dataset()
    lam = 0.05
    results_house = run_baselines(Xtr, ytr, Xte, yte, lam=lam)

    plot_loss_histories(
        results_house, "House Prices", OUTPUT_DIR / "loss_curves_house.png"
    )
    plot_runtime_bar(results_house, OUTPUT_DIR / "runtime_comparison_house.png")
    save_summary(results_house, OUTPUT_DIR / "metrics_house.csv")

    summary = {"house_prices": results_house}
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Experiments complete. Outputs saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
