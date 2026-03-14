import numpy as np
from sklearn.datasets import make_regression, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml
import pandas as pd
from pathlib import Path


def synthetic_lasso_dataset(
    n_samples=500,
    n_features=100,
    n_informative=10,
    noise=0.05,
    seed=42,
):
    X, y, w_true = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        noise=noise,
        coef=True,
        random_state=seed,
    )
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    y = y - y.mean()
    return X, y, w_true


def real_diabetes_dataset(test_size=0.2, seed=0):
    data = load_diabetes()
    X = data.data
    y = data.target
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    y = (y - y.mean()) / y.std()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    return (X_train, y_train), (X_test, y_test)


def house_prices_dataset(test_size=0.2, seed=0):
    """
    House Prices: Advanced Regression Techniques (OpenML id=42165).
    Categorical columns are one-hot encoded; missing values imputed.
    """
    project_data = Path(__file__).resolve().parents[1] / "data"
    project_data.mkdir(parents=True, exist_ok=True)

    local_csv = project_data / "house_prices.csv"
    if local_csv.exists():
        df = pd.read_csv(local_csv)
    else:
        data = fetch_openml(
            name="house_prices", version=1, as_frame=True, data_home=project_data
        )
        df = data.frame
    y = df["SalePrice"].values
    X_df = df.drop(columns=["SalePrice"])

    num_cols = X_df.select_dtypes(exclude=["category", "object"]).columns
    cat_cols = X_df.columns.difference(num_cols)

    X_df[num_cols] = X_df[num_cols].apply(lambda c: c.fillna(c.median()))
    X_df[cat_cols] = X_df[cat_cols].apply(lambda c: c.fillna(c.mode().iloc[0]))

    X_df = pd.get_dummies(X_df, drop_first=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)
    y_centered = (y - y.mean()) / y.std()

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_centered, test_size=test_size, random_state=seed
    )
    return (X_train, y_train), (X_test, y_test), X_df.columns
