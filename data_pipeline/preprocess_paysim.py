from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def preprocess_paysim(
    output_path: str | None = None,
    raw_dir: str | None = None,
    n_total: int = 50_000,
    d: int = 10,
    random_state: int = 42,
) -> str:
    """
    Preprocess PaySim dataset (best-effort matching your spec).

    Expected raw file under:
      data/raw/paysim/PS_20174392719_1491204439457_log.csv
    """

    rng = np.random.default_rng(random_state)
    if raw_dir is None:
        raw_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "paysim")

    raw_csv = os.path.join(raw_dir, "PS_20174392719_1491204439457_log.csv")
    df = pd.read_csv(raw_csv)

    if "isFraud" not in df.columns:
        raise ValueError("Expected isFraud column in PaySim CSV.")
    if "type" not in df.columns:
        raise ValueError("Expected type column in PaySim CSV.")
    if "amount" not in df.columns:
        raise ValueError("Expected amount column in PaySim CSV.")

    # Stratified subsample of 50,000 rows maintaining 0.13% fraud rate.
    fraud_rate = 0.0013
    n_fraud_target = int(round(n_total * fraud_rate))
    n_fraud_target = max(1, min(n_fraud_target, int(df["isFraud"].sum())))

    fraud_df = df[df["isFraud"] == 1]
    normal_df = df[df["isFraud"] == 0]

    fraud_pick = fraud_df.sample(n=n_fraud_target, random_state=random_state, replace=False)
    n_normal_target = n_total - n_fraud_target
    normal_pick = normal_df.sample(n=n_normal_target, random_state=random_state, replace=False)

    df_s = pd.concat([fraud_pick, normal_pick], axis=0).sample(frac=1, random_state=random_state).reset_index(drop=True)

    # One-hot encode type
    type_dummies = pd.get_dummies(df_s["type"], prefix="type")
    df_feat = pd.concat([type_dummies, df_s], axis=1)

    feature_cols = []
    # Keep all one-hot type columns.
    feature_cols.extend([c for c in type_dummies.columns])

    # Features specified by the paper/spec.
    wanted = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    for col in wanted:
        if col not in df_feat.columns:
            raise ValueError(f"Missing PaySim feature column: {col}")
        feature_cols.append(col)

    X_raw = df_feat[feature_cols].to_numpy(dtype=float)

    X_scaled = StandardScaler().fit_transform(X_raw)
    pca = PCA(n_components=min(d, X_scaled.shape[1]), random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)[:, : min(d, X_scaled.shape[1])]

    efl = df_s["amount"].to_numpy(dtype=float)

    # Severity rules:
    #  - isFraud=10.0
    #  - type==TRANSFER=2.5
    #  - others=1.0
    severity = np.ones(df_s.shape[0], dtype=float)
    severity[df_s["isFraud"].to_numpy(dtype=int) == 1] = 10.0
    severity[df_s["type"].astype(str) == "TRANSFER"] = np.where(
        df_s["isFraud"].to_numpy(dtype=int) == 1, 10.0, 2.5
    )

    labels = df_s["isFraud"].to_numpy(dtype=int)
    rare_group_ids = [1]  # fraud label

    if output_path is None:
        output_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "paysim.npz")
        output_path = os.path.abspath(output_path)

    _ensure_dir(os.path.dirname(output_path))
    np.savez(
        output_path,
        X=X_pca.astype(float),
        labels=labels,
        efl=efl.astype(float),
        severity=severity.astype(float),
        rare_group_ids=np.array(rare_group_ids, dtype=int),
    )
    return output_path


if __name__ == "__main__":
    preprocess_paysim()

