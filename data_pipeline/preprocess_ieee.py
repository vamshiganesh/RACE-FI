from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _label_encode_series(s: pd.Series) -> pd.Series:
    # Factorize keeps deterministic ordering for a given dataset.
    codes, _ = pd.factorize(s.fillna("__MISSING__"), sort=True)
    return pd.Series(codes, index=s.index)


def _infer_card_type_column(df: pd.DataFrame) -> str | None:
    candidates = [c for c in df.columns if "card" in c.lower() and "type" in c.lower()]
    if candidates:
        return candidates[0]
    # Common IEEE-CIS column names are often like `card4`.
    for c in df.columns:
        if c.lower() == "card4":
            return c
    return None


def _card_type_to_severity(v) -> float:
    if pd.isna(v):
        return 1.0
    s = str(v).strip().lower()
    if "debit" in s:
        return 2.5
    if "credit" in s:
        return 5.0
    return 1.0


def preprocess_ieee(
    output_path: str | None = None,
    raw_dir: str | None = None,
    n_total: int = 50_000,
    d: int = 10,
    random_state: int = 42,
) -> str:
    """
    Preprocess IEEE-CIS dataset (best-effort implementation matching your spec).

    Expected raw files under:
      data/raw/ieee-cis/train_transaction.csv
      data/raw/ieee-cis/train_identity.csv
    """

    rng = np.random.default_rng(random_state)
    if raw_dir is None:
        raw_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "ieee-cis")

    train_transaction = os.path.join(raw_dir, "train_transaction.csv")
    train_identity = os.path.join(raw_dir, "train_identity.csv")

    df_tx = pd.read_csv(train_transaction)
    df_id = pd.read_csv(train_identity)

    if "TransactionID" not in df_tx.columns or "TransactionID" not in df_id.columns:
        raise ValueError("Expected TransactionID column in both IEEE CSVs.")

    df = df_tx.merge(df_id, on="TransactionID", how="left")

    # Drop columns with >50% missing.
    missing_frac = df.isna().mean()
    df = df.loc[:, missing_frac <= 0.5].copy()

    # Separate target/label (if present).
    label_col = "isFraud" if "isFraud" in df.columns else None

    # Fill numeric nulls with median; encode categoricals.
    for col in df.columns:
        if col == label_col:
            continue
        if df[col].dtype == "O" or str(df[col].dtype).startswith("category"):
            df[col] = _label_encode_series(df[col])
        else:
            med = float(df[col].median())
            df[col] = df[col].fillna(med)

    # Identify EFL source.
    if "TransactionAmt" not in df.columns:
        raise ValueError("Expected TransactionAmt column for EFL.")
    efl = df["TransactionAmt"].to_numpy(dtype=float)

    # Labels / rare groups: default to isFraud if present, else assume zeros.
    if label_col is not None:
        labels = df[label_col].to_numpy(dtype=int)
    else:
        labels = np.zeros(df.shape[0], dtype=int)

    rare_group_ids = [1] if np.any(labels == 1) else []

    # Severity based on card type.
    card_col = _infer_card_type_column(df)
    if card_col is None:
        severity = np.ones(df.shape[0], dtype=float)
    else:
        severity = df[card_col].apply(_card_type_to_severity).to_numpy(dtype=float)

    # Build feature matrix: drop obvious identifiers and label.
    drop_cols = {"TransactionID", label_col}
    features_df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    X_full = features_df.to_numpy(dtype=float)

    # Stratified subsample if labels exist; otherwise take first n_total.
    if label_col is not None and rare_group_ids:
        fraud_idx = np.where(labels == 1)[0]
        normal_idx = np.where(labels == 0)[0]
        # Maintain observed fraud ratio approximately.
        fraud_target = min(len(fraud_idx), int(round(n_total * (len(fraud_idx) / len(labels)))))
        normal_target = n_total - fraud_target
        normal_target = min(len(normal_idx), max(0, normal_target))
        picked_fraud = rng.choice(fraud_idx, size=fraud_target, replace=False) if fraud_target > 0 else np.array([], dtype=int)
        picked_normal = rng.choice(normal_idx, size=normal_target, replace=False) if normal_target > 0 else np.array([], dtype=int)
        picked = np.concatenate([picked_fraud, picked_normal])
    else:
        picked = np.arange(min(n_total, X_full.shape[0]))

    X = X_full[picked]
    labels = labels[picked]
    efl = efl[picked]
    severity = severity[picked]

    # Standardize then PCA.
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(d, X_scaled.shape[1]), random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    # If fewer than d components are available, keep as-is.
    X_pca = X_pca[:, : min(d, X_pca.shape[1])]

    Path(os.path.dirname(output_path or "")).mkdir(parents=True, exist_ok=True)

    if output_path is None:
        output_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "ieee_cis.npz")
        output_path = os.path.abspath(output_path)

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
    preprocess_ieee()

