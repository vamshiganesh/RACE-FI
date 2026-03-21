"""
Single experiment runner for offline research runs.
"""

from __future__ import annotations

import os
import time

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.config import settings
from data_pipeline.loader import load_processed_dataset
from firppc.alpha import select_alpha_spearman
from firppc.baselines import run_dbscan, run_hdbscan, run_kmeans, run_kmeanspp, run_uniform_kmeans
from firppc.clustering import firppc
from firppc.density import compute_ilds
from firppc.metrics import compute_all_metrics
from firppc.weights import apply_weight_cap, compute_auto_drw, compute_composite_weight, compute_drw
from backend.db.models import Experiment


def run_single(dataset: str, algorithm: str, seed: int = 0, k: int = 7) -> None:
    engine = create_engine(settings.database_url, future=True)
    processed = load_processed_dataset(dataset)

    X = processed["X"]
    labels_gt = processed["labels"]
    efl = processed["efl"]
    severity = processed["severity"]
    rare_group_ids = processed["rare_group_ids"]

    start = time.time()

    if algorithm == "kmeans":
        labels_pred, _ = run_kmeans(X, k=k, random_state=seed)
    elif algorithm == "kmeanspp":
        labels_pred, _ = run_kmeanspp(X, k=k, random_state=seed)
    elif algorithm == "uniform_kmeans":
        labels_pred, _ = run_uniform_kmeans(X, k=k, random_state=seed)
    elif algorithm == "dbscan":
        labels_pred = run_dbscan(X, eps=None, min_samples=5)
    elif algorithm == "hdbscan":
        labels_pred = run_hdbscan(X, min_cluster_size=max(10, k))
    elif algorithm in ("firppc", "firppc_balltree"):
        ilds_norm = compute_ilds(X)
        drw_norm = compute_drw(X, efl=efl, severity=severity)
        alpha = select_alpha_spearman(ilds_norm, drw_norm)
        W = compute_composite_weight(ilds_norm, drw_norm, alpha=alpha)
        W = apply_weight_cap(W)
        labels_pred, _, _ = firppc(X, k=k, W=W, random_state=seed)
    elif algorithm == "firppc_autodrw":
        ilds_norm = compute_ilds(X)
        drw_norm = compute_auto_drw(X, efl=efl)
        alpha = select_alpha_spearman(ilds_norm, drw_norm)
        W = compute_composite_weight(ilds_norm, drw_norm, alpha=alpha)
        W = apply_weight_cap(W)
        labels_pred, _, _ = firppc(X, k=k, W=W, random_state=seed)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    runtime_seconds = time.time() - start
    metrics = compute_all_metrics(X, labels_pred, labels_gt, rare_group_ids)

    with Session(engine) as session:
        exp = Experiment(
            run_id=os.urandom(16).hex(),
            dataset=dataset,
            algorithm=algorithm,
            alpha=float("nan"),
            seed=seed,
            k=k,
            nmi=metrics["nmi"],
            rpps=metrics["rpps"],
            ari=metrics["ari"],
            silhouette=metrics["silhouette"],
            runtime_seconds=runtime_seconds,
        )
        session.add(exp)
        session.commit()


if __name__ == "__main__":
    run_single(dataset="ihr", algorithm="firppc", seed=0, k=7)

