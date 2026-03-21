"""
Master experiment runner.

This script is intended for offline research execution.
It runs multiple seeds for each dataset/algorithm, computes metrics,
stores each individual run in PostgreSQL, and writes a JSON summary.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from firppc.alpha import select_alpha_spearman
from firppc.baselines import (
    run_dbscan,
    run_hdbscan,
    run_kmeans,
    run_kmeanspp,
    run_uniform_kmeans,
)
from firppc.clustering import firppc
from firppc.density import compute_ilds
from firppc.metrics import compute_all_metrics
from firppc.weights import apply_weight_cap, compute_composite_weight, compute_drw

from data_pipeline.loader import load_processed_dataset
from backend.db.models import Experiment


DATASETS = ["ihr", "ieee_cis", "paysim"]


ALGORITHMS = [
    "kmeans",
    "kmeanspp",
    "dbscan",
    "hdbscan",
    "uniform_kmeans",
    "firppc",
    "firppc_balltree",
    "firppc_autodrw",
]


def _get_engine():
    from backend.config import settings

    return create_engine(settings.database_url, future=True)


def _run_one(X: np.ndarray, labels_gt: np.ndarray, efl: np.ndarray, severity: np.ndarray, rare_group_ids: list, dataset: str, algorithm: str, seed: int, k: int):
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
        from firppc.weights import compute_auto_drw
        ilds_norm = compute_ilds(X)
        drw_norm = compute_auto_drw(X, efl=efl)
        alpha = select_alpha_spearman(ilds_norm, drw_norm)
        W = compute_composite_weight(ilds_norm, drw_norm, alpha=alpha)
        W = apply_weight_cap(W)
        labels_pred, _, _ = firppc(X, k=k, W=W, random_state=seed)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    metrics = compute_all_metrics(X, labels_pred, labels_gt, rare_group_ids)
    return labels_pred, metrics


def run_all(n_runs: int = 30, k: int = 7) -> None:
    engine = _get_engine()

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    session_maker = lambda: Session(engine)

    all_summaries: dict[str, dict[str, dict[str, float]]] = {}

    for dataset in DATASETS:
        processed = load_processed_dataset(dataset)
        X = processed["X"]
        labels_gt = processed["labels"]
        efl = processed["efl"]
        severity = processed["severity"]
        rare_group_ids = processed["rare_group_ids"]

        for algorithm in ALGORITHMS:
            run_rows = []
            for seed in range(n_runs):
                start = time.time()
                labels_pred, metrics = _run_one(X, labels_gt, efl, severity, rare_group_ids, dataset, algorithm, seed, k=k)
                runtime_seconds = time.time() - start

                with session_maker() as session:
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

                run_rows.append({"seed": seed, **metrics, "wall_time_seconds": runtime_seconds})

            # Mean/std summary for console display.
            summary = {}
            for metric_key in ["nmi", "rpps", "ari", "silhouette"]:
                vals = np.array([r[metric_key] for r in run_rows], dtype=float)
                summary[metric_key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            all_summaries.setdefault(dataset, {})[algorithm] = summary

        out_json = results_dir / f"{dataset}_summary.json"
        out_json.write_text(json.dumps(all_summaries[dataset], indent=2))

    print("Experiment runs completed.")


if __name__ == "__main__":
    run_all()

