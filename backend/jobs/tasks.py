from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np
import redis
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db.models import Experiment
from backend.websocket import CHANNEL_PREFIX
from backend.jobs.worker import celery
from data_pipeline.loader import load_processed_dataset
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
from firppc.weights import apply_weight_cap, compute_auto_drw, compute_composite_weight, compute_drw


def _publish(redis_client: redis.Redis, job_id: str, payload: dict[str, Any]) -> None:
    channel = f"{CHANNEL_PREFIX}:{job_id}"
    redis_client.publish(channel, json.dumps(payload))


def _run_one(
    X: np.ndarray,
    labels_gt: np.ndarray,
    efl: np.ndarray,
    severity: np.ndarray,
    rare_group_ids: list,
    algorithm: str,
    seed: int,
    k: int,
) -> tuple[np.ndarray, dict[str, float]]:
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

    metrics = compute_all_metrics(X, labels_pred, labels_gt, rare_group_ids)
    return labels_pred, metrics


@celery.task(name="backend.jobs.tasks.run_experiment_job")
def run_experiment_job(dataset: str, algorithm: str, n_runs: int, k: int) -> dict[str, Any]:
    """
    Runs n_runs seeds and stores each individual run in PostgreSQL.
    Publishes progress messages to Redis so the frontend can animate.
    """

    # Celery exposes task request id; use it as job_id.
    job_id = run_experiment_job.request.id  # type: ignore[attr-defined]
    redis_client = redis.Redis.from_url(settings.redis_url)
    _publish(
        redis_client,
        job_id,
        {
            "type": "progress",
            "iteration": 0,
            "total": int(n_runs),
            "message": "Starting experiment",
        },
    )

    engine = create_engine(settings.database_url, future=True)
    processed = load_processed_dataset(dataset)
    X = processed["X"]
    labels_gt = processed["labels"]
    efl = processed["efl"]
    severity = processed["severity"]
    rare_group_ids = processed["rare_group_ids"]

    with Session(engine) as session:
        for seed in range(int(n_runs)):
            start = time.time()
            _labels_pred, metrics = _run_one(
                X=X,
                labels_gt=labels_gt,
                efl=efl,
                severity=severity,
                rare_group_ids=rare_group_ids,
                algorithm=algorithm,
                seed=seed,
                k=k,
            )
            runtime_seconds = time.time() - start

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

            _publish(
                redis_client,
                job_id,
                {
                    "type": "progress",
                    "iteration": seed + 1,
                    "total": int(n_runs),
                    "message": f"Completed seed {seed + 1}/{n_runs}",
                },
            )

    result_payload = {"type": "result", "iteration": int(n_runs), "total": int(n_runs), "message": "Done"}
    _publish(redis_client, job_id, result_payload)
    return result_payload

