from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db.models import Experiment
from backend.jobs.tasks import run_experiment_job


router = APIRouter()


class RunExperimentRequest(BaseModel):
    dataset: str
    algorithm: str
    n_runs: int
    k: int


def _get_session() -> Session:
    engine = create_engine(settings.database_url, future=True)
    return Session(engine)


@router.post("/run-experiment")
def run_experiment(req: RunExperimentRequest) -> dict[str, Any]:
    job_id = run_experiment_job.delay(
        dataset=req.dataset,
        algorithm=req.algorithm,
        n_runs=req.n_runs,
        k=req.k,
    ).id
    return {"job_id": job_id}


def _aggregate_rows(rows: list[Experiment]) -> dict[str, Any]:
    def agg(getter):
        vals = np.array([getter(r) for r in rows], dtype=float)
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return {
        "nmi": agg(lambda r: r.nmi),
        "rpps": agg(lambda r: r.rpps),
        "ari": agg(lambda r: r.ari),
        "silhouette": agg(lambda r: r.silhouette),
    }


@router.get("/results/{dataset}")
def results_for_dataset(dataset: str) -> dict[str, Any]:
    with _get_session() as session:
        stmt = select(Experiment).where(Experiment.dataset == dataset)
        rows = session.execute(stmt).scalars().all()

    # Group by algorithm.
    by_algo: dict[str, list[Experiment]] = {}
    for r in rows:
        by_algo.setdefault(r.algorithm, []).append(r)

    out = {algo: _aggregate_rows(rs) for algo, rs in by_algo.items()}
    return {"dataset": dataset, "results": out}


@router.get("/results/{dataset}/{algorithm}")
def results_for_dataset_algorithm(dataset: str, algorithm: str) -> dict[str, Any]:
    with _get_session() as session:
        stmt = select(Experiment).where(Experiment.dataset == dataset, Experiment.algorithm == algorithm)
        rows = session.execute(stmt).scalars().all()

    out = _aggregate_rows(rows)
    out["runs"] = [
        {
            "seed": int(r.seed),
            "nmi": float(r.nmi),
            "rpps": float(r.rpps),
            "ari": float(r.ari),
            "silhouette": float(r.silhouette),
            "runtime_seconds": float(r.runtime_seconds),
        }
        for r in rows
    ]
    return {"dataset": dataset, "algorithm": algorithm, "results": out}

