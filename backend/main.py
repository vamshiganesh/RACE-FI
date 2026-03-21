from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.db.models import Base
from backend.routes.cluster import router as cluster_router
from backend.routes.experiment import router as experiment_router
from backend.routes.export import router as export_router
from backend.routes.weights import router as weights_router
from backend.websocket import experiment_progress_ws

from sqlalchemy import create_engine


def create_app() -> FastAPI:
    app = FastAPI(title="RACE-FI Backend")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def _startup() -> None:
        engine = create_engine(settings.database_url, future=True)
        Base.metadata.create_all(bind=engine)

    # Routers
    app.include_router(experiment_router)
    app.include_router(weights_router)
    app.include_router(cluster_router)
    app.include_router(export_router)

    @app.websocket("/experiment-progress/{job_id}")
    async def ws_endpoint(websocket, job_id: str):
        await experiment_progress_ws(websocket, job_id)

    return app


app = create_app()

