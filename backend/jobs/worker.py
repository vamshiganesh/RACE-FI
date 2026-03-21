from __future__ import annotations

from celery import Celery

from backend.config import settings


celery_app = Celery(
    "racefi",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

# Celery CLI looks for a module-level variable named `celery` by default.
celery = celery_app

