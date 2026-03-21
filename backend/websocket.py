from __future__ import annotations

import asyncio
import json

from fastapi import WebSocket
from redis import Redis

from backend.config import settings


CHANNEL_PREFIX = "racefi:experiment-progress"


async def experiment_progress_ws(websocket: WebSocket, job_id: str) -> None:
    """
    Streams JSON messages for a Celery job:
      { type: "progress"|"result"|"error", iteration, total, message }
    """

    channel = f"{CHANNEL_PREFIX}:{job_id}"
    await websocket.accept()

    redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    pubsub = redis_client.pubsub(ignore_subscribe_messages=True)
    pubsub.subscribe(channel)

    try:
        while True:
            message = pubsub.get_message(timeout=1.0)
            if message and message.get("type") == "message":
                payload = message.get("data")
                # Celery side publishes JSON string.
                try:
                    data = json.loads(payload)
                except Exception:
                    data = {"type": "progress", "message": str(payload)}
                await websocket.send_json(data)

                if data.get("type") in ("result", "error"):
                    break
            else:
                await asyncio.sleep(0.1)
    except Exception:
        # Best-effort: notify client.
        try:
            await websocket.send_json({"type": "error", "message": "WebSocket error"})
        except Exception:
            pass
    finally:
        try:
            pubsub.close()
        except Exception:
            pass
        try:
            await websocket.close()
        except Exception:
            pass

