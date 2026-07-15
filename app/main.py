"""AVAP FastAPI application entrypoint."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.routes import (
    admin,
    analysis,
    analytics,
    auth,
    cameras,
    events,
    integration,
    recognition,
    rules,
    system,
    users,
)
from app.bootstrap import ensure_bootstrap_admin
from app.config import settings
from app.database import init_db
from app.web import router as web_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger("avap")


async def _snapshot_retention_loop(stop: asyncio.Event) -> None:
    """Periodically delete stored snapshots older than the retention window so a
    long-running deployment can't fill the disk. Runs off the event loop thread."""
    hours = settings.snapshot_retention_hours
    if hours <= 0:
        return  # retention disabled
    interval = max(60, settings.snapshot_sweep_interval_minutes * 60)
    loop = asyncio.get_event_loop()
    while not stop.is_set():
        try:
            from app.services.storage import get_storage

            removed = await loop.run_in_executor(
                None, get_storage().purge_older_than, "snapshots", hours * 3600
            )
            if removed:
                logger.info("Snapshot retention: removed %d file(s) older than %dh", removed, hours)
        except Exception:  # pragma: no cover - sweep must never crash the app
            logger.exception("Snapshot retention sweep failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting GVision %s (env=%s)", __version__, settings.env)
    init_db()
    ensure_bootstrap_admin()
    settings.media_path.mkdir(parents=True, exist_ok=True)
    stop_retention = asyncio.Event()
    retention_task = asyncio.create_task(_snapshot_retention_loop(stop_retention))
    yield
    # Stop the retention sweep, then any running analysis pipelines cleanly.
    stop_retention.set()
    retention_task.cancel()
    try:
        await retention_task
    except (asyncio.CancelledError, Exception):  # pragma: no cover
        pass
    from app.services.ai.manager import get_manager

    get_manager().shutdown()
    logger.info("GVision shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="GVision — Gnovation Vision Analytics Platform",
        version=__version__,
        lifespan=lifespan,
    )

    # API routers
    app.include_router(auth.router)
    app.include_router(users.router)
    app.include_router(cameras.router)
    app.include_router(analysis.router)
    app.include_router(recognition.router)
    app.include_router(analytics.router)
    app.include_router(rules.router)
    app.include_router(integration.router)
    app.include_router(events.router)
    app.include_router(admin.router)
    app.include_router(system.router)

    # Web dashboard + static assets + media
    from pathlib import Path

    app.include_router(web_router)
    pkg_static = Path(__file__).resolve().parent / "web" / "static"
    app.mount("/static", StaticFiles(directory=str(pkg_static)), name="static")

    settings.media_path.mkdir(parents=True, exist_ok=True)
    app.mount("/media", StaticFiles(directory=str(settings.media_path)), name="media")

    return app


app = create_app()
