"""API server. Run from the backend folder:  uvicorn app.main:app --host 127.0.0.1 --port 8000

Run a single process: live chat progress is held in memory.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .agent.loop import BotRunner
from .api import auth, chat, config, dashboard
from .core.settings import ROOT_DIR, get_settings

log = logging.getLogger("metabot")


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        if not settings.secret_key or not settings.admin_password:
            raise RuntimeError("ADMIN_PASSWORD and SECRET_KEY must be set. Run: python -m scripts.init_env")
        app.state.runner = BotRunner()
        await app.state.runner.fail_interrupted("chat")
        yield
        await app.state.runner.shutdown()

    app = FastAPI(title="metaBot", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    for module in (auth, chat, dashboard, config):
        app.include_router(module.router)

    # Serve the built frontend when present, so production needs only this process and the worker.
    dist = ROOT_DIR / "frontend" / "dist"
    if dist.is_dir():
        class SinglePageApp(StaticFiles):
            async def get_response(self, path, scope):
                from starlette.exceptions import HTTPException
                try:
                    return await super().get_response(path, scope)
                except HTTPException as exc:
                    if exc.status_code != 404 or path.startswith("api"):
                        raise
                    return await super().get_response("index.html", scope)

        app.mount("/", SinglePageApp(directory=dist, html=True), name="web")
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
app = create_app()
