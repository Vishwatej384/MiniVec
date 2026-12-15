from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..config import ROOT
from ..engine import Engine
from ..errors import Conflict, Missing
from .routes import router


def create_app(root: Path = ROOT) -> FastAPI:
    """Create the HTTP service with an isolated storage root."""
    app = FastAPI(title="MiniVec", version="0.1")
    app.state.engine = Engine(root)
    app.include_router(router)

    @app.exception_handler(Missing)
    @app.exception_handler(ValueError)
    async def error(request: Request, exc: Exception) -> JSONResponse:
        code = (
            404
            if isinstance(exc, Missing)
            else 409
            if isinstance(exc, Conflict)
            else 422
        )
        return JSONResponse(status_code=code, content={"detail": str(exc)})

    return app
