"""FastAPI application factory with CORS, startup model loading, and privacy-safe logging."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.services.model_service import ModelService

logger = logging.getLogger("heart_risk_api")


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the HeartRiskClassifier FastAPI application."""
    settings = settings_override or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = ModelService(settings)
        service.load_artifacts()
        app.state.model_service = service
        if service.is_loaded:
            logger.info("Loaded ML pipeline: %s", service.metadata.get("selected_model_name"))
        else:
            logger.warning("Started in degraded mode: %s", service.load_error)
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Educational machine-learning API demonstrating classification on the "
            "UCI Heart Disease (Cleveland) dataset. Not for clinical or diagnostic use."
        ),
        lifespan=lifespan,
    )

    # Pre-initialize state for direct ASGI test clients that may skip lifespan
    initial_service = ModelService(settings)
    initial_service.load_artifacts()
    app.state.model_service = initial_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.middleware("http")
    async def privacy_safe_request_logger(request: Request, call_next):
        """Log route and status only; never inspect or log prediction request bodies."""
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        errors = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", []) if part != "body")
            errors.append({"field": loc, "message": err.get("msg", "Invalid value")})
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Input validation failed. Check feature ranges and UCI categorical codes.",
                "errors": errors,
            },
        )

    app.include_router(router)
    return app


app = create_app()
