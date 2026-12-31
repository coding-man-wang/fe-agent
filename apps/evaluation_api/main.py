from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID, uuid4
import asyncio
import logging
from fastapi import FastAPI, Depends, Request, Response, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .config import Settings
from .db import create_database
from .errors import AppError
from .repository import DatasetRepository
from .service import DatasetService
from .schemas import (
    ImportRequest,
    ImportView,
    SourceView,
    DatasetView,
    VersionView,
    VersionDetail,
    CaseView,
    Page,
    Split,
)

log = logging.getLogger(__name__)
PREFIX = "/api/v1"
SCHEMA_REVISION = "eval_0001"


def version_view(v):
    return VersionView(
        **{
            name: getattr(v, name)
            for name in (
                "id",
                "dataset_id",
                "native_dataset_id",
                "manifest_sha256",
                "repository_name",
                "base_commit_sha",
                "case_count",
                "source_key",
                "import_status",
                "imported_at",
            )
        }
    )


def case_view(c):
    return CaseView(
        case_id=c.case_id,
        dataset_version_id=c.dataset_version_id,
        split=c.split,
        requirement=None if c.split == "holdout" else c.requirement,
        repository_name=c.repository_name,
        base_commit_sha=c.base_commit_sha,
        input_digest=c.input_digest,
    )


def create_app(settings: Settings | None = None):
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine, factory = create_database(cfg)
        app.state.engine = engine
        app.state.sessions = factory
        app.state.import_slots = asyncio.Semaphore(2)
        try:
            yield
        finally:
            await engine.dispose()

    app = FastAPI(
        title="FE-Agent Evaluation Platform", version="0.1.0", lifespan=lifespan
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"]
    )

    async def session_dep(request: Request):
        async with request.app.state.sessions() as session:
            yield session

    def error(request, status, code, message):
        return JSONResponse(
            status_code=status,
            content={
                "error_code": code,
                "message": message,
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.middleware("http")
    async def request_identity(request, call_next):
        request.state.request_id = str(uuid4())
        origin = request.headers.get("origin")
        if (
            request.method not in {"GET", "HEAD", "OPTIONS"}
            and origin
            and origin != str(request.base_url).rstrip("/")
        ):
            response = error(
                request, 403, "origin_rejected", "Cross-origin writes are disabled"
            )
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(AppError)
    async def handle_app(request, exc):
        return error(request, exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request, exc):
        return error(request, 422, "invalid_request", "Invalid request parameters")

    @app.exception_handler(SQLAlchemyError)
    @app.exception_handler(OSError)
    @app.exception_handler(TimeoutError)
    async def handle_database(request, exc):
        log.error(
            "database operation failed type=%s request_id=%s",
            type(exc).__name__,
            request.state.request_id,
        )
        return error(
            request,
            503,
            "database_unavailable",
            "Database operation failed; check local database and migration",
        )

    @app.exception_handler(Exception)
    async def handle_unknown(request, exc):
        log.error(
            "unexpected failure type=%s request_id=%s",
            type(exc).__name__,
            request.state.request_id,
        )
        return error(request, 500, "internal_error", "Internal error")

    @app.get(PREFIX + "/health/live")
    async def live():
        return {"status": "live", "version": "0.1.0"}

    @app.get(PREFIX + "/health/ready")
    async def ready(session: Annotated[AsyncSession, Depends(session_dep)]):
        try:
            rev = (
                await session.execute(
                    text("SELECT version_num FROM alembic_version_eval")
                )
            ).scalar_one_or_none()
            if rev != SCHEMA_REVISION:
                raise AppError(
                    503, "schema_not_ready", "Run the V0.1 Alembic migration"
                )
            for table in (
                "eval_datasets",
                "eval_dataset_versions",
                "eval_dataset_cases",
            ):
                await session.execute(text(f"SELECT id FROM {table} LIMIT 0"))
        except (SQLAlchemyError, OSError) as exc:
            raise AppError(
                503, "schema_not_ready", "Database or schema not ready"
            ) from exc
        return {"status": "ready", "schema_revision": rev}

    @app.get(PREFIX + "/dataset-sources", response_model=list[SourceView])
    async def sources():
        return [
            SourceView(
                source_key=cfg.dataset_source_key,
                display_name="FE-Agent native benchmark v2",
                available=cfg.dataset_dir.is_dir(),
            )
        ]

    @app.post(
        PREFIX + "/datasets/import",
        status_code=201,
        response_model=ImportView,
        responses={200: {"model": ImportView, "description": "Already registered"}},
    )
    async def import_dataset(
        body: ImportRequest,
        response: Response,
        request: Request,
        session: Annotated[AsyncSession, Depends(session_dep)],
    ):
        result = await DatasetService(
            cfg, session, request.app.state.import_slots
        ).import_dataset(body)
        if not result.created:
            response.status_code = 200
        return result

    @app.get(PREFIX + "/datasets", response_model=Page[DatasetView])
    async def datasets(
        session: Annotated[AsyncSession, Depends(session_dep)],
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ):
        rows, total = await DatasetRepository(session).list_datasets(limit, offset)
        return Page(
            items=[
                DatasetView(
                    id=d.id,
                    dataset_key=d.dataset_key,
                    display_name=d.display_name,
                    created_at=d.created_at,
                    version_count=n,
                )
                for d, n in rows
            ],
            total=total,
            limit=limit,
            offset=offset,
        )

    @app.get(
        PREFIX + "/datasets/{dataset_id}/versions", response_model=Page[VersionView]
    )
    async def versions(
        dataset_id: UUID,
        session: Annotated[AsyncSession, Depends(session_dep)],
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ):
        rows, total = await DatasetRepository(session).list_versions(
            dataset_id, limit, offset
        )
        return Page(
            items=[version_view(v) for v in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    @app.get(PREFIX + "/dataset-versions/{version_id}", response_model=VersionDetail)
    async def detail(
        version_id: UUID, session: Annotated[AsyncSession, Depends(session_dep)]
    ):
        repo = DatasetRepository(session)
        v = await repo.version(version_id)
        return VersionDetail(
            **version_view(v).model_dump(), splits=await repo.split_counts(version_id)
        )

    @app.get(
        PREFIX + "/dataset-versions/{version_id}/cases", response_model=Page[CaseView]
    )
    async def cases(
        version_id: UUID,
        session: Annotated[AsyncSession, Depends(session_dep)],
        split: Split | None = None,
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ):
        rows, total = await DatasetRepository(session).list_cases(
            version_id, split, limit, offset
        )
        return Page(
            items=[case_view(c) for c in rows], total=total, limit=limit, offset=offset
        )

    @app.get(
        PREFIX + "/dataset-versions/{version_id}/cases/{case_id}",
        response_model=CaseView,
    )
    async def case(
        version_id: UUID,
        case_id: str,
        session: Annotated[AsyncSession, Depends(session_dep)],
    ):
        return case_view(await DatasetRepository(session).case(version_id, case_id))

    return app


app = create_app()
