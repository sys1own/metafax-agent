"""Localhost FastAPI application: strict CSP, versioned JSON API, SSE v2.0, static workspace."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Header, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from metafax_agent.schemas.errors import (
    BudgetExhausted,
    ConfigError,
    MetafaxError,
    PreflightRefusalError,
    ProviderError,
    SealingError,
    ToolchainError,
)
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.errors import ServiceError
from metafax_agent.service.sse_v2 import SSE_HEADERS
from metafax_agent.service.workspace_service import WorkspaceService

log = logging.getLogger("metafax.web")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self'; "
       "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _error(status: int, code: str, detail: str, **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "detail": detail, **extra})


def create_app(config: ServerConfig, *, allowed_hosts: tuple[str, ...] = ()) -> FastAPI:
    app = FastAPI(title="Metafax-Agent Workspace", docs_url=None, redoc_url=None, openapi_url=None)
    svc = WorkspaceService(config)
    app.state.service = svc
    hosts = LOCAL_HOSTS | set(allowed_hosts)
    any_host = "0.0.0.0" in hosts or "::" in hosts

    def scrub(text: str) -> str:
        return text.replace(str(config.projects_dir), "<projects>")[:500]

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # DNS-rebinding and cross-site request protection: a run spends money, so only this page may ask for one
        host = urlsplit("//" + request.headers.get("host", "")).hostname or ""
        origin = request.headers.get("origin")
        if not any_host and host not in hosts:
            response: Response = _error(403, "HOST_NOT_ALLOWED", "open the workspace through its localhost address")
        elif (request.method not in ("GET", "HEAD", "OPTIONS") and origin
              and urlsplit(origin).netloc != request.headers.get("host")):
            response = _error(403, "CROSS_ORIGIN_BLOCKED", "cross-origin requests are not accepted")
        else:
            try:
                response = await call_next(request)
            except ServiceError as exc:
                response = _error(exc.status, exc.code, scrub(exc.detail), hint=exc.hint)
            except PreflightRefusalError as exc:
                response = _error(422, exc.code, scrub(exc.reason), spent_usd=0.0, exit_code=int(exc.exit_code))
            except ConfigError as exc:
                response = _error(400, "BAD_REQUEST", scrub(str(exc)))
            except SealingError as exc:
                response = _error(409, "INTEGRITY_HALT", scrub(str(exc)))
            except BudgetExhausted as exc:
                response = _error(409, "BUDGET_EXHAUSTED", scrub(str(exc)))
            except ProviderError as exc:
                response = _error(502, exc.code, scrub(exc.message))
            except ToolchainError as exc:
                response = _error(503, "TOOLCHAIN_UNAVAILABLE", scrub(str(exc)))
            except MetafaxError as exc:
                response = _error(409, type(exc).__name__, scrub(str(exc)))
            except Exception as exc:  # logged with traceback; the client learns the type and nothing else
                log.exception("unhandled error on %s %s", request.method, request.url.path)
                response = _error(500, "INTERNAL_ERROR", type(exc).__name__)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if not request.url.path.startswith("/api/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-cache"
        return response

    # ------------------------------------------------------------------ server facts
    @app.get("/api/v1/capabilities")
    def capabilities() -> dict[str, Any]:
        return {**svc.evidence.capabilities(), "side_spend_usd": svc.meter.total_usd()}

    @app.get("/api/v1/packs")
    def packs() -> dict[str, Any]:
        return svc.evidence.pack_listing()

    # ------------------------------------------------------------------ projects
    @app.get("/api/v1/projects")
    def projects(include_trashed: bool = False) -> list[dict[str, Any]]:
        return svc.store.list(include_trashed=include_trashed)

    @app.post("/api/v1/projects", status_code=201)
    def create_project(payload: dict[str, Any]) -> dict[str, Any]:
        return svc.create_project(payload)

    @app.get("/api/v1/projects/{project_id}")
    def project(project_id: str) -> dict[str, Any]:
        return svc.project(project_id)

    @app.delete("/api/v1/projects/{project_id}")
    def trash(project_id: str) -> dict[str, Any]:
        return svc.store.trash(project_id)

    @app.post("/api/v1/projects/{project_id}/restore")
    def restore(project_id: str) -> dict[str, Any]:
        return svc.store.restore(project_id)

    @app.get("/api/v1/projects/{project_id}/summary")
    def summary(project_id: str) -> dict[str, Any]:
        return svc.summary(project_id)

    @app.get("/api/v1/projects/{project_id}/dossier")
    def dossier(project_id: str) -> dict[str, Any]:
        return svc.evidence.dossier(project_id)

    @app.get("/api/v1/projects/{project_id}/spec")
    def get_spec(project_id: str) -> dict[str, Any]:
        return svc.evidence.get_spec(project_id)

    @app.post("/api/v1/projects/{project_id}/spec")
    def make_spec(project_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return svc.evidence.make_spec(project_id, commentary=bool((payload or {}).get("commentary", True)))

    @app.get("/api/v1/projects/{project_id}/frontier")
    def frontier(project_id: str) -> dict[str, Any]:
        return svc.evidence.frontier(project_id)

    @app.post("/api/v1/projects/{project_id}/probe")
    def probe(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return svc.probes.probe(project_id, payload)

    @app.post("/api/v1/projects/{project_id}/audit")
    def audit(project_id: str) -> dict[str, Any]:
        return svc.evidence.audit(project_id)

    @app.get("/api/v1/projects/{project_id}/export/bundle")
    def export_bundle(project_id: str) -> Response:
        return _download(svc.evidence.bundle(project_id), "application/zip", f"{project_id}_audit_bundle.zip")

    @app.get("/api/v1/projects/{project_id}/export/metair")
    def export_metair(project_id: str) -> Response:
        return _download(svc.evidence.export_json(project_id, "metair"), "application/json", f"{project_id}_metair.json")

    @app.get("/api/v1/projects/{project_id}/export/dag")
    def export_dag(project_id: str) -> Response:
        return _download(svc.evidence.export_json(project_id, "dag"), "application/json",
                         f"{project_id}_process_dag.json")

    # ------------------------------------------------------------------ planning and runs
    @app.post("/api/v1/preflight")
    def preflight_check(payload: dict[str, Any]) -> dict[str, Any]:
        return svc.preflight_check(payload)

    @app.post("/api/v1/plan")
    def plan(payload: dict[str, Any]) -> dict[str, Any]:
        return svc.plans.plan(payload)

    @app.post("/api/v1/plan/{plan_id}/invalidate")
    def invalidate_plan(plan_id: str) -> dict[str, Any]:
        svc.plans.invalidate(plan_id)
        return {"plan_id": plan_id, "valid": False}

    @app.post("/api/v1/runs", status_code=202)
    def start_run(payload: dict[str, Any]) -> dict[str, Any]:
        return svc.start_run(payload)

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        return svc.runs.get(run_id)

    @app.post("/api/v1/runs/{run_id}/pause", status_code=202)
    def pause(run_id: str) -> dict[str, Any]:
        return svc.runs.signal(run_id, "PAUSE")

    @app.post("/api/v1/runs/{run_id}/stop", status_code=202)
    def stop(run_id: str) -> dict[str, Any]:
        return svc.runs.signal(run_id, "STOP")

    @app.post("/api/v1/runs/{run_id}/resume", status_code=202)
    def resume(run_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        return svc.runs.resume(run_id, body.get("budget_cap_usd"), confirm_increase=body.get("confirm_cap_increase") is True,
                               max_cycles=body.get("max_cycles"))

    @app.post("/api/v1/runs/{run_id}/approve", status_code=202)
    def approve(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return svc.runs.approve(run_id, payload.get("assumptions_digest"))

    @app.get("/api/v1/runs/{run_id}/events")
    def events(run_id: str, last_event_id: str | None = Header(default=None, alias="Last-Event-ID")) -> Response:
        if not svc.broker.has_run(run_id):
            return _error(404, "NOT_FOUND", "run was not found")
        cursor = int(last_event_id) if last_event_id and last_event_id.isdigit() else 0
        return StreamingResponse(
            svc.broker.stream(run_id, cursor, is_alive=lambda: svc.runs.is_alive(run_id)),
            headers=SSE_HEADERS, media_type="text/event-stream")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.ico", media_type="image/x-icon")

    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True, check_dir=False), name="static")
    return app


def _download(data: bytes, media_type: str, filename: str) -> Response:
    return Response(content=data, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})
