"""FastAPI application factory. Importing it performs no model or GPU initialization."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .errors import ApiProblem, MESSAGES
from .frozen import EXPERIMENTAL_NOTICE, RESEARCH_NOTICE, SELECTION_SHA256, load_selection, system_for
from .jobs import JobManager
from .schemas import Capabilities, ErrorResponse, Health, JobView, ModeCapability, ModelDescription, Models, TextRequest
from .settings import ROOT, Settings
from .workers import SubprocessWorkers

PREFIX = "/api/v1"


def _error(code, status):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": MESSAGES[code]}})


def _swagger_assets():
    local = ROOT / "src/bhashaai/api/swagger"
    if (local / "swagger-ui-bundle.js").is_file() and (local / "swagger-ui.css").is_file():
        return local
    return None


def create_app(settings=None, *, workers=None):
    settings = Settings.from_env() if settings is None else settings
    selection = load_selection()
    manager = JobManager(settings, workers if workers is not None else SubprocessWorkers(settings, selection))

    @asynccontextmanager
    async def lifespan(app):
        await manager.start()
        try:
            yield
        finally:
            await manager.close()

    app = FastAPI(title="BhashaAI Local Research API", version="1.0.0", description=RESEARCH_NOTICE,
                  lifespan=lifespan, docs_url=None, redoc_url=None,
                  responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    app.state.manager = manager
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"], allow_credentials=False)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def local_privacy(request: Request, call_next):
        if request.url.hostname not in {"127.0.0.1", "localhost"}:
            return _error("forbidden_origin", 403)
        origin = request.headers.get("origin")
        same_origin = f"{request.url.scheme}://{request.url.netloc}"
        if origin and origin != same_origin and origin not in settings.cors_origins:
            return _error("forbidden_origin", 403)
        try:
            response = await call_next(request)
        except Exception:
            # Keep unexpected exception messages out of both the response and Uvicorn's traceback logs.
            return _error("internal_error", 500)
        if request.url.path.startswith(PREFIX):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ApiProblem)
    async def api_problem_handler(request, exc):
        return _error(exc.code, exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request, exc):
        # Pydantic's default error payload may contain the original input. Return a fixed safe schema.
        return _error("invalid_request", 422)

    @app.exception_handler(HTTPException)
    async def http_error_handler(request, exc):
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "invalid_request")
        return _error(code, exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected_handler(request, exc):
        return _error("internal_error", 500)

    assets = _swagger_assets()
    if assets:
        app.mount("/docs-assets", StaticFiles(directory=assets), name="docs-assets")

    @app.get("/docs", include_in_schema=False)
    async def docs():
        if assets:
            return get_swagger_ui_html(openapi_url=app.openapi_url, title="BhashaAI API documentation",
                swagger_js_url="/docs-assets/swagger-ui-bundle.js", swagger_css_url="/docs-assets/swagger-ui.css",
                swagger_favicon_url="data:,", swagger_ui_parameters={"validatorUrl": None})
        return HTMLResponse("<h1>BhashaAI API documentation</h1><p>Offline Swagger UI assets are unavailable. "
                            "The complete <a href='/openapi.json'>OpenAPI JSON schema</a> is available locally.</p>")

    @app.get(PREFIX + "/health", response_model=Health, tags=["Service"])
    async def health():
        return Health(**manager.health())

    @app.get(PREFIX + "/capabilities", response_model=Capabilities, tags=["Service"])
    async def capabilities():
        return Capabilities(modes={"translate": ModeCapability(available=True, experimental=False, requires_opt_in=False),
                                  **{mode: ModeCapability(available=settings.experimental_enabled, experimental=True, requires_opt_in=True)
                                     for mode in ("simplify", "explain")}}, max_source_chars=6000,
                            indic_input_tokens=system_for(selection, "indic")["limits"]["max_input_tokens"],
                            qwen_prompt_tokens=system_for(selection, "qwen")["limits"]["max_input_tokens"],
                            max_new_tokens=system_for(selection, "indic")["decoding"]["max_new_tokens"],
                            queue_capacity=settings.queue_capacity, job_timeout_seconds=settings.job_timeout_seconds,
                            research_notice=RESEARCH_NOTICE, experimental_notice=EXPERIMENTAL_NOTICE)

    @app.get(PREFIX + "/models", response_model=Models, tags=["Service"])
    async def models():
        descriptions = []
        for system in selection["systems"]:
            adapter = system["model"]["adapter"]
            descriptions.append(ModelDescription(id=system["id"], role=system["role"], model_id=system["model_id"],
                revision=system["revision"], precision=system["model"]["precision"], prompt_version=system["prompt_version"],
                adapter_sha256=system["adapter_sha256"], adapter_step=adapter["selected_step"] if adapter else None,
                decoding=system["decoding"]))
        return Models(frozen_selection_sha256=SELECTION_SHA256, models=descriptions)

    submit_errors = {403: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}

    @app.post(PREFIX + "/translate", status_code=202, response_model=JobView, responses=submit_errors, tags=["Inference"])
    async def translate(request: TextRequest):
        """Queue the primary research English-to-Hindi translation."""
        return manager.submit("translate", request)

    @app.post(PREFIX + "/simplify", status_code=202, response_model=JobView, responses=submit_errors, tags=["Inference"])
    async def simplify(request: TextRequest):
        """Queue experimental Simplify after explicit server and request opt-in."""
        return manager.submit("simplify", request)

    @app.post(PREFIX + "/explain", status_code=202, response_model=JobView, responses=submit_errors, tags=["Inference"])
    async def explain(request: TextRequest):
        """Queue experimental Explain after explicit server and request opt-in."""
        return manager.submit("explain", request)

    @app.get(PREFIX + "/jobs/{job_id}", response_model=JobView, responses={404: {"model": ErrorResponse}}, tags=["Jobs"])
    async def get_job(job_id: str):
        return manager.get(job_id)

    @app.post(PREFIX + "/jobs/{job_id}/cancel", response_model=JobView, responses={404: {"model": ErrorResponse}}, tags=["Jobs"])
    async def cancel(job_id: str):
        """Cancel pending or running work. Terminal jobs are returned unchanged."""
        return await manager.cancel(job_id)

    return app
