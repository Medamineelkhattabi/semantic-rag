"""FastAPI application for the RAG Intelligence Lab."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.responses import Response
from pydantic import BaseModel, Field, field_validator

from .config import settings
from .dataset.benchmark import BENCHMARK, SelectionError
from .dataset.corpus import CorpusError, load_corpus
from .embeddings import reset_embedder
from .jobs import BenchmarkJobs, JobConflict, JobNotFound
from .llm import get_llm, reset_llm
from .service import ComparisonFailed, EngineNotReady, describe_error, engine
from .version import APP_VERSION


def _configure_logging() -> None:
    """Show this application's messages next to the server's."""
    log = logging.getLogger("rag_lab")
    if log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def _tolerant_console() -> None:
    """Never fail because a Windows console code page lacks a character."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(errors="backslashreplace")


_tolerant_console()
_configure_logging()

# The lambda reads the module attribute, so tests can substitute the engine.
jobs = BenchmarkJobs(lambda: engine)


class UTF8JSONResponse(JSONResponse):
    """JSON that says which charset it uses.

    JSON is UTF-8 by definition, so most clients assume it. Windows PowerShell 5.1
    does not: it reads an undeclared reply as ISO-8859-1, which garbles characters
    such as the non-breaking hyphen that model answers often contain.
    """

    media_type = "application/json; charset=utf-8"


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)

    @field_validator("question", mode="before")
    @classmethod
    def _trim(cls, value: Any) -> Any:
        # Length limits apply to the text, not to surrounding blank space.
        return value.strip() if isinstance(value, str) else value


class BenchmarkRequest(BaseModel):
    question_ids: Optional[List[str]] = Field(default=None, alias="questionIds")

    # Unknown fields are refused: silently ignoring a misspelt "questionIds"
    # would run the whole benchmark.
    model_config = {"populate_by_name": True, "extra": "forbid"}


class BuildRequest(BaseModel):
    #: Rebuild even though the engine is ready.
    force: bool = False

    model_config = {"extra": "forbid"}


def no_query_parameters(request: Request) -> None:
    # These routes take no query parameters. Ignoring a selection sent that way
    # would run the whole benchmark.
    if request.query_params:
        raise HTTPException(
            status_code=422,
            detail="Query parameters are not accepted: "
            "send 'questionIds' in the JSON body.",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the pipelines in the background so the first request is fast.
    engine.start_build()
    yield
    jobs.cancel_all()
    reset_llm()
    reset_embedder()


app = FastAPI(
    title="RAG Intelligence Lab",
    description="Side-by-side comparison of Basic RAG and Semantic (graph) RAG.",
    version=APP_VERSION,
    lifespan=lifespan,
    default_response_class=UTF8JSONResponse,
)


@app.middleware("http")
async def declare_utf8(request: Request, call_next) -> Response:
    """The framework's own error replies are JSON without a charset too."""
    response = await call_next(request)
    if response.headers.get("content-type") == "application/json":
        response.headers["content-type"] = UTF8JSONResponse.media_type
    return response

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# Errors: one place decides which status each failure maps to.
# ----------------------------------------------------------------------
def _error(status_code: int, detail: str) -> JSONResponse:
    return UTF8JSONResponse(status_code=status_code, content={"detail": detail})


@app.exception_handler(SelectionError)
def _bad_selection(_: Request, exc: SelectionError) -> JSONResponse:
    return _error(422, str(exc))


@app.exception_handler(JobNotFound)
def _unknown_job(_: Request, exc: JobNotFound) -> JSONResponse:
    return _error(404, str(exc))


@app.exception_handler(JobConflict)
def _conflict(_: Request, exc: JobConflict) -> JSONResponse:
    return _error(409, str(exc))


@app.exception_handler(EngineNotReady)
def _not_ready(_: Request, exc: EngineNotReady) -> JSONResponse:
    return _error(503, str(exc))


@app.exception_handler(ComparisonFailed)
def _no_answer(_: Request, exc: ComparisonFailed) -> JSONResponse:
    return _error(503, str(exc))


@app.exception_handler(CorpusError)
def _bad_corpus(_: Request, exc: CorpusError) -> JSONResponse:
    return _error(503, str(exc))


@app.exception_handler(Exception)
def _unexpected(_: Request, exc: Exception) -> JSONResponse:
    logging.getLogger("rag_lab.api").error("Unhandled error", exc_info=exc)
    return _error(500, describe_error(exc))


# ----------------------------------------------------------------------
@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Whether this service is up, and whether the model gateway answers."""
    return {
        "status": "ok",
        "version": APP_VERSION,
        "engine": engine.state,
        "llm": get_llm().health(),
    }


@app.get("/api/status")
def status() -> Dict[str, Any]:
    return engine.status()


@app.post("/api/build")
def build(request: Optional[BuildRequest] = None) -> Dict[str, Any]:
    """Start a build. ``{"force": true}`` rebuilds a ready engine."""
    force = bool(request and request.force)
    if force:
        # A rebuild would change the pipelines under a running benchmark's feet.
        with jobs.exclusive():
            engine.start_build(force=True)
    else:
        engine.start_build()
    return engine.status()


@app.get("/api/config")
def config() -> Dict[str, Any]:
    """The settings both pipelines share — proof the comparison is like-for-like."""
    return {
        "llmModel": settings.llm_model,
        "extractionModel": settings.llm_extraction_model,
        "embeddingModel": settings.active_embedding_model,
        "embeddingProvider": settings.embedding_provider,
        "temperature": settings.llm_temperature,
        "maxTokens": settings.llm_max_tokens,
        "chunkSize": settings.chunk_size,
        "chunkOverlap": settings.chunk_overlap,
        "topK": settings.top_k,
        "graphMaxHops": settings.graph_max_hops,
        "baseUrl": settings.public_llm_base_url,
    }


@app.get("/api/dataset")
def dataset() -> Dict[str, Any]:
    documents = load_corpus()
    return {
        "count": len(documents),
        "documents": [
            {
                "docId": doc.doc_id,
                "title": doc.title,
                "path": doc.path,
                "chars": doc.char_count,
                "metadata": doc.metadata,
            }
            for doc in documents
        ],
    }


@app.get("/api/dataset/{doc_id}")
def document(doc_id: str) -> Dict[str, Any]:
    for doc in load_corpus():
        if doc.doc_id == doc_id:
            return {
                "docId": doc.doc_id,
                "title": doc.title,
                "path": doc.path,
                "text": doc.text,
                "metadata": doc.metadata,
            }
    raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")


@app.get("/api/benchmark/questions")
def benchmark_questions() -> Dict[str, Any]:
    return {
        "count": len(BENCHMARK),
        "questions": [
            {
                "id": q.id,
                "question": q.question,
                "hops": q.hops,
                "difficulty": q.difficulty,
                "relevantDocs": q.relevant_docs,
                "goldPath": q.gold_path,
                "note": q.note,
            }
            for q in BENCHMARK
        ],
    }


@app.post("/api/compare")
def compare(request: CompareRequest) -> Dict[str, Any]:
    return engine.compare(request.question)


@app.get("/api/graph")
def graph() -> Dict[str, Any]:
    engine.ensure_ready()
    return engine.semantic.graph.to_payload()


# ----------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------
@app.post("/api/benchmark/run", dependencies=[Depends(no_query_parameters)])
def run_benchmark(request: Optional[BenchmarkRequest] = None) -> Dict[str, Any]:
    """Run a benchmark and answer when it is finished."""
    with jobs.exclusive():
        return engine.run_benchmark(request.question_ids if request else None)


@app.post(
    "/api/benchmark/jobs", status_code=202,
    dependencies=[Depends(no_query_parameters)],
)
def start_job(request: Optional[BenchmarkRequest] = None) -> Dict[str, Any]:
    """Start a benchmark in the background."""
    return jobs.start(request.question_ids if request else None).snapshot()


@app.get("/api/benchmark/jobs")
def list_jobs() -> Dict[str, Any]:
    return {"jobs": [job.summary() for job in jobs.list()]}


@app.get("/api/benchmark/jobs/{job_id}")
def job_status(job_id: str) -> Dict[str, Any]:
    return jobs.get(job_id).snapshot()


@app.post("/api/benchmark/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    return jobs.cancel(job_id).summary()


@app.post("/api/benchmark/jobs/{job_id}/retry", status_code=202)
def retry_job(job_id: str) -> Dict[str, Any]:
    """Run the failed runs of a finished benchmark again."""
    return jobs.retry(job_id).snapshot()
