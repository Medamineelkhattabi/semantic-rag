"""Builds, rebuilds and long-running benchmarks."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from app import service
from app.dataset.benchmark import BENCHMARK, BENCHMARK_BY_ID, SelectionError
from app.evaluation.runner import NOT_RUN_CANCELLED, BenchmarkRunner
from app.jobs import BenchmarkJobs, JobConflict, JobNotFound
from tests import test_api

client = test_api.client  # reuse the offline API fixture


class Pipeline:
    """Stands in for either pipeline; behaviour is switched through attributes."""

    def __init__(self, control=None) -> None:
        self.control = control if control is not None else SimpleNamespace(
            build_error=None, answer_error=None, gate=None, asked=[]
        )
        self.documents = []
        self.build_stats = {}

    def build(self, documents):
        if self.control.gate:
            assert self.control.gate.wait(10), "test gate never opened"
        if self.control.build_error:
            raise self.control.build_error
        self.documents = list(documents)
        self.build_stats = {"documents": len(documents), "entities": 1}

    def answer(self, question):
        self.control.asked.append(question)
        if self.control.answer_error:
            raise self.control.answer_error
        return SimpleNamespace(
            chunks=[], facts=[], passages=[],
            context="c", answer="a", latency={}, stats={},
        )


def make_engine():
    control = SimpleNamespace(build_error=None, answer_error=None, gate=None, asked=[])
    engine = service.Engine(lambda: Pipeline(control), lambda: Pipeline(control))
    return engine, control


# ----------------------------------------------------------------------
# Builds
# ----------------------------------------------------------------------
def test_waiting_right_after_a_build_starts_does_not_report_failure():
    """The state used to be set by the worker thread, after the caller checked it."""
    for _ in range(50):
        engine, _control = make_engine()
        engine.ensure_ready()
        assert engine.ready


def test_a_failed_build_is_reported_and_not_retried_by_requests():
    engine, control = make_engine()
    control.build_error = ConnectionError("embeddings are down")
    engine.start_build(block=True)

    assert engine.status()["state"] == "error"
    assert "embeddings are down" in engine.error

    control.build_error = None
    with pytest.raises(service.EngineNotReady, match="POST /api/build"):
        engine.ensure_ready()
    assert engine.state == "error"

    engine.start_build(block=True)
    assert engine.ready and engine.error == ""


def test_a_rebuild_swaps_pipelines_only_once_it_succeeds():
    engine, control = make_engine()
    engine.start_build(block=True)
    first = engine.basic
    built_at = engine.built_at

    control.gate = threading.Event()
    engine.start_build(force=True)
    during = engine.status()
    assert (during["state"], during["rebuilding"]) == ("ready", True)
    assert engine.basic is first

    control.gate.set()
    engine.start_build(block=True)
    assert engine.basic is not first
    assert engine.built_at >= built_at
    assert engine.status()["rebuilding"] is False


def test_a_failed_rebuild_keeps_the_previous_pipelines():
    engine, control = make_engine()
    engine.start_build(block=True)
    first = engine.basic

    control.build_error = ConnectionError("model went away")
    engine.start_build(force=True, block=True)

    assert engine.ready and engine.basic is first
    assert "model went away" in engine.status()["error"]


@pytest.mark.parametrize(
    "worse",
    [
        {"entities": 3, "fallback_documents": ["a"], "fallback_error": "503"},
        {"entities": 0, "fallback_documents": []},
    ],
    ids=["more fallbacks", "empty graph"],
)
def test_a_rebuild_that_would_degrade_the_graph_is_not_swapped_in(worse):
    engine, _control = make_engine()
    engine.start_build(block=True)
    engine.semantic.build_stats = {"entities": 39, "fallback_documents": []}
    kept = engine.semantic

    def degraded():
        pipeline = Pipeline()
        pipeline.build = lambda documents: setattr(pipeline, "build_stats", worse)
        return pipeline

    engine._semantic_factory = degraded
    engine.start_build(force=True, block=True)

    assert engine.ready and engine.semantic is kept
    assert "previous" in engine.status()["error"]


def test_a_second_build_request_does_not_start_another_build():
    engine, control = make_engine()
    control.gate = threading.Event()
    engine.start_build()
    thread = engine._thread

    engine.start_build()
    engine.start_build(force=True)

    assert engine._thread is thread
    control.gate.set()
    engine.start_build(block=True)
    assert engine.ready


def test_questions_without_their_documents_are_not_scored_as_zero():
    engine, control = make_engine()
    engine.start_build(block=True)
    engine.corpus_ids = {"05-risk-register"}

    result = engine.run_benchmark(["Q01", "Q02"])

    rows = {row["id"]: row for row in result["questions"]}
    assert rows["Q01"]["basic"]["error"] == ""
    assert "01-project-portfolio" in rows["Q02"]["basic"]["error"]
    assert rows["Q02"]["basic"]["recall"] is None
    assert result["meta"]["comparedQuestionIds"] == ["Q01"]
    assert len(control.asked) == 2  # no model call for the question that cannot run


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
QUESTIONS = [BENCHMARK_BY_ID[i] for i in ("Q01", "Q02", "Q03", "Q04", "Q05")]


def pipelines(error=None):
    first, second = Pipeline(), Pipeline()
    second.control.asked = first.control.asked
    first.control.answer_error = second.control.answer_error = error
    return first, second


def test_repeated_failures_stop_the_run():
    basic, semantic = pipelines(ConnectionError("down"))

    result = BenchmarkRunner(basic, semantic, max_consecutive_failures=3).run(QUESTIONS)

    assert len(basic.control.asked) == 3
    assert "3 failed runs in a row" in result["meta"]["stopped"]
    assert len(result["meta"]["errors"]) == 10
    assert result["summary"]["basic"]["recall"] is None


def test_the_limit_can_be_switched_off():
    basic, semantic = pipelines(ConnectionError("down"))

    result = BenchmarkRunner(basic, semantic, max_consecutive_failures=0).run(QUESTIONS)

    assert len(basic.control.asked) == 10
    assert result["meta"]["stopped"] == ""


def test_cancelling_marks_the_remaining_runs_as_not_run():
    basic, semantic = pipelines()
    progress = []

    result = BenchmarkRunner(basic, semantic).run(
        QUESTIONS,
        on_progress=lambda done, total, current: progress.append((done, total)),
        should_cancel=lambda: len(basic.control.asked) >= 4,
    )

    assert result["meta"]["cancelled"] is True
    assert result["meta"]["comparedQuestionIds"] == ["Q01", "Q02"]
    assert result["questions"][-1]["semantic"]["error"] == NOT_RUN_CANCELLED
    assert progress[0] == (0, 10) and progress[-1] == (10, 10)


def test_a_failed_run_has_no_metrics():
    basic, semantic = pipelines(ConnectionError("down"))

    row = BenchmarkRunner(basic, semantic).run(QUESTIONS[:1])["questions"][0]

    for metric in ("precision", "recall", "mrr", "answer_correctness", "latency_ms"):
        assert row["basic"][metric] is None
    assert row["basic"]["relevant_docs"]


# ----------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------
def wait(job):
    assert job.finished.wait(10), "job never finished"
    return job


def ready_jobs():
    engine, control = make_engine()
    engine.start_build(block=True)
    engine.corpus_ids = None
    return BenchmarkJobs(lambda: engine), engine, control


def test_only_one_benchmark_runs_at_a_time():
    jobs, _engine, control = ready_jobs()
    release = threading.Event()
    original = Pipeline.answer

    def slow(self, question):
        release.wait(10)
        return original(self, question)

    Pipeline.answer = slow
    try:
        running = jobs.start(["Q01"])
        with pytest.raises(JobConflict, match="already running"):
            jobs.start(["Q02"])
        with pytest.raises(JobConflict):
            with jobs.exclusive():
                pass
    finally:
        release.set()
        Pipeline.answer = original
    assert wait(running).status == "completed"
    assert wait(jobs.start(["Q02"])).status == "completed"  # the slot is free again


def test_cancelling_a_running_job_stops_it_after_the_current_run():
    jobs, engine, control = ready_jobs()
    entered, release = threading.Event(), threading.Event()

    def slow(question):
        control.asked.append(question)
        entered.set()
        assert release.wait(10)
        raise ConnectionError("irrelevant")

    engine.basic.answer = slow
    running = jobs.start(["Q01", "Q02"])
    assert entered.wait(10)

    assert jobs.cancel(running.id).cancel_requested.is_set()
    release.set()
    job = wait(running)

    assert job.status == "cancelled"
    assert len(control.asked) == 1  # nothing ran after the one in progress
    assert job.result["meta"]["cancelled"] is True
    assert job.result["questions"][1]["basic"]["error"] == NOT_RUN_CANCELLED


def test_a_rebuild_is_refused_while_a_benchmark_runs(client):
    from app import main

    with main.jobs.exclusive():
        refused = client.post("/api/build", json={"force": True})

    assert refused.status_code == 409
    assert "already running" in refused.json()["detail"]
    assert client.post("/api/build", json={"force": True}).status_code == 200


def test_a_bad_selection_does_not_take_the_slot():
    jobs, _engine, _control = ready_jobs()

    with pytest.raises(SelectionError):
        jobs.start([])

    assert wait(jobs.start(["Q01"])).status == "completed"


def test_a_job_that_cannot_run_reports_why_and_frees_the_slot():
    engine, control = make_engine()
    control.build_error = ConnectionError("no embeddings")
    engine.start_build(block=True)
    jobs = BenchmarkJobs(lambda: engine)

    job = wait(jobs.start(["Q01"]))

    assert job.status == "failed" and "no embeddings" in job.error
    assert wait(jobs.start(["Q01"])).status == "failed"


def test_retry_runs_only_what_failed():
    jobs, engine, basic = ready_jobs()
    semantic = SimpleNamespace(
        build_error=None, answer_error=ConnectionError("down"), gate=None, asked=[]
    )
    engine.semantic.control = semantic  # only this side fails
    first = wait(jobs.start(["Q01", "Q02"]))
    semantic.answer_error = None
    basic.asked.clear()
    semantic.asked.clear()

    second = wait(jobs.retry(first.id))

    assert basic.asked == []  # its results were reused
    assert len(semantic.asked) == 2
    assert second.result["meta"]["errors"] == []
    assert len(second.result["meta"]["reused"]) == 2
    assert second.retry_of == first.id
    with pytest.raises(JobConflict, match="Nothing to retry"):
        jobs.retry(second.id)


def test_retry_is_refused_after_a_rebuild():
    jobs, engine, control = ready_jobs()
    control.answer_error = ConnectionError("down")
    first = wait(jobs.start(["Q01"]))
    time.sleep(0.02)
    engine.start_build(force=True, block=True)

    with pytest.raises(JobConflict, match="engineBuiltAt"):
        jobs.retry(first.id)


def test_unknown_job_and_history_limit():
    jobs, _engine, _control = ready_jobs()
    with pytest.raises(JobNotFound):
        jobs.get("nope")

    ids = [wait(jobs.start(["Q01"])).id for _ in range(23)]

    assert [job.id for job in jobs.list()] == ids[::-1][:20]


# ----------------------------------------------------------------------
# API
# ----------------------------------------------------------------------
def finished_job(client, response):
    assert response.status_code == 202, response.text
    deadline = time.time() + 10
    while time.time() < deadline:
        job = client.get(f"/api/benchmark/jobs/{response.json()['id']}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("job never finished")


def test_job_routes(client):
    started = client.post("/api/benchmark/jobs", json={"questionIds": ["Q01"]})
    job = finished_job(client, started)

    assert job["status"] == "completed"
    assert job["result"]["meta"]["questionCount"] == 1
    assert client.get("/api/benchmark/jobs").json()["jobs"][0]["id"] == job["id"]
    assert client.post(f"/api/benchmark/jobs/{job['id']}/cancel").status_code == 200
    assert client.post(f"/api/benchmark/jobs/{job['id']}/retry").status_code == 409
    assert client.get("/api/benchmark/jobs/missing").status_code == 404


@pytest.mark.parametrize(
    "kwargs",
    [
        {"json": {"questionIds": []}},
        {"json": {"questionIds": ["Q99"]}},
        {"json": {"ids": ["Q01"]}},
        {"params": {"questionIds": "Q01"}},
    ],
    ids=str,
)
def test_job_route_applies_the_same_selection_rules(client, fake_llm, kwargs):
    assert client.post("/api/benchmark/jobs", **kwargs).status_code == 422
    assert fake_llm.calls == []


@pytest.mark.parametrize(
    "request_kwargs",
    [
        ("get", "/api/status", {}),
        ("get", "/api/nothing-here", {}),
        ("get", "/api/dataset/missing", {}),
        ("post", "/api/compare", {"json": {"question": "x"}}),
        ("post", "/api/benchmark/jobs", {"json": {"questionIds": []}}),
        ("get", "/api/benchmark/jobs/missing", {}),
    ],
    ids=lambda case: f"{case[0]} {case[1]}",
)
def test_every_json_reply_declares_its_charset(client, request_kwargs):
    method, url, options = request_kwargs

    response = getattr(client, method)(url, **options)

    assert response.headers["content-type"] == "application/json; charset=utf-8"


def test_text_outside_ascii_survives_the_round_trip(client):
    hyphen = "R\u2011" + "17 \u00e9t\u00e9"
    payload = client.post("/api/compare", json={"question": f"Who owns {hyphen}?"})

    assert payload.json()["question"] == f"Who owns {hyphen}?"
    assert payload.content.decode("utf-8").count("\u2011") >= 1


def test_compare_blank_question_runs_nothing(client, fake_llm):
    assert client.post("/api/compare", json={"question": "       "}).status_code == 422
    assert fake_llm.calls == []


def test_compare_trims_the_question(client):
    body = {"question": "  Who owns R-17?  "}
    payload = client.post("/api/compare", json=body).json()

    assert payload["question"] == "Who owns R-17?"
    assert payload["shared"]["instruction"] and payload["errors"] == {}


def test_build_rejects_unknown_fields(client):
    assert client.post("/api/build", json={"forced": True}).status_code == 422


def test_unexpected_errors_are_reported_without_the_key(client, monkeypatch):
    from fastapi.testclient import TestClient

    from app import main
    from app.config import settings

    secret = "sk-very-secret-value-123456"
    monkeypatch.setattr(settings, "llm_api_key", secret)

    def explode():
        raise ValueError(f"broken with {secret}")

    monkeypatch.setattr(main.engine.semantic.graph, "to_payload", explode)
    response = TestClient(main.app, raise_server_exceptions=False).get("/api/graph")

    assert response.status_code == 500
    assert "broken with [redacted]" in response.json()["detail"]


def test_every_benchmark_question_has_documents_in_the_bundled_corpus():
    from app.dataset.corpus import read_corpus

    available = {doc.doc_id for doc in read_corpus()}
    assert all(set(q.relevant_docs) <= available for q in BENCHMARK)
