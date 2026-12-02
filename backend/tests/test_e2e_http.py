"""The whole backend against a model server, over real HTTP.

Everything here is the production code path: the API, both pipelines, the chat
and embedding clients, and extraction through Semantica's provider and the
OpenAI SDK. Only the server on the other end is a stand-in
(``scripts/fixture_model_server.py``), so nothing asserts on answer quality.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.embeddings import reset_embedder
from app.llm import reset_llm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

# The Docker image holds the backend only, without the repository's scripts.
fixture = pytest.importorskip("fixture_model_server")

QUESTION = "Which supplier serves Project Phoenix, under what contract, and what risk?"


@pytest.fixture(scope="module")
def model_server():
    server = fixture.serve(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def stack(model_server, tmp_path, monkeypatch):
    """A fresh application wired to the stand-in server."""
    url = f"http://127.0.0.1:{model_server.server_port}/v1"
    for name, value in {
        "llm_base_url": url,
        "embedding_base_url": "",
        "embedding_provider": "api",
        "llm_model": fixture.CHAT_MODEL,
        "llm_extraction_model": fixture.CHAT_MODEL,
        "embedding_model": fixture.EMBEDDING_MODEL,
        "llm_max_retries": 0,
        "llm_retry_base_delay": 0.0,
        "cache_dir": tmp_path,
    }.items():
        monkeypatch.setattr(settings, name, value)
    model_server.fixture.control({"mode": "ok"})
    reset_llm()
    reset_embedder()

    from app import main, service
    from app.jobs import BenchmarkJobs

    engine = service.Engine()
    monkeypatch.setattr(service, "engine", engine)
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(main, "jobs", BenchmarkJobs(lambda: engine))

    with TestClient(main.app) as client:
        yield client, model_server.fixture
    reset_llm()
    reset_embedder()


def settle(client: TestClient) -> dict:
    deadline = time.time() + 60
    while time.time() < deadline:
        status = client.get("/api/status").json()
        if status["state"] in ("ready", "error") and not status["rebuilding"]:
            return status
        time.sleep(0.05)
    raise AssertionError("the engine did not settle")


def finish(client: TestClient, started) -> dict:
    assert started.status_code == 202, started.text
    deadline = time.time() + 60
    while time.time() < deadline:
        job = client.get(f"/api/benchmark/jobs/{started.json()['id']}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("the benchmark did not finish")


# ----------------------------------------------------------------------
def test_build_compare_and_benchmark(stack):
    client, model = stack
    status = settle(client)

    assert status["state"] == "ready", status["error"]
    assert status["semantic"]["extraction_methods"] == ["llm"]
    assert status["semantic"]["fallback_documents"] == []
    assert status["basic"]["documents"] == status["semantic"]["documents"] == 12
    assert any("TEST FIXTURE" in warning for warning in status["warnings"])
    assert client.get("/api/graph").json()["edges"]

    compared = client.post("/api/compare", json={"question": QUESTION}).json()
    assert compared["errors"] == {}
    for side in ("basic", "semantic"):
        assert compared[side]["answer"].startswith(fixture.BANNER)

    job = finish(client, client.post("/api/benchmark/jobs"))
    result = job["result"]
    assert job["status"] == "completed"
    assert job["progress"] == {"done": 30, "total": 30, "current": ""}
    assert len(result["meta"]["comparedQuestionIds"]) == 15
    assert result["meta"]["errors"] == []
    assert result["meta"]["run"]["llmModel"] == fixture.CHAT_MODEL
    assert result["meta"]["run"]["corpus"]["documents"] == 12
    assert any("TEST FIXTURE" in warning for warning in result["meta"]["warnings"])


def test_outage_is_reported_then_retried(stack):
    client, model = stack
    assert settle(client)["state"] == "ready"

    # Only the requests for one question fail, on both sides.
    model.control({"mode": "down", "match": "exposed to the supplier involved"})
    first = finish(
        client,
        client.post("/api/benchmark/jobs", json={"questionIds": ["Q02", "Q13"]}),
    )["result"]

    assert first["meta"]["excluded"] == [{"id": "Q13", "failed": ["basic", "semantic"]}]
    broken = next(row for row in first["questions"] if row["id"] == "Q13")
    for side in ("basic", "semantic"):
        assert "503" in broken[side]["error"]
        assert broken[side]["answer_correctness"] is None

    model.control({"mode": "ok"})
    job_id = client.get("/api/benchmark/jobs").json()["jobs"][0]["id"]
    retried = client.post(f"/api/benchmark/jobs/{job_id}/retry")
    second = finish(client, retried)["result"]

    assert second["meta"]["excluded"] == []
    assert second["meta"]["reused"] == [
        {"id": "Q02", "pipeline": "basic"},
        {"id": "Q02", "pipeline": "semantic"},
    ], "successful runs are not repeated"
    assert second["meta"]["retryOf"] == job_id


@pytest.mark.parametrize(
    "mode, expected",
    [("down", "503"), ("empty", "empty answer"), ("garbage", "not JSON")],
)
def test_compare_reports_a_broken_gateway(stack, mode, expected):
    client, model = stack
    assert settle(client)["state"] == "ready"
    model.control({"mode": mode})

    response = client.post("/api/compare", json={"question": QUESTION})

    assert response.status_code == 503
    assert expected in response.json()["detail"]


def test_one_failing_side_keeps_the_other_answer(stack):
    client, model = stack
    assert settle(client)["state"] == "ready"
    model.control({"mode": "down", "match": "REASONING CHAINS"})  # graph side only

    payload = client.post("/api/compare", json={"question": QUESTION}).json()

    assert payload["basic"]["answer"].startswith(fixture.BANNER)
    assert payload["semantic"] is None
    assert "503" in payload["errors"]["semantic"]


def forget_extractions() -> None:
    for entry in (settings.cache_dir / "extractions").glob("*.json"):
        entry.unlink()


def test_a_rebuild_does_not_replace_a_good_graph_with_a_partial_one(stack):
    client, model = stack
    assert settle(client)["state"] == "ready"
    forget_extractions()

    model.control({"mode": "empty", "match": "DOCUMENT ID:"})
    assert client.post("/api/build", json={"force": True}).status_code == 200
    after = settle(client)

    assert after["state"] == "ready"
    assert "previous pipelines were kept" in after["error"]
    assert after["semantic"]["fallback_documents"] == []
    assert client.post("/api/compare", json={"question": QUESTION}).status_code == 200


def test_partial_graph_is_flagged_and_repaired_by_a_rebuild(stack, monkeypatch):
    client, model = stack
    assert settle(client)["state"] == "ready"
    forget_extractions()

    from app import main, service

    # A first build while extraction fails: embeddings still come from the cache.
    model.control({"mode": "empty", "match": "DOCUMENT ID:"})
    monkeypatch.setattr(main, "engine", service.Engine())
    client.post("/api/build")
    degraded = settle(client)

    assert degraded["state"] == "ready", degraded["error"]
    assert len(degraded["semantic"]["fallback_documents"]) == 12
    assert any("partial" in warning for warning in degraded["warnings"])

    model.control({"mode": "ok"})
    client.post("/api/build", json={"force": True})
    repaired = settle(client)

    assert repaired["semantic"]["fallback_documents"] == []
    assert not any("partial" in warning for warning in repaired["warnings"])


def test_failed_first_build_waits_for_an_explicit_retry(stack, monkeypatch):
    client, model = stack
    assert settle(client)["state"] == "ready"

    from app import main, service

    # A second application whose first build cannot embed anything.
    model.control({"mode": "down"})
    monkeypatch.setattr(settings, "cache_dir", settings.cache_dir / "empty")
    settings.cache_dir.mkdir()
    reset_embedder()
    engine = service.Engine()
    monkeypatch.setattr(main, "engine", engine)
    client.post("/api/build")
    failed = settle(client)

    assert failed["state"] == "error"
    assert "503" in failed["error"]
    refused = client.post("/api/compare", json={"question": QUESTION})
    assert refused.status_code == 503
    assert "POST /api/build" in refused.json()["detail"]

    model.control({"mode": "ok"})
    client.post("/api/build")
    assert settle(client)["state"] == "ready"
