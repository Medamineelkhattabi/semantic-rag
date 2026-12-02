"""A benchmark run uses exactly the questions that were asked for.

An empty or unrecognised selection used to fall through to the full benchmark,
which costs two model calls per question that nobody requested.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import service
from app.dataset.benchmark import BENCHMARK
from app.evaluation.runner import BenchmarkRunner
from tests import test_api

client = test_api.client  # reuse the offline API fixture

URL = "/api/benchmark/run"
ALL_IDS = [question.id for question in BENCHMARK]


class RecordingPipeline:
    def __init__(self) -> None:
        self.asked = []

    def answer(self, question):
        self.asked.append(question)
        return SimpleNamespace(
            chunks=[], facts=[], passages=[], context="", answer="", latency={}
        )


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
def test_runner_refuses_an_empty_selection_without_calling_a_pipeline():
    basic, semantic = RecordingPipeline(), RecordingPipeline()

    with pytest.raises(ValueError, match="No benchmark questions selected"):
        BenchmarkRunner(basic, semantic).run([])

    assert basic.asked == semantic.asked == []


def test_runner_without_a_selection_still_runs_everything():
    basic, semantic = RecordingPipeline(), RecordingPipeline()

    result = BenchmarkRunner(basic, semantic).run()

    assert result["meta"]["questionCount"] == len(BENCHMARK)
    assert len(basic.asked) == len(semantic.asked) == len(BENCHMARK)


def test_invalid_selection_is_refused_before_waiting_for_a_build(monkeypatch):
    engine = service.Engine()

    def must_not_build(*_, **__):
        raise AssertionError("the engine was asked to build")

    monkeypatch.setattr(engine, "ensure_ready", must_not_build)

    for selection in ([], ["Q99"]):
        with pytest.raises(ValueError):
            engine.run_benchmark(selection)


# ----------------------------------------------------------------------
# API: requests that must not run anything
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "body, message",
    [
        ({"questionIds": []}, "No benchmark questions selected"),
        ({"question_ids": []}, "No benchmark questions selected"),
        ({"questionIds": ["Q99"]}, "Unknown benchmark question id(s): 'Q99'"),
        ({"questionIds": ["Q01", "Q99"]}, "Unknown benchmark question id(s): 'Q99'"),
        ({"questionIds": [""]}, "Unknown benchmark question id(s): ''"),
        ({"questionIds": ["q01"]}, "Unknown benchmark question id(s): 'q01'"),
    ],
)
def test_empty_or_unknown_selection_is_rejected(client, fake_llm, body, message):
    response = client.post(URL, json=body)

    assert response.status_code == 422
    assert response.json()["detail"].startswith(message)
    assert fake_llm.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"questionIDs": []},
        {"ids": ["Q01"]},
        {"questionIds": "Q01"},
        {"questionIds": ["Q01"], "question_ids": []},
        ["Q01"],
        [],
    ],
)
def test_misshapen_request_is_rejected(client, fake_llm, body):
    """A misspelt field used to be ignored, which ran the whole benchmark."""
    response = client.post(URL, json=body)

    assert response.status_code == 422
    assert fake_llm.calls == []


@pytest.mark.parametrize(
    "content_type", ["text/plain", "application/x-www-form-urlencoded", None]
)
def test_body_that_is_not_declared_as_json_does_not_run_everything(
    client, fake_llm, content_type
):
    headers = {"content-type": content_type} if content_type else {}

    response = client.post(URL, content=b'{"questionIds": []}', headers=headers)

    assert response.status_code == 422
    assert fake_llm.calls == []


@pytest.mark.parametrize("params", [{"questionIds": "Q01"}, {"ids": ""}], ids=str)
def test_selection_in_the_url_is_rejected_rather_than_ignored(client, fake_llm, params):
    response = client.post(URL, params=params)

    assert response.status_code == 422
    assert "questionIds" in response.json()["detail"]
    assert fake_llm.calls == []


# ----------------------------------------------------------------------
# API: requests that keep working
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"json": {}},
        {"json": {"questionIds": None}},
        {"content": b"null", "headers": {"content-type": "application/json"}},
    ],
    ids=str,
)
def test_omitted_selection_runs_the_whole_benchmark(client, fake_llm, kwargs):
    response = client.post(URL, **kwargs)

    assert response.status_code == 200
    assert [q["id"] for q in response.json()["questions"]] == ALL_IDS
    assert len(fake_llm.calls) == 2 * len(ALL_IDS)


def test_repeated_ids_run_once_in_benchmark_order(client, fake_llm):
    response = client.post(URL, json={"questionIds": ["Q10", "Q01", "Q10"]})

    assert response.status_code == 200
    assert [q["id"] for q in response.json()["questions"]] == ["Q01", "Q10"]
    assert len(fake_llm.calls) == 4
