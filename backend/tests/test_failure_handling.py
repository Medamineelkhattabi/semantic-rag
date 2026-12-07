"""Failures are reported as failures, at every layer."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from app.basic_rag.pipeline import BasicRagPipeline
from app.config import Settings, settings
from app.dataset.corpus import CorpusError, Document, read_corpus
from app.embeddings import ApiEmbeddingClient, BaseEmbeddingClient, EmbeddingError
from app.llm import LLMClient, LLMError
from app.semantic_rag.extraction import SemanticExtractor
from app.semantic_rag.pipeline import SemanticRagPipeline
from tests.test_semantic_rag import StubExtractor

SECRET = "sk-very-secret-value-123456"
QUESTION = "Which risk is linked to Project Phoenix?"


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
def make_settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


@pytest.mark.parametrize(
    "values",
    [
        {"embedding_provider": "locale"},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"chunk_size": 0},
        {"top_k": 0},
        {"graph_max_hops": 0},
        {"llm_timeout": 0},
        {"llm_base_url": "localhost:11434/v1"},
        {"llm_base_url": ""},
        {"embedding_base_url": "ftp://example.test"},
    ],
    ids=str,
)
def test_unusable_settings_are_refused(values):
    with pytest.raises(ValidationError):
        make_settings(**values)


def test_a_configuration_error_prints_no_values():
    with pytest.raises(ValidationError) as raised:
        make_settings(llm_api_key=SECRET, chunk_size=100, chunk_overlap=100)

    message = str(raised.value)
    assert "CHUNK_OVERLAP must be smaller" in message
    assert SECRET[:8] not in message and "input_value" not in message


@pytest.mark.parametrize("ending", ["\n", "\r\n", "  "])
def test_blank_space_around_a_key_is_removed(ending):
    configured = make_settings(
        llm_api_key=SECRET + ending, cf_access_client_secret=" " + SECRET + ending
    )

    assert configured.llm_api_key == configured.cf_access_client_secret == SECRET


def test_a_key_with_a_trailing_newline_is_sent_clean(monkeypatch):
    """Sent as it was read, the newline made the HTTP library quote the whole key."""
    configured = make_settings(llm_api_key=SECRET + "\n")
    monkeypatch.setattr(settings, "llm_api_key", configured.llm_api_key)
    seen = {}

    def answer(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    client = LLMClient()
    client._client = httpx.Client(transport=httpx.MockTransport(answer))

    assert client.health()["reachable"] is True
    assert seen["authorization"] == f"Bearer {SECRET}"


@pytest.mark.parametrize(
    "field", ["llm_api_key", "embedding_api_key", "cf_access_client_secret"]
)
@pytest.mark.parametrize("bad", ["\n", "\t", "\u00e9"])
def test_a_key_that_cannot_be_sent_is_refused_without_showing_it(field, bad):
    with pytest.raises(ValidationError) as raised:
        make_settings(**{field: SECRET + bad + "tail"})

    assert "printable ASCII" in str(raised.value)
    assert SECRET[:8] not in str(raised.value)


def test_provider_name_is_normalised():
    assert make_settings(embedding_provider=" Local ").embedding_provider == "local"


def test_env_file_with_a_byte_order_mark_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_MODEL=from-notepad\n", encoding="utf-8-sig")

    assert Settings(_env_file=env).llm_model == "from-notepad"


def test_credentials_are_not_shown():
    configured = make_settings(
        llm_api_key=SECRET,
        llm_base_url="https://user:hunter2-long@gateway.example.test/v1?token=abc",
    )

    assert configured.public_llm_base_url == "https://gateway.example.test/v1"
    shown = configured.redact(f"401 for key {SECRET} via user:hunter2-long")
    assert SECRET not in shown and "hunter2" not in shown


def test_fixture_model_is_recognised():
    assert make_settings(llm_model="test-fixture-model").uses_fixture_model
    assert not make_settings(llm_model="qwen2.5:7b").uses_fixture_model


# ----------------------------------------------------------------------
# Chat client
# ----------------------------------------------------------------------
def chat_with(response: httpx.Response, **client_options):
    client = LLMClient(**client_options)
    client._client = httpx.Client(transport=httpx.MockTransport(lambda _: response))
    return client.chat([{"role": "user", "content": "x"}])


def completion(message, finish_reason="stop"):
    return {"choices": [{"message": message, "finish_reason": finish_reason}]}


@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx.Response(200, json=completion({"content": ""})), "empty answer"),
        (httpx.Response(200, json=completion({"content": "  "})), "empty answer"),
        (httpx.Response(200, json=completion({"content": None})), "empty answer"),
        (
            httpx.Response(
                200, json=completion({"content": "", "reasoning": "Hm,"}, "length")
            ),
            "LLM_MAX_TOKENS",
        ),
        (httpx.Response(200, json={"choices": []}), "no choices"),
        (
            httpx.Response(200, json={"error": {"message": "model not found"}}),
            "model not found",
        ),
        (httpx.Response(200, text="<html>login</html>"), "not JSON"),
        (httpx.Response(200, json=[1, 2]), "not a JSON object"),
    ],
)
def test_a_reply_without_an_answer_is_an_error(response, expected):
    with pytest.raises(LLMError, match=expected):
        chat_with(response)


def test_a_truncated_answer_is_returned_and_marked():
    reply = httpx.Response(200, json=completion({"content": "Part"}, "length"))
    text, meta = chat_with(reply)

    assert (text, meta["finish_reason"]) == ("Part", "length")


def test_gateway_error_text_does_not_leak_the_key(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", SECRET)

    with pytest.raises(LLMError) as raised:
        chat_with(httpx.Response(401, text=f"bad key {SECRET}"))

    assert "401" in str(raised.value) and SECRET not in str(raised.value)


# ----------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------
class Replies(BaseEmbeddingClient):
    model = "scripted"

    def __init__(self, cache_path, reply):
        self.reply = reply
        super().__init__(cache_path)

    def _fetch(self, texts):
        return self.reply


@pytest.mark.parametrize(
    "reply",
    [[], [[]], [["a", "b"]], [[float("nan"), 1.0]], [[1.0], [2.0]], [None]],
    ids=str,
)
def test_unusable_vectors_are_rejected_and_not_cached(tmp_path, reply):
    cache = tmp_path / "emb.jsonl"

    with pytest.raises(EmbeddingError):
        Replies(cache, reply).embed(["alpha"])

    assert not cache.exists()


def test_vectors_of_different_sizes_are_reported(tmp_path):
    cache = tmp_path / "emb.jsonl"
    Replies(cache, [[1.0, 0.0]]).embed(["alpha"])

    with pytest.raises(EmbeddingError, match="sizes differ"):
        Replies(cache, [[1.0, 0.0, 0.0]]).embed(["alpha", "beta"])


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, json={"data": [{"index": 0}]}),
    ],
)
def test_malformed_embedding_replies_are_errors(tmp_path, response):
    client = ApiEmbeddingClient(cache_path=tmp_path / "emb.jsonl")
    client._client = httpx.Client(transport=httpx.MockTransport(lambda _: response))

    with pytest.raises(EmbeddingError):
        client.embed(["alpha"])


# ----------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------
class Provider:
    def __init__(self, reply):
        self.reply = reply

    def generate_structured(self, prompt, **_):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


DOCUMENT = Document(
    doc_id="d1",
    title="Components",
    path="d1.md",
    text="Component C-17 is supplied by Alpha Precision Systems.",
)


def extractor_for(reply, tmp_path) -> SemanticExtractor:
    extractor = SemanticExtractor(provider=Provider(reply), model="test-model")
    extractor._cache_dir = tmp_path
    return extractor


@pytest.mark.parametrize(
    "reply",
    [
        {},
        {"entities": []},
        {"entities": {}, "relationships": []},
        {"answer": "none"},
        [],
    ],
    ids=str,
)
def test_a_wrong_shaped_reply_is_not_cached_as_an_empty_result(tmp_path, reply):
    result = extractor_for(reply, tmp_path).extract(DOCUMENT)

    assert result.method.startswith("fallback")
    assert "ValueError" in result.error
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "entities",
    [
        ["C-17", "R-17"],
        [{"id": "C-17", "type": "component"}],
        [{"type": "Component"}],
    ],
    ids=["strings", "unknown type", "no id"],
)
def test_a_reply_with_only_unusable_entities_is_not_cached(tmp_path, entities):
    reply = {"entities": entities, "relationships": []}

    result = extractor_for(reply, tmp_path).extract(DOCUMENT)

    assert result.method.startswith("fallback")
    assert "usable" in result.error
    assert list(tmp_path.iterdir()) == []


def test_a_reply_with_some_usable_entities_is_kept(tmp_path):
    reply = {
        "entities": ["noise", {"id": "C-17", "type": "Component"}],
        "relationships": [],
    }

    result = extractor_for(reply, tmp_path).extract(DOCUMENT)

    assert result.method == "llm"
    assert [entity.id for entity in result.entities] == ["C-17"]


def test_fallback_records_why_without_the_key(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", SECRET)
    failure = ConnectionError(f"refused for {SECRET}")

    result = extractor_for(failure, tmp_path).extract(DOCUMENT)

    assert "refused" in result.error and SECRET not in result.error


@pytest.mark.parametrize("content", ["{", "[]", json.dumps({"method": "llm"}), ""])
def test_an_unreadable_cache_entry_is_replaced(tmp_path, content):
    extractor = extractor_for({"entities": [], "relationships": []}, tmp_path)
    path = tmp_path / f"{extractor._cache_key(DOCUMENT)}.json"
    path.write_text(content, encoding="utf-8")

    result = extractor.extract(DOCUMENT)

    assert result.method == "llm"
    assert json.loads(path.read_text(encoding="utf-8"))["entities"] == []
    assert not list(tmp_path.glob("*.tmp"))


# ----------------------------------------------------------------------
# Corpus
# ----------------------------------------------------------------------
def test_corpus_problems_name_the_cause(tmp_path):
    with pytest.raises(CorpusError, match="not found"):
        read_corpus(tmp_path / "missing")
    with pytest.raises(CorpusError, match="No markdown"):
        read_corpus(tmp_path)

    (tmp_path / "latin.md").write_bytes("# Café".encode("latin-1"))
    with pytest.raises(CorpusError, match="latin.md is not valid UTF-8"):
        read_corpus(tmp_path)

    (tmp_path / "latin.md").write_text("  \n", encoding="utf-8")
    with pytest.raises(CorpusError, match="latin.md is empty"):
        read_corpus(tmp_path)


def test_a_byte_order_mark_does_not_hide_the_title(tmp_path):
    (tmp_path / "a.md").write_text("# Register\n\nBody.", encoding="utf-8-sig")

    assert read_corpus(tmp_path)[0].title == "Register"


# ----------------------------------------------------------------------
# Pipelines
# ----------------------------------------------------------------------
def test_both_prompts_differ_only_in_the_context(
    fake_embedder, fake_llm, sample_documents, sample_extractions
):
    basic = BasicRagPipeline(embedder=fake_embedder, llm=fake_llm)
    semantic = SemanticRagPipeline(
        embedder=fake_embedder,
        llm=fake_llm,
        extractor=StubExtractor(sample_extractions),
    )
    basic.build(sample_documents)
    semantic.build(sample_documents)

    first = basic.answer(QUESTION)
    second = semantic.answer(QUESTION)
    sent = [
        [message["content"].replace(result.context, "<context>") for message in call]
        for call, result in zip(fake_llm.calls, (first, second), strict=True)
    ]

    assert sent[0] == sent[1]


def test_an_empty_graph_is_a_failure_not_an_empty_answer(
    fake_embedder, fake_llm, sample_documents
):
    from app.semantic_rag.extraction import DocumentExtraction

    nothing = [
        DocumentExtraction(d.doc_id, [], [], "llm", 0.0) for d in sample_documents
    ]
    pipeline = SemanticRagPipeline(
        embedder=fake_embedder, llm=fake_llm, extractor=StubExtractor(nothing)
    )
    pipeline.build(sample_documents)

    with pytest.raises(RuntimeError, match="knowledge graph is empty"):
        pipeline.answer(QUESTION)
    assert fake_llm.calls == []


def test_an_empty_document_list_is_not_replaced_by_the_default_corpus(
    fake_embedder, fake_llm
):
    with pytest.raises(RuntimeError, match="no text chunks"):
        BasicRagPipeline(embedder=fake_embedder, llm=fake_llm).build([])
