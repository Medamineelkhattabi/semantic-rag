"""A fallback extraction must not outlive the outage that caused it.

The regex fallback keeps the demo bootable when the model is unreachable. If its
result is cached, the degraded graph is served for good, even after the model
recovers, because the cached entry is read before the model is ever called.
"""

from __future__ import annotations

import json

import pytest

from app.config import settings
from app.dataset.corpus import Document
from app.semantic_rag.extraction import SemanticExtractor


class FlakyProvider:
    """Fails while ``down`` is true, otherwise returns a fixed extraction."""

    def __init__(self) -> None:
        self.down = False
        self.calls = 0

    def generate_structured(self, prompt, **_):
        self.calls += 1
        if self.down:
            raise ConnectionError("model unavailable")
        return {
            "entities": [
                {"id": "C-17", "name": "C-17", "type": "Component"},
                {"id": "Alpha Precision Systems", "name": "Alpha Precision Systems", "type": "Supplier"},
            ],
            "relationships": [
                {"source": "C-17", "target": "Alpha Precision Systems", "type": "supplied_by"}
            ],
        }


@pytest.fixture
def doc() -> Document:
    return Document(
        doc_id="d1",
        title="Components",
        path="d1.md",
        text="Component C-17 is supplied by Alpha Precision Systems.",
    )


@pytest.fixture
def provider() -> FlakyProvider:
    return FlakyProvider()


@pytest.fixture
def extractor(provider, tmp_path) -> SemanticExtractor:
    instance = SemanticExtractor(provider=provider, model="test-model")
    instance._cache_dir = tmp_path
    return instance


def test_fallback_result_is_not_written_to_the_cache(extractor, provider, doc, tmp_path):
    provider.down = True

    result = extractor.extract(doc)

    assert result.method.startswith("fallback")
    assert result.relationships, "the fallback must still produce a usable graph"
    assert list(tmp_path.iterdir()) == []


def test_model_is_called_again_once_it_recovers(extractor, provider, doc):
    provider.down = True
    extractor.extract(doc)
    provider.down = False

    recovered = extractor.extract(doc)
    cached = extractor.extract(doc)

    assert recovered.method == "llm"
    assert cached.method == "llm+cache"
    assert provider.calls == 2


def test_fallback_entry_left_by_an_earlier_version_is_replaced(extractor, provider, doc, tmp_path):
    path = tmp_path / f"{extractor._cache_key(doc)}.json"
    path.write_text(
        json.dumps(
            {
                "doc_id": doc.doc_id,
                "method": "fallback (InternalServerError)",
                "entities": [],
                "relationships": [],
                "rejected": [],
            }
        ),
        encoding="utf-8",
    )

    result = extractor.extract(doc)

    assert result.method == "llm"
    assert provider.calls == 1
    assert json.loads(path.read_text(encoding="utf-8"))["method"] == "llm"


def test_cached_model_result_is_still_used_during_an_outage(extractor, provider, doc):
    extractor.extract(doc)
    provider.down = True

    result = extractor.extract(doc)

    assert result.method == "llm+cache"
    assert provider.calls == 1


def test_disabled_fallback_raises_and_caches_nothing(extractor, provider, doc, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "allow_extraction_fallback", False)
    provider.down = True

    with pytest.raises(ConnectionError):
        extractor.extract(doc)

    assert list(tmp_path.iterdir()) == []
