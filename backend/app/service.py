"""Engine singleton and response serialisation.

Holds one built instance of each pipeline. Building the semantic pipeline
requires LLM extraction over the corpus, so the build runs in a background
thread and its progress is exposed through ``/api/status``. A rebuild produces
new pipeline objects and swaps them in only when it succeeds, so requests keep
using the previous ones meanwhile.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .basic_rag.pipeline import BasicRagPipeline, BasicRagResult
from .config import settings
from .dataset.benchmark import BenchmarkQuestion, select_questions
from .dataset.corpus import load_corpus, read_corpus
from .evaluation.runner import BenchmarkRunner, basic_ranked_docs, semantic_ranked_docs
from .prompting import ANSWER_INSTRUCTION, ANSWER_SYSTEM_PROMPT
from .semantic_rag.pipeline import SemanticRagPipeline, SemanticRagResult
from .version import APP_VERSION

logger = logging.getLogger("rag_lab.engine")

FIXTURE_WARNING = (
    "TEST FIXTURE: the configured model is a stand-in, not a language model. "
    "Answers and metrics are not results."
)


class EngineNotReady(RuntimeError):
    """The pipelines are not built."""


class ComparisonFailed(RuntimeError):
    """Neither pipeline produced an answer."""


def describe_error(exc: BaseException) -> str:
    return settings.redact(f"{type(exc).__name__}: {exc}")


def graph_regression(old: Dict[str, Any], new: Dict[str, Any]) -> str:
    """Why a newly built graph is worse than the one in service, or ``""``."""
    if old.get("entities") and new.get("entities") == 0:
        return "The new knowledge graph is empty, so the previous one was kept."
    before = len(old.get("fallback_documents") or [])
    after = len(new.get("fallback_documents") or [])
    if after > before:
        return (
            f"Model extraction failed for {after} document(s), against {before} "
            "before, so the previous pipelines were kept. First error: "
            f"{new.get('fallback_error') or 'unknown'}"
        )
    return ""


class Engine:
    """Lazily-built holder for both pipelines."""

    def __init__(
        self,
        basic_factory: Callable[[], BasicRagPipeline] = BasicRagPipeline,
        semantic_factory: Callable[[], SemanticRagPipeline] = SemanticRagPipeline,
    ) -> None:
        self._basic_factory = basic_factory
        self._semantic_factory = semantic_factory
        self.basic = basic_factory()
        self.semantic = semantic_factory()
        self.state: str = "idle"          # idle | building | ready | error
        self.stage: str = ""
        self.error: str = ""
        self.built_at: Optional[float] = None
        self.rebuilding: bool = False
        #: Ids of the documents the current pipelines were built from. ``None``
        #: when the pipelines were not built by this engine.
        self.corpus_ids: Optional[Set[str]] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def status(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "stage": self.stage,
            "error": self.error,
            "builtAt": self.built_at,
            "rebuilding": self.rebuilding,
            "warnings": self.warnings(),
            "basic": self.basic.build_stats,
            "semantic": self.semantic.build_stats,
        }

    def warnings(self) -> List[str]:
        """Reasons not to read the current results at face value."""
        warnings: List[str] = []
        if settings.uses_fixture_model:
            warnings.append(FIXTURE_WARNING)
        if not self.ready:
            return warnings

        stats = self.semantic.build_stats
        fallback = stats.get("fallback_documents") or []
        if fallback:
            reason = stats.get("fallback_error") or "unknown"
            warnings.append(
                f"The knowledge graph is partial: model extraction failed for "
                f"{len(fallback)} of {stats.get('documents')} documents and a regex "
                f"fallback was used. First error: {reason}"
            )
        if stats and not stats.get("entities"):
            warnings.append(
                "The knowledge graph is empty, so Semantic RAG cannot answer."
            )
        return warnings

    # ------------------------------------------------------------------
    def _build(self) -> None:
        try:
            self.stage = "loading corpus"
            documents = read_corpus()
            basic, semantic = self._basic_factory(), self._semantic_factory()

            self.stage = "basic rag: chunking + embedding"
            basic.build(documents)

            self.stage = "semantic rag: extraction + knowledge graph"
            semantic.build(documents)

            if self.state == "ready":  # a rebuild, with pipelines in service
                regression = graph_regression(
                    self.semantic.build_stats, semantic.build_stats
                )
                if regression:
                    raise RuntimeError(regression)

            with self._lock:
                self.basic, self.semantic = basic, semantic
                self.corpus_ids = {doc.doc_id for doc in documents}
                self.built_at = time.time()
                self.state = "ready"
                self.error = ""
            load_corpus.cache_clear()
            logger.info("Pipelines built from %d documents.", len(documents))
        except Exception as exc:
            message = describe_error(exc)
            logger.error("Build failed: %s", message)
            logger.debug("Build traceback", exc_info=True)
            with self._lock:
                self.error = message
                # A failed rebuild leaves the previous pipelines in service.
                if self.state != "ready":
                    self.state = "error"
        finally:
            self.stage = ""
            self.rebuilding = False

    def start_build(self, *, force: bool = False, block: bool = False) -> None:
        """Build in the background unless a build is already running.

        A ready engine is only rebuilt when ``force`` is true.
        """
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            if not running and (force or self.state != "ready"):
                # Set the state before the thread starts, so a caller that checks
                # it straight away does not mistake "not yet started" for failed.
                if self.state == "ready":
                    self.rebuilding = True
                else:
                    self.state = "building"
                self.error = ""
                self._thread = threading.Thread(target=self._build, daemon=True)
                self._thread.start()
            thread = self._thread
        if block and thread is not None:
            thread.join()

    def ensure_ready(self, timeout: float = 900.0) -> None:
        """Wait for the first build, raising if there are no pipelines to use.

        A failed build is not retried here: that is an explicit ``start_build``.
        """
        if self.state == "ready":
            return
        if self.state == "error":
            raise EngineNotReady(
                f"The engine failed to build. {self.error} "
                "Fix the cause, then rebuild (POST /api/build)."
            )
        self.start_build()
        deadline = time.time() + timeout
        while self.state == "building" and time.time() < deadline:
            time.sleep(0.05)
        if self.state != "ready":
            raise EngineNotReady(self.error or f"Engine not ready (state={self.state})")

    # ------------------------------------------------------------------
    def _snapshot(self) -> Tuple[BasicRagPipeline, SemanticRagPipeline]:
        """A matching pair of pipelines, unaffected by a rebuild finishing later."""
        with self._lock:
            return self.basic, self.semantic

    def compare(self, question: str) -> Dict[str, Any]:
        """Answer one question with both pipelines.

        A failure on one side is reported next to the other side's answer.
        """
        self.ensure_ready()
        basic, semantic = self._snapshot()
        runs = {
            "basic": lambda: serialise_basic(basic.answer(question)),
            "semantic": lambda: serialise_semantic(semantic.answer(question), semantic),
        }
        sides: Dict[str, Optional[Dict[str, Any]]] = {}
        errors: Dict[str, str] = {}
        for name, run in runs.items():
            try:
                sides[name] = run()
            except Exception as exc:
                sides[name] = None
                errors[name] = describe_error(exc)
                logger.warning("%s pipeline failed: %s", name, errors[name])

        if len(errors) == len(runs):
            raise ComparisonFailed(
                "Both pipelines failed. "
                + " | ".join(f"{name}: {error}" for name, error in errors.items())
            )

        return {
            "question": question,
            **sides,
            "errors": errors,
            "warnings": self.warnings(),
            "shared": {
                "llmModel": settings.llm_model,
                "embeddingModel": settings.active_embedding_model,
                "documents": len(semantic.documents),
                "temperature": settings.llm_temperature,
                "systemPrompt": ANSWER_SYSTEM_PROMPT,
                "instruction": ANSWER_INSTRUCTION,
            },
        }

    def run_benchmark(
        self, question_ids: Optional[List[str]] = None, **runner_options: Any
    ) -> Dict[str, Any]:
        # Validate first: a bad request must not wait for, or trigger, a build.
        questions = select_questions(question_ids)
        self.ensure_ready()
        basic, semantic = self._snapshot()
        run = self.describe_run(semantic)
        result = BenchmarkRunner(basic, semantic).run(
            questions,
            unavailable=self._unavailable(questions),
            **runner_options,
        )
        result["meta"]["run"] = run
        result["meta"]["warnings"] = run["warnings"]
        return result

    def _unavailable(self, questions: List[BenchmarkQuestion]) -> Dict[str, str]:
        """Questions whose expected documents are not in the built corpus."""
        if self.corpus_ids is None:
            return {}
        missing = {
            q.id: sorted(set(q.relevant_docs) - self.corpus_ids) for q in questions
        }
        return {
            question_id: "Not run: expected documents are not in the corpus: "
            + ", ".join(docs)
            for question_id, docs in missing.items()
            if docs
        }

    def describe_run(self, semantic: SemanticRagPipeline) -> Dict[str, Any]:
        """What is needed to tell whether two benchmark results are comparable."""
        digest = hashlib.sha256()
        for doc in semantic.documents:
            digest.update(f"{doc.doc_id}\0{doc.text}\0".encode("utf-8"))
        stats = semantic.build_stats
        return {
            "startedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "appVersion": APP_VERSION,
            "engineBuiltAt": self.built_at,
            "llmModel": settings.llm_model,
            "extractionModel": settings.llm_extraction_model,
            "embeddingModel": settings.active_embedding_model,
            "temperature": settings.llm_temperature,
            "maxTokens": settings.llm_max_tokens,
            "chunkSize": settings.chunk_size,
            "chunkOverlap": settings.chunk_overlap,
            "topK": settings.top_k,
            "graphMaxHops": settings.graph_max_hops,
            "graphMaxSeeds": settings.graph_max_seeds,
            "entityLinkThreshold": settings.entity_link_threshold,
            "corpus": {
                "documents": len(semantic.documents),
                "characters": sum(len(doc.text) for doc in semantic.documents),
                "sha256": digest.hexdigest(),
            },
            "extractionMethods": stats.get("extraction_methods", []),
            "graph": {
                "entities": stats.get("entities"),
                "relationships": stats.get("relationships"),
            },
            "warnings": self.warnings(),
        }


# ----------------------------------------------------------------------
# Serialisers
# ----------------------------------------------------------------------
def serialise_basic(result: BasicRagResult) -> Dict[str, Any]:
    return {
        "answer": result.answer,
        "chunks": [
            {
                "chunkId": chunk.chunk_id,
                "docId": chunk.doc_id,
                "docTitle": chunk.doc_title,
                "text": chunk.text,
                "score": round(chunk.score, 4),
                "rank": chunk.rank,
            }
            for chunk in result.chunks
        ],
        "sources": result.sources,
        "rankedDocs": basic_ranked_docs(result),
        "context": result.context,
        "latency": result.latency,
        "stats": result.stats,
    }


def serialise_semantic(
    result: SemanticRagResult, pipeline: SemanticRagPipeline
) -> Dict[str, Any]:
    def node_label(node_id: str) -> str:
        node = pipeline.graph.nodes.get(node_id)
        return node.name if node else node_id

    def node_type(node_id: str) -> str:
        node = pipeline.graph.nodes.get(node_id)
        return node.type if node else "Unknown"

    paths = []
    for path in result.paths:
        if not path:
            continue
        node_ids = [path[0].source] + [step.target for step in path]
        paths.append(
            {
                "nodes": [
                    {"id": nid, "label": node_label(nid), "type": node_type(nid)}
                    for nid in node_ids
                ],
                "steps": [
                    {
                        "source": step.source,
                        "relation": step.relation,
                        "target": step.target,
                        "direction": step.direction,
                        "docIds": step.doc_ids,
                        "evidence": step.evidence,
                        "phrase": step.phrase(),
                    }
                    for step in path
                ],
                "hops": len(path),
                "chain": "  ->  ".join(node_ids),
            }
        )

    return {
        "answer": result.answer,
        "entities": [
            {
                "id": seed.id,
                "label": seed.name,
                "type": seed.type,
                "score": round(seed.score, 4),
                "method": seed.method,
            }
            for seed in result.seeds
        ],
        "targetTypes": result.target_types,
        "relationships": [
            {
                "source": fact.source,
                "relation": fact.relation,
                "target": fact.target,
                "docIds": fact.doc_ids,
                "evidence": fact.evidence,
                "onPath": fact.on_path,
                "sentence": fact.to_sentence(),
            }
            for fact in result.facts
        ],
        "paths": paths,
        "primaryPath": paths[0] if paths else None,
        "passages": [
            {
                "docId": passage.doc_id,
                "docTitle": passage.doc_title,
                "heading": passage.heading,
                "text": passage.text,
                "matchedEntities": passage.matched_entities,
            }
            for passage in result.passages
        ],
        "subgraphNodes": result.subgraph_nodes,
        "sources": result.sources,
        "rankedDocs": semantic_ranked_docs(result),
        "context": result.context,
        "latency": result.latency,
        "stats": result.stats,
    }


engine = Engine()
