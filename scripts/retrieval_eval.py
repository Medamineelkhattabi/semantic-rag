"""Retrieval-only evaluation: no language model and no API key.

Runs both retrievers over the bundled corpus and benchmark questions and prints
document-level retrieval metrics.

The graph side is built from the hand-written reference graph in
``reference_graph.py``, which lists the relations the corpus states. It does not
use model extraction, so treat its numbers as a best case for graph retrieval.
Nothing here measures extraction quality, answer quality or latency.

Usage, from the repository root with backend/requirements.txt installed:

    python scripts/retrieval_eval.py

The first run downloads the local embedding model (BAAI/bge-small-en-v1.5) into
backend/cache/models, unless FASTEMBED_CACHE_PATH points elsewhere.
"""

from __future__ import annotations

import contextlib
import io
import os
import statistics
import sys
import tempfile
from pathlib import Path

# Set before the application reads its settings; these override any .env file.
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["LOCAL_EMBEDDING_MODEL"] = "BAAI/bge-small-en-v1.5"
os.environ["CHUNK_SIZE"] = "700"
os.environ["CHUNK_OVERLAP"] = "120"
os.environ["GRAPH_MAX_SEEDS"] = "6"
os.environ["ENTITY_LINK_THRESHOLD"] = "0.45"
os.environ["CACHE_DIR"] = tempfile.mkdtemp(prefix="retrieval-eval-")

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "backend"), str(HERE)]
# Results go to a temporary cache, but the downloaded model is kept.
if "FASTEMBED_CACHE_PATH" not in os.environ:
    MODELS = HERE.parent / "backend" / "cache" / "models"
    os.environ.setdefault("FASTEMBED_CACHE_DIR", str(MODELS))

from app.basic_rag.pipeline import BasicRagPipeline  # noqa: E402
from app.dataset.benchmark import BENCHMARK  # noqa: E402
from app.dataset.corpus import load_corpus  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.evaluation import metrics  # noqa: E402
from app.evaluation.runner import basic_ranked_docs, semantic_ranked_docs  # noqa: E402
from app.semantic_rag.pipeline import SemanticRagPipeline  # noqa: E402
from reference_graph import ReferenceExtractor  # noqa: E402


class NoModel:
    """Stands in for the language model: this script never generates answers."""

    def chat(self, messages, **_):
        return "", {"latency_ms": 0.0, "model": "none"}


def evaluate(label, retrieve) -> None:
    rows = []
    for question in BENCHMARK:
        ranked, context = retrieve(question.question)
        precision = metrics.precision(ranked, question.relevant_docs)
        recall = metrics.recall(ranked, question.relevant_docs)
        rows.append((
            precision,
            recall,
            metrics.f1_score(precision, recall),
            metrics.reciprocal_rank(ranked, question.relevant_docs),
            metrics.coverage(context, question.keypoints),
            len(context),
            len(set(ranked)),
        ))
    p, r, f1, mrr, coverage, chars, docs = (statistics.mean(column) for column in zip(*rows))
    print(f"{label:30} {p:6.3f} {r:6.3f} {f1:6.3f} {mrr:6.3f} {coverage:8.3f} {chars:9.0f} {docs:5.1f}")


def main() -> None:
    documents = load_corpus()
    embedder = get_embedder()
    basic = BasicRagPipeline(embedder=embedder, llm=NoModel())
    graph = SemanticRagPipeline(embedder=embedder, llm=NoModel(), extractor=ReferenceExtractor(documents))
    with contextlib.redirect_stdout(io.StringIO()):  # hide library progress bars
        basic.build(documents)
        graph.build(documents)

    print(f"{len(documents)} documents, {sum(len(d.text) for d in documents)} characters, "
          f"{len(BENCHMARK)} questions, reference graph of {len(graph.graph.nodes)} entities "
          f"and {len(graph.graph.edges)} relations\n")
    print(f"{'retriever':30} {'prec':>6} {'recall':>6} {'F1':>6} {'MRR':>6} {'coverage':>8} {'chars':>9} {'docs':>5}")

    for top_k in (3, 5, 10, 15):
        def run_basic(question, top_k=top_k):
            result = basic.answer(question, top_k=top_k)
            return basic_ranked_docs(result), result.context
        evaluate(f"basic, top_k={top_k}", run_basic)

    for hops in (1, 3, 5):
        def run_graph(question, hops=hops):
            result = graph.answer(question, hops=hops)
            return semantic_ranked_docs(result), result.context
        evaluate(f"reference graph, hops={hops}", run_graph)

    everything = "\n".join(d.text for d in documents)
    evaluate("whole corpus, no retrieval", lambda _: ([d.doc_id for d in documents], everything))


if __name__ == "__main__":
    main()
