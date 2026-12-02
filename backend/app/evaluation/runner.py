"""Benchmark runner.

Runs the identical question set through both pipelines and scores them with the
identical rubric, then aggregates overall and by difficulty / hop count.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..basic_rag.pipeline import BasicRagPipeline, BasicRagResult
from ..config import settings
from ..dataset.benchmark import BENCHMARK, BenchmarkQuestion, SelectionError
from ..semantic_rag.pipeline import SemanticRagPipeline, SemanticRagResult
from .metrics import (
    QuestionScore,
    aggregate,
    aggregate_by,
    excluded_questions,
    failed_score,
    score_question,
)

PIPELINES = ("basic", "semantic")
NOT_RUN_CANCELLED = "Not run: the benchmark was cancelled."

#: Successful results from an earlier run, keyed by (question id, pipeline).
Previous = Mapping[Tuple[str, str], QuestionScore]


def basic_ranked_docs(result: BasicRagResult) -> List[str]:
    """Documents in the order Basic RAG surfaced them (best chunk first)."""
    ordered: List[str] = []
    for chunk in result.chunks:
        if chunk.doc_id not in ordered:
            ordered.append(chunk.doc_id)
    return ordered


def semantic_ranked_docs(result: SemanticRagResult) -> List[str]:
    """Documents in the order Semantic RAG surfaced them.

    Path-supporting provenance ranks first, then the expanded passages —
    mirroring the order in which the evidence enters the prompt.
    """
    ordered: List[str] = []
    for fact in result.facts:
        if not fact.on_path:
            continue
        for doc_id in fact.doc_ids:
            if doc_id not in ordered:
                ordered.append(doc_id)
    for passage in result.passages:
        if passage.doc_id not in ordered:
            ordered.append(passage.doc_id)
    for fact in result.facts:
        for doc_id in fact.doc_ids:
            if doc_id not in ordered:
                ordered.append(doc_id)
    return ordered


class BenchmarkRunner:
    def __init__(
        self,
        basic: BasicRagPipeline,
        semantic: SemanticRagPipeline,
        max_consecutive_failures: Optional[int] = None,
    ) -> None:
        self.basic = basic
        self.semantic = semantic
        self.max_consecutive_failures = (
            settings.benchmark_max_consecutive_failures
            if max_consecutive_failures is None
            else max_consecutive_failures
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _identity(question: BenchmarkQuestion, pipeline_name: str) -> Dict[str, Any]:
        return dict(
            question_id=question.id,
            question=question.question,
            pipeline=pipeline_name,
            hops=question.hops,
            difficulty=question.difficulty,
            relevant_docs=question.relevant_docs,
        )

    def _failed(
        self, question: BenchmarkQuestion, pipeline_name: str, reason: str
    ) -> QuestionScore:
        return failed_score(**self._identity(question, pipeline_name), error=reason)

    def _run_one(
        self, question: BenchmarkQuestion, pipeline_name: str
    ) -> QuestionScore:
        result: Any
        try:
            if pipeline_name == "basic":
                result = self.basic.answer(question.question)
                ranked = basic_ranked_docs(result)
            else:
                result = self.semantic.answer(question.question)
                ranked = semantic_ranked_docs(result)

            stats = getattr(result, "stats", None) or {}
            return score_question(
                ranked_docs=ranked,
                context=result.context,
                answer=result.answer,
                latency=result.latency,
                keypoints=question.keypoints,
                truncated=stats.get("finish_reason") == "length",
                **self._identity(question, pipeline_name),
            )
        except Exception as exc:
            reason = settings.redact(f"{type(exc).__name__}: {exc}")
            return self._failed(question, pipeline_name, reason)

    # ------------------------------------------------------------------
    def run(
        self,
        questions: Optional[Sequence[BenchmarkQuestion]] = None,
        *,
        previous: Optional[Previous] = None,
        unavailable: Optional[Mapping[str, str]] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Run ``questions``, or the whole benchmark when none are given.

        An empty sequence raises ``SelectionError``.

        ``previous`` results are reused instead of run again. ``unavailable``
        maps question ids to the reason they cannot be scored. ``on_progress``
        receives (runs finished, runs in total, next run). ``should_cancel`` is
        checked before each run; the runs left are recorded as not run.
        """
        questions = list(BENCHMARK if questions is None else questions)
        if not questions:
            raise SelectionError("No benchmark questions selected.")
        previous = previous or {}
        unavailable = unavailable or {}
        started = time.perf_counter()

        total = len(questions) * len(PIPELINES)
        scores: Dict[str, List[QuestionScore]] = {name: [] for name in PIPELINES}
        reused: List[Dict[str, str]] = []
        finished = 0
        failures_in_a_row = 0
        cancelled = False
        stopped = ""

        for question in questions:
            for name in PIPELINES:
                if on_progress:
                    on_progress(finished, total, f"{question.id} ({name})")
                earlier = previous.get((question.id, name))
                if earlier is not None:
                    score = earlier
                    reused.append({"id": question.id, "pipeline": name})
                elif question.id in unavailable:
                    score = self._failed(question, name, unavailable[question.id])
                elif cancelled or (should_cancel and should_cancel()):
                    cancelled = True
                    score = self._failed(question, name, NOT_RUN_CANCELLED)
                elif stopped:
                    score = self._failed(question, name, f"Not run: {stopped}")
                else:
                    score = self._run_one(question, name)
                    failures_in_a_row = failures_in_a_row + 1 if score.error else 0
                    if (
                        self.max_consecutive_failures
                        and failures_in_a_row >= self.max_consecutive_failures
                    ):
                        stopped = (
                            f"the benchmark stopped after {failures_in_a_row} "
                            "failed runs in a row."
                        )
                scores[name].append(score)
                finished += 1
        if on_progress:
            on_progress(finished, total, "")

        # Every average below uses the same questions for both pipelines: those
        # each of them produced a result for.
        excluded = excluded_questions([q.id for q in questions], scores)
        basic_scores, semantic_scores = scores["basic"], scores["semantic"]

        return {
            "questions": [
                {
                    "id": q.id,
                    "question": q.question,
                    "hops": q.hops,
                    "difficulty": q.difficulty,
                    "relevantDocs": q.relevant_docs,
                    "basic": basic.to_dict(),
                    "semantic": semantic.to_dict(),
                }
                for q, basic, semantic in zip(questions, basic_scores, semantic_scores)
            ],
            "summary": {
                name: aggregate(side, excluded) for name, side in scores.items()
            },
            "byDifficulty": {
                name: aggregate_by(side, "difficulty", excluded)
                for name, side in scores.items()
            },
            "byHops": {
                name: aggregate_by(side, "hops", excluded)
                for name, side in scores.items()
            },
            "meta": {
                "questionCount": len(questions),
                "comparedQuestionIds": [
                    q.id for q in questions if q.id not in excluded
                ],
                "excluded": [
                    {"id": question_id, "failed": failed}
                    for question_id, failed in excluded.items()
                ],
                "cancelled": cancelled,
                "stopped": stopped,
                "reused": reused,
                "wallClockMs": round((time.perf_counter() - started) * 1000, 2),
                "errors": [
                    s.error
                    for s in (*basic_scores, *semantic_scores)
                    if s.error
                ],
            },
        }
