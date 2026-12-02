"""Evaluation metrics.

Every number the UI displays is computed here from ground truth. Nothing is
hardcoded, and both pipelines are scored by the identical functions.

Retrieval is scored at *document* level, which is the only unit the two
pipelines have in common: Basic RAG returns chunks, Semantic RAG returns facts
and passages, but both ultimately claim a set of source documents.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence

from ..matching import contains_term


#: A normalised surface form that is an identifier, e.g. "c-31" or "inc-1042".
_IDENTIFIER_RE = re.compile(r"[a-z]{1,5}-\d+|prj-[a-z]+")

#: Typographic characters that LLMs emit inside identifiers, folded to ASCII
#: before matching. Without this, a model that renders "C-2048" with a
#: non-breaking hyphen (U+2011) scores zero on a keypoint it answered
#: perfectly — the metric would be measuring typography, not correctness.
_UNICODE_FOLD = str.maketrans(
    {
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "‒": "-",  # figure dash
        "–": "-",  # en dash
        "—": "-",  # em dash
        "―": "-",  # horizontal bar
        "−": "-",  # minus sign
        "－": "-",  # fullwidth hyphen-minus
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
    }
)


def _normalise(text: str) -> str:
    """Lowercase, fold typographic characters, and collapse whitespace.

    ``\\s`` already covers Unicode spaces (NBSP, narrow NBSP) for str patterns.
    """
    return re.sub(r"\s+", " ", (text or "").translate(_UNICODE_FOLD)).strip().lower()


# ----------------------------------------------------------------------
# Retrieval metrics
# ----------------------------------------------------------------------
def precision(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    retrieved_set = set(retrieved)
    if not retrieved_set:
        return 0.0
    relevant_set = set(relevant)
    return len(retrieved_set & relevant_set) / len(retrieved_set)


def recall(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(set(retrieved) & relevant_set) / len(relevant_set)


def f1_score(prec: float, rec: float) -> float:
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant document (0 if none retrieved)."""
    relevant_set = set(relevant)
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant_set:
            return 1.0 / position
    return 0.0


# ----------------------------------------------------------------------
# Content metrics
# ----------------------------------------------------------------------
def _form_appears(haystack: str, form: str) -> bool:
    """Identifiers must match whole ("c-31" is not in "c-3120"); other forms
    match as substrings."""
    needle = _normalise(form)
    if _IDENTIFIER_RE.fullmatch(needle):
        return contains_term(haystack, needle)
    return needle in haystack


def keypoint_hits(text: str, keypoints: Sequence[Sequence[str]]) -> List[bool]:
    """For each keypoint, whether any of its accepted surface forms appears."""
    haystack = _normalise(text)
    return [
        any(_form_appears(haystack, form) for form in forms if form)
        for forms in keypoints
    ]


def coverage(text: str, keypoints: Sequence[Sequence[str]]) -> float:
    if not keypoints:
        return 1.0
    hits = keypoint_hits(text, keypoints)
    return sum(hits) / len(hits)


# ----------------------------------------------------------------------
@dataclass
class QuestionScore:
    question_id: str
    question: str
    pipeline: str
    hops: int
    difficulty: str

    #: Every metric is ``None`` when the run failed: no result is not a zero.
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]
    mrr: Optional[float]
    context_coverage: Optional[float]
    answer_correctness: Optional[float]

    latency_ms: Optional[float]
    retrieval_ms: Optional[float]
    generation_ms: Optional[float]
    context_chars: Optional[int] = None

    retrieved_docs: List[str] = field(default_factory=list)
    relevant_docs: List[str] = field(default_factory=list)
    missed_keypoints: List[str] = field(default_factory=list)
    answer: str = ""
    error: str = ""
    #: The model stopped at its token limit, so the answer may be incomplete.
    truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def score_question(
    *,
    question_id: str,
    question: str,
    pipeline: str,
    hops: int,
    difficulty: str,
    ranked_docs: Sequence[str],
    relevant_docs: Sequence[str],
    keypoints: Sequence[Sequence[str]],
    context: str,
    answer: str,
    latency: Dict[str, float],
    truncated: bool = False,
) -> QuestionScore:
    prec = precision(ranked_docs, relevant_docs)
    rec = recall(ranked_docs, relevant_docs)
    hits = keypoint_hits(answer, keypoints)
    missed = [forms[0] for forms, hit in zip(keypoints, hits) if not hit]

    return QuestionScore(
        question_id=question_id,
        question=question,
        pipeline=pipeline,
        hops=hops,
        difficulty=difficulty,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1_score(prec, rec), 4),
        mrr=round(reciprocal_rank(ranked_docs, relevant_docs), 4),
        context_coverage=round(coverage(context, keypoints), 4),
        answer_correctness=round(sum(hits) / len(hits) if hits else 1.0, 4),
        latency_ms=round(latency.get("total_ms", 0.0), 2),
        retrieval_ms=round(latency.get("retrieval_ms", 0.0), 2),
        generation_ms=round(latency.get("generation_ms", 0.0), 2),
        context_chars=len(context),
        retrieved_docs=list(ranked_docs),
        relevant_docs=list(relevant_docs),
        missed_keypoints=missed,
        answer=answer,
        truncated=truncated,
    )


def failed_score(
    *,
    question_id: str,
    question: str,
    pipeline: str,
    hops: int,
    difficulty: str,
    relevant_docs: Sequence[str],
    error: str,
) -> QuestionScore:
    """The record of a run that produced no result."""
    return QuestionScore(
        question_id=question_id,
        question=question,
        pipeline=pipeline,
        hops=hops,
        difficulty=difficulty,
        precision=None,
        recall=None,
        f1=None,
        mrr=None,
        context_coverage=None,
        answer_correctness=None,
        latency_ms=None,
        retrieval_ms=None,
        generation_ms=None,
        relevant_docs=list(relevant_docs),
        error=error,
    )


# ----------------------------------------------------------------------
_AGGREGATED_FIELDS = (
    "precision",
    "recall",
    "f1",
    "mrr",
    "context_coverage",
    "answer_correctness",
    "latency_ms",
    "retrieval_ms",
    "generation_ms",
    "context_chars",
)


def excluded_questions(
    question_ids: Sequence[str],
    scores_by_pipeline: Mapping[str, Sequence[QuestionScore]],
) -> Dict[str, List[str]]:
    """Questions that cannot be compared, mapped to the pipelines lacking a result.

    A pipeline has no result for a question when that run errored or is absent.
    """
    usable = {
        pipeline: {s.question_id for s in scores if not s.error}
        for pipeline, scores in scores_by_pipeline.items()
    }
    excluded: Dict[str, List[str]] = {}
    for question_id in question_ids:
        lacking = [name for name, ids in usable.items() if question_id not in ids]
        if lacking:
            excluded[question_id] = lacking
    return excluded


def aggregate(
    scores: Sequence[QuestionScore], exclude: Collection[str] = ()
) -> Dict[str, Optional[float]]:
    """Mean of each metric across the scores that can be compared.

    A score is left out when it errored (e.g. the LLM gateway was unreachable),
    rather than counted as zero, and when its question is listed in ``exclude``.
    A comparison passes the questions *either* pipeline failed on, so that both
    sides are averaged over the same set.

    Counts returned with the means: ``questions`` averaged, ``errored`` (failures
    among these scores) and ``excluded`` (all scores left out). With nothing to
    average, every mean is ``None`` and ``questions`` is 0.
    """
    scored = [s for s in scores if not s.error and s.question_id not in exclude]
    counts = {
        "questions": len(scored),
        "errored": sum(1 for s in scores if s.error),
        "excluded": len(scores) - len(scored),
    }

    summary: Dict[str, Optional[float]] = {}
    for field_name in _AGGREGATED_FIELDS:
        values = [getattr(score, field_name) for score in scored]
        values = [value for value in values if value is not None]
        summary[field_name] = round(sum(values) / len(values), 4) if values else None
    return summary | counts


def aggregate_by(
    scores: Sequence[QuestionScore], attribute: str, exclude: Collection[str] = ()
) -> Dict[str, Dict[str, Optional[float]]]:
    """Aggregate grouped by an attribute such as ``difficulty`` or ``hops``."""
    buckets: Dict[str, List[QuestionScore]] = {}
    for score in scores:
        key = str(getattr(score, attribute))
        buckets.setdefault(key, []).append(score)
    return {key: aggregate(group, exclude) for key, group in sorted(buckets.items())}
