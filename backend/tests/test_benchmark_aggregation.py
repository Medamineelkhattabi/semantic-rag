"""Both sides of a comparison are averaged over the same questions.

Dropping failed questions separately for each pipeline compares means taken over
different question sets, so one outage could flatter either side.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.dataset.benchmark import BENCHMARK_BY_ID
from app.evaluation.runner import BenchmarkRunner

# One question for each of 1, 2, 3 and 4 hops.
IDS = ["Q01", "Q06", "Q09", "Q10"]
QUESTIONS = [BENCHMARK_BY_ID[i] for i in IDS]
ID_BY_TEXT = {q.question: q.id for q in QUESTIONS}
SIDES = ("basic", "semantic")


class ScriptedPipeline:
    """Fails on chosen questions and answers others perfectly or not at all."""

    def __init__(self, fails=(), correct=(), latency=None) -> None:
        self.fails, self.correct = set(fails), set(correct)
        self.latency = latency or {}

    def answer(self, question):
        question_id = ID_BY_TEXT[question]
        if question_id in self.fails:
            raise RuntimeError(f"{question_id} failed")
        keypoints = BENCHMARK_BY_ID[question_id].keypoints
        text = " ".join(f[0] for f in keypoints) if question_id in self.correct else ""
        return SimpleNamespace(
            chunks=[],
            facts=[],
            passages=[],
            context="",
            answer=text,
            latency={"total_ms": self.latency.get(question_id, 0.0)},
        )


def run(basic: ScriptedPipeline, semantic: ScriptedPipeline):
    return BenchmarkRunner(basic, semantic).run(QUESTIONS)


@pytest.fixture
def one_failure_each():
    # Per-side averaging would give Basic 2/3 here; the shared set gives 1/2.
    return run(
        ScriptedPipeline(
            fails=["Q06"],
            correct=["Q01", "Q09"],
            latency={"Q01": 100.0, "Q09": 5000.0, "Q10": 300.0},
        ),
        ScriptedPipeline(fails=["Q09"], correct=["Q06", "Q10"]),
    )


# ----------------------------------------------------------------------
def test_both_summaries_cover_the_same_questions(one_failure_each):
    summary = one_failure_each["summary"]

    for side in SIDES:
        assert summary[side]["questions"] == 2
        assert summary[side]["errored"] == 1
        assert summary[side]["excluded"] == 2
        assert summary[side]["answer_correctness"] == 0.5
    assert summary["basic"]["latency_ms"] == 200.0  # Q01 and Q10 only


def test_excluded_questions_are_listed_with_the_side_that_failed(one_failure_each):
    meta = one_failure_each["meta"]

    assert meta["questionCount"] == 4
    assert meta["comparedQuestionIds"] == ["Q01", "Q10"]
    assert meta["excluded"] == [
        {"id": "Q06", "failed": ["basic"]},
        {"id": "Q09", "failed": ["semantic"]},
    ]
    assert len(meta["errors"]) == 2


def test_every_question_is_still_reported(one_failure_each):
    rows = {row["id"]: row for row in one_failure_each["questions"]}

    assert list(rows) == IDS
    assert "Q06 failed" in rows["Q06"]["basic"]["error"]
    assert rows["Q06"]["semantic"]["error"] == ""
    assert rows["Q06"]["semantic"]["answer_correctness"] == 1.0


@pytest.mark.parametrize("grouping", ["byHops", "byDifficulty"])
def test_groups_use_the_same_shared_set(one_failure_each, grouping):
    groups = one_failure_each[grouping]

    assert set(groups["basic"]) == set(groups["semantic"])
    for key in groups["basic"]:
        basic, semantic = groups["basic"][key], groups["semantic"][key]
        assert basic["questions"] == semantic["questions"]
        assert basic["excluded"] == semantic["excluded"]


def test_group_with_nothing_to_compare_says_so(one_failure_each):
    basic = one_failure_each["byHops"]["basic"]["2"]
    semantic = one_failure_each["byHops"]["semantic"]["2"]

    assert (basic["questions"], basic["errored"], basic["excluded"]) == (0, 1, 1)
    counts = (semantic["questions"], semantic["errored"], semantic["excluded"])
    assert counts == (0, 0, 1)


def test_one_side_failing_everywhere_leaves_nothing_to_compare():
    result = run(ScriptedPipeline(fails=IDS), ScriptedPipeline(correct=IDS))

    assert result["meta"]["comparedQuestionIds"] == []
    for side in SIDES:
        assert result["summary"][side]["questions"] == 0
        assert result["summary"][side]["excluded"] == 4
    assert result["summary"]["semantic"]["errored"] == 0


def test_clean_run_excludes_nothing():
    result = run(ScriptedPipeline(correct=IDS), ScriptedPipeline())

    assert result["meta"]["comparedQuestionIds"] == IDS
    assert result["meta"]["excluded"] == []
    assert result["summary"]["basic"]["answer_correctness"] == 1.0
    assert result["summary"]["semantic"]["answer_correctness"] == 0.0
    assert result["summary"]["basic"]["excluded"] == 0


def test_a_result_that_is_absent_counts_like_a_failure():
    from app.evaluation.metrics import excluded_questions

    present = SimpleNamespace(question_id="Q01", error="")
    failed = SimpleNamespace(question_id="Q06", error="boom")

    excluded = excluded_questions(
        ["Q01", "Q06"], {"basic": [present], "semantic": [present, failed]}
    )

    assert excluded == {"Q06": ["basic", "semantic"]}
