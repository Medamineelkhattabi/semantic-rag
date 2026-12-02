"""Benchmark runs: one at a time, with progress, cancellation and retry.

A full benchmark makes two model calls per question and can outlast an HTTP
request, so the interface starts a job and polls it. Jobs live in memory and are
lost when the backend stops.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional

from .dataset.benchmark import select_questions
from .evaluation.metrics import QuestionScore
from .evaluation.runner import PIPELINES
from .service import Engine, describe_error

logger = logging.getLogger("rag_lab.jobs")

HISTORY = 20

#: Run settings that must match for earlier results to be reused by a retry.
_COMPARABLE = (
    "engineBuiltAt", "llmModel", "extractionModel", "embeddingModel",
    "temperature", "maxTokens", "chunkSize", "chunkOverlap", "topK",
    "graphMaxHops", "graphMaxSeeds", "entityLinkThreshold",
)


class JobConflict(RuntimeError):
    """The request cannot start in the current state."""


class JobNotFound(LookupError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class BenchmarkJob:
    question_ids: List[str]
    retry_of: Optional[str] = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "running"  # running | completed | cancelled | failed
    done: int = 0
    total: int = 0
    current: str = ""
    created_at: str = field(default_factory=_now)
    finished_at: str = ""
    error: str = ""
    result: Optional[Dict[str, Any]] = None
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)

    def summary(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "questionIds": self.question_ids,
            "retryOf": self.retry_of,
            "progress": {
                "done": self.done,
                "total": self.total,
                "current": self.current,
            },
            "cancelRequested": self.cancel_requested.is_set(),
            "createdAt": self.created_at,
            "finishedAt": self.finished_at,
            "error": self.error,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {**self.summary(), "result": self.result}


class BenchmarkJobs:
    def __init__(self, engine: Callable[[], Engine]) -> None:
        self._engine = engine
        self._jobs: "OrderedDict[str, BenchmarkJob]" = OrderedDict()
        self._lock = threading.Lock()
        self._busy = threading.Lock()  # held while any benchmark runs

    # ------------------------------------------------------------------
    def _claim(self) -> None:
        if not self._busy.acquire(blocking=False):
            raise JobConflict(
                "A benchmark is already running. Wait for it to finish or cancel it."
            )

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Hold the single benchmark slot for the duration of the block."""
        self._claim()
        try:
            yield
        finally:
            self._busy.release()

    # ------------------------------------------------------------------
    def get(self, job_id: str) -> BenchmarkJob:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFound(f"No benchmark job {job_id!r}. It may predate a restart.")
        return job

    def list(self) -> List[BenchmarkJob]:
        """Newest first."""
        with self._lock:
            return list(reversed(self._jobs.values()))

    def cancel(self, job_id: str) -> BenchmarkJob:
        job = self.get(job_id)
        if job.status == "running":
            job.cancel_requested.set()
        return job

    def cancel_all(self) -> None:
        for job in self.list():
            job.cancel_requested.set()

    def start(self, question_ids: Optional[List[str]] = None) -> BenchmarkJob:
        questions = select_questions(question_ids)  # raises before anything starts
        self._claim()
        return self._launch(BenchmarkJob([q.id for q in questions]), previous={})

    def retry(self, job_id: str) -> BenchmarkJob:
        """Run only the failed runs of a finished job again.

        Successful results are reused, which is only valid while the engine and
        the settings are the ones that produced them.
        """
        job = self.get(job_id)
        if job.status == "running" or job.result is None:
            raise JobConflict("Only a finished benchmark with results can be retried.")

        previous = {}
        failed = 0
        for row in job.result["questions"]:
            for name in PIPELINES:
                score = QuestionScore(**row[name])
                if score.error:
                    failed += 1
                else:
                    previous[(row["id"], name)] = score
        if not failed:
            raise JobConflict(
                "Nothing to retry: every run in this benchmark succeeded."
            )

        engine = self._engine()
        before = job.result["meta"].get("run", {})
        now = engine.describe_run(engine.semantic)
        changed = [key for key in _COMPARABLE if before.get(key) != now.get(key)]
        if not engine.ready or changed:
            raise JobConflict(
                "The engine was rebuilt or the settings changed since this run "
                f"({', '.join(changed) or 'engine not ready'}). Start a new benchmark."
            )

        self._claim()
        return self._launch(
            BenchmarkJob(list(job.question_ids), retry_of=job.id), previous=previous
        )

    # ------------------------------------------------------------------
    def _launch(self, job: BenchmarkJob, previous: Dict) -> BenchmarkJob:
        """Start the worker. The caller holds the benchmark slot."""
        job.total = len(job.question_ids) * len(PIPELINES)
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > HISTORY:
                self._jobs.popitem(last=False)
        try:
            threading.Thread(
                target=self._work, args=(job, previous), daemon=True
            ).start()
        except BaseException:
            self._busy.release()
            raise
        return job

    def _work(self, job: BenchmarkJob, previous: Dict) -> None:
        def progress(done: int, total: int, current: str) -> None:
            job.done, job.total, job.current = done, total, current

        try:
            job.current = "waiting for the engine"
            result = self._engine().run_benchmark(
                job.question_ids,
                previous=previous,
                on_progress=progress,
                should_cancel=job.cancel_requested.is_set,
            )
            result["meta"]["retryOf"] = job.retry_of
            job.result = result
            job.status = "cancelled" if result["meta"]["cancelled"] else "completed"
        except Exception as exc:
            job.error = describe_error(exc)
            job.status = "failed"
            logger.error("Benchmark %s failed: %s", job.id, job.error)
        finally:
            job.current = ""
            job.finished_at = _now()
            self._busy.release()
            job.finished.set()
