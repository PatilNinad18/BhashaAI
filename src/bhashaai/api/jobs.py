"""Bounded in-memory job scheduler and sequential model routing."""

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import monotonic
from uuid import uuid4

from .errors import ApiProblem, MESSAGES
from .frozen import EXPERIMENTAL_NOTICE
from .schemas import ErrorDetail, ExecutionStage, JobState, JobView, StageResult

logger = logging.getLogger("uvicorn.error")

TERMINAL = {JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED}


def _now():
    return datetime.now(timezone.utc)


@dataclass
class Job:
    view: JobView
    stage_started: float = field(default_factory=monotonic)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    finished_monotonic: float | None = None
    stop_reason: str | None = None

    def progress(self, engine, name):
        now = monotonic()
        if self.view.stages and self.view.stages[-1].elapsed_seconds is None:
            previous = self.view.stages[-1]
            previous.elapsed_seconds = round(now - self.stage_started, 6)
            logger.info("job=%s engine=%s stage=%s elapsed_s=%.3f", self.view.job_id,
                        previous.engine or "queue", previous.name, previous.elapsed_seconds)
        if name:
            self.view.stages.append(ExecutionStage(engine=engine, name=name))
            self.stage_started = now
            logger.info("job=%s engine=%s stage=%s started", self.view.job_id, engine or "queue", name)


class JobManager:
    def __init__(self, settings, workers):
        self.settings = settings
        self.workers = workers
        self.jobs: dict[str, Job] = {}
        self.pending = deque()
        self.wake = asyncio.Event()
        self.dispatcher: asyncio.Task | None = None
        self.cleanup_task: asyncio.Task | None = None
        self.active: Job | None = None
        self.active_task: asyncio.Task | None = None
        self.closing = False

    async def start(self):
        if self.dispatcher is None:
            self.closing = False
            self.dispatcher = asyncio.create_task(self._dispatch())
            self.cleanup_task = asyncio.create_task(self._expire())

    async def _expire(self):
        while not self.closing:
            await asyncio.sleep(min(30, self.settings.retention_seconds))
            self._purge()

    def _purge(self, *, make_room=False):
        cutoff = monotonic() - self.settings.retention_seconds
        expired = [key for key, job in self.jobs.items()
                   if job.finished_monotonic is not None and job.finished_monotonic <= cutoff]
        for key in expired:
            del self.jobs[key]
        if make_room and len(self.jobs) >= self.settings.retained_jobs:
            terminal = [(job.finished_monotonic, key) for key, job in self.jobs.items() if job.finished_monotonic is not None]
            if terminal:
                del self.jobs[min(terminal)[1]]

    def submit(self, mode, request):
        if self.closing or self.dispatcher is None:
            raise ApiProblem("unavailable", 503)
        experimental = mode != "translate"
        if experimental and not (self.settings.experimental_enabled and request.experimental_opt_in):
            raise ApiProblem("experimental_disabled", 403)
        if len(self.pending) >= self.settings.queue_capacity:
            raise ApiProblem("queue_full", 429)
        self._purge(make_room=True)
        if len(self.jobs) >= self.settings.retained_jobs:
            raise ApiProblem("queue_full", 429)
        key = str(uuid4())
        view = JobView(job_id=key, state=JobState.QUEUED, mode=mode, source_en=request.source_en,
                       experimental=experimental, experimental_notice=EXPERIMENTAL_NOTICE if experimental else None,
                       created_at=_now())
        self.jobs[key] = Job(view)
        self.jobs[key].progress(None, "queue_wait")
        self.pending.append(key)
        self.wake.set()
        return view.model_copy(deep=True)

    def _find(self, key):
        self._purge()
        if key not in self.jobs:
            raise ApiProblem("job_not_found", 404)
        return self.jobs[key]

    def get(self, key):
        return self._find(key).view.model_copy(deep=True)

    def _finish(self, job, state, code=None):
        job.progress(None, None)
        job.view.state = state
        job.view.finished_at = _now()
        if code:
            job.view.error = ErrorDetail(code=code, message=MESSAGES[code])
        job.finished_monotonic = monotonic()
        logger.info("job=%s state=%s error=%s total_s=%.3f", job.view.job_id, state.value,
                    code or "none", sum(stage.elapsed_seconds for stage in job.view.stages))
        job.done.set()

    def _request_stop(self, job, reason):
        if job.stop_reason is None:
            job.stop_reason = reason
            if self.active is job and self.active_task is not None and not self.active_task.done():
                self.active_task.cancel()

    async def cancel(self, key):
        job = self._find(key)
        if job.view.state == JobState.QUEUED:
            self.pending.remove(key)
            self._finish(job, JobState.CANCELLED, "cancelled")
        elif job.view.state == JobState.RUNNING:
            self._request_stop(job, "cancelled")
            # A running job becomes terminal only after the worker process exits.
            await job.done.wait()
        return job.view.model_copy(deep=True)

    async def _execute(self, job):
        view = job.view
        translation = await self.workers.generate("indic", view.source_en, "translate", progress=job.progress)
        if not isinstance(translation, StageResult):
            raise ApiProblem("invalid_output")
        view.translation = translation
        self._log_generation(job, translation)
        if view.experimental:
            if translation.metrics.finish_reason != "eos" or "repetition" in translation.warnings:
                raise ApiProblem("translation_incomplete")
            transformed = await self.workers.generate("qwen", view.source_en, view.mode, translation.text,
                                                      progress=job.progress)
            if not isinstance(transformed, StageResult):
                raise ApiProblem("invalid_output")
            view.transformation = transformed
            self._log_generation(job, transformed)
            if transformed.metrics.finish_reason != "eos" or "repetition" in transformed.warnings:
                raise ApiProblem("transformation_incomplete")

    @staticmethod
    def _log_generation(job, result):
        metrics = result.metrics
        logger.info("job=%s model=%s input_tokens=%d output_tokens=%d generation_s=%.3f finish=%s",
                    job.view.job_id, result.model.model_id, metrics.input_tokens, metrics.output_tokens,
                    metrics.latency_seconds, metrics.finish_reason)

    async def _dispatch(self):
        while not self.closing:
            if not self.pending:
                self.wake.clear()
                await self.wake.wait()
                continue
            job = self.jobs[self.pending.popleft()]
            self.active = job
            job.view.state = JobState.RUNNING
            job.view.started_at = _now()
            job.progress(None, None)
            self.active_task = asyncio.create_task(self._execute(job))
            try:
                deadline = monotonic() + self.settings.job_timeout_seconds
                while not self.active_task.done():
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        self._request_stop(job, "timeout")
                        break
                    done, _ = await asyncio.wait({self.active_task}, timeout=min(5, remaining))
                    if not done and job.view.stages:
                        stage = job.view.stages[-1]
                        logger.info("job=%s engine=%s stage=%s active_s=%.1f", job.view.job_id,
                                    stage.engine, stage.name, monotonic() - job.stage_started)
                await self.active_task
                if job.stop_reason:
                    self._finish(job, JobState.CANCELLED if job.stop_reason == "cancelled" else JobState.FAILED, job.stop_reason)
                else:
                    self._finish(job, JobState.COMPLETED)
            except asyncio.CancelledError:
                reason = job.stop_reason or "cancelled"
                self._finish(job, JobState.CANCELLED if reason == "cancelled" else JobState.FAILED, reason)
            except ApiProblem as exc:
                reason = job.stop_reason or exc.code
                self._finish(job, JobState.CANCELLED if reason == "cancelled" else JobState.FAILED, reason)
            except Exception:
                reason = job.stop_reason or "worker_failure"
                self._finish(job, JobState.CANCELLED if reason == "cancelled" else JobState.FAILED, reason)
            finally:
                self.active_task = None
                self.active = None
                self._purge()

    async def close(self):
        self.closing = True
        while self.pending:
            job = self.jobs[self.pending.popleft()]
            self._finish(job, JobState.CANCELLED, "cancelled")
        if self.active is not None:
            self._request_stop(self.active, "cancelled")
        self.wake.set()
        if self.dispatcher is not None:
            await self.dispatcher
            self.dispatcher = None
        if self.cleanup_task is not None:
            self.cleanup_task.cancel()
            try:
                await self.cleanup_task
            except asyncio.CancelledError:
                pass
            self.cleanup_task = None
        if hasattr(self.workers, "close"):
            await self.workers.close()
        # All source text and results are transient, including terminal jobs.
        self.jobs.clear()

    def health(self):
        return {"status": "stopping" if self.closing else "ok", "queued": len(self.pending), "running": int(self.active is not None)}
