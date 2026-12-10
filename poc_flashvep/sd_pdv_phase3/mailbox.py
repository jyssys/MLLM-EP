"""In-process handoff between one Target scheduler and its Draft stream."""

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Job:
    ids: tuple[str, ...]
    width: int
    event: Any
    result: Any
    indices: Any
    keepalive: tuple
    live: set = field(init=False)

    def __post_init__(self):
        self.live = set(self.ids)


class Mailbox:
    def __init__(self, limit):
        if limit < 1:
            raise ValueError("The pipeline needs at least one Draft batch slot")
        self.limit = limit
        self.pending = {}
        self.jobs = deque()
        self.submitted = self.published = self.cancelled = self.high_water = 0

    def push(self, job):
        if len(self.jobs) >= self.limit:
            raise RuntimeError("Draft pipeline exceeded its outstanding batch limit")
        if len(job.live) != len(job.ids) or self.pending.keys() & job.live:
            raise RuntimeError("The same request cannot have two outstanding Draft rounds")
        self.jobs.append(job)
        self.pending.update((rid, job) for rid in job.ids)
        self.submitted += 1
        self.high_water = max(self.high_water, len(self.jobs))

    def detach(self, rid):
        job = self.pending.pop(rid, None)
        if job is not None:
            job.live.remove(rid)
            self.cancelled += 1
        return job

    def ready(self):
        # One FIFO Draft stream. Never wait on the device in the scheduling loop.
        while self.jobs and self.jobs[0].event.query():
            job = self.jobs.popleft()
            for rid in job.live:
                if self.pending.pop(rid) is not job:
                    raise RuntimeError("Unexpected Draft state version")
            self.published += bool(job.live)
            yield job
