"""Causal gateway admission for an exclusive D-local assist."""

import asyncio
from collections import deque


class IdleGate:
    def __init__(self, backlog, native_limit, max_helper_tokens):
        self.backlog = backlog
        self.native_limit = native_limit
        self.max_helper_tokens = max_helper_tokens
        self.helper = False
        self.native_active = 0
        self.native_waiters = deque()
        self.failed = False
        self.changed = asyncio.Event()

    def route(self, prefill_outstanding, prompt_tokens):
        if self.failed:
            return False, "d_uncertain"
        if not self.backlog or prefill_outstanding < self.backlog:
            return False, "p_backlog"
        if prompt_tokens > self.max_helper_tokens:
            return False, "helper_size"
        if self.native_active or self.native_waiters:
            return False, "native_reserved"
        if self.helper:
            return False, "helper_active"
        self.helper = True
        return True, "exclusive_d"

    async def enter_native(self):
        ticket = object()
        self.native_waiters.append(ticket)
        try:
            while (self.helper or self.native_waiters[0] is not ticket
                   or (self.native_limit and self.native_active >= self.native_limit)):
                if self.failed:
                    raise RuntimeError("D completion is uncertain. The gateway stopped D admission.")
                self.changed.clear()
                await self.changed.wait()
            if self.failed:
                raise RuntimeError("D completion is uncertain. The gateway stopped D admission.")
            self.native_active += 1
        finally:
            self.native_waiters.remove(ticket)
            self.changed.set()

    def leave(self, helper, *, success):
        self.failed |= not success
        if helper:
            self.helper = False
        else:
            self.native_active -= 1
        self.changed.set()
