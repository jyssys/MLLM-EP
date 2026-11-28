"""Causal gateway admission for an exclusive D-local assist."""

import asyncio


class IdleGate:
    def __init__(self, backlog, native_limit, max_helper_tokens):
        self.backlog = backlog
        self.native_limit = native_limit
        self.max_helper_tokens = max_helper_tokens
        self.helper = False
        self.native_active = 0
        self.native_waiters = 0
        self.changed = asyncio.Event()

    def route(self, prefill_outstanding, prompt_tokens):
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
        self.native_waiters += 1
        try:
            while self.helper or (self.native_limit and self.native_active >= self.native_limit):
                self.changed.clear()
                await self.changed.wait()
            self.native_active += 1
        finally:
            self.native_waiters -= 1

    def leave(self, helper):
        if helper:
            self.helper = False
        else:
            self.native_active -= 1
        self.changed.set()
