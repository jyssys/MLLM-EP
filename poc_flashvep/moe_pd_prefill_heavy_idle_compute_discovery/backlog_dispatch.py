"""Credit-controlled native prefill and exclusive D assistance for a single PD pair."""

import asyncio
from collections import deque
from dataclasses import dataclass, field
from time import monotonic


@dataclass(eq=False)
class Dispatch:
    prompt_tokens: int
    _owner: 'BacklogDispatch' = field(repr=False)
    _waiter: asyncio.Future = field(repr=False)
    _stage: str = 'waiting_p'
    queued_at: float = field(default_factory=monotonic)
    dispatch_at: float | None = None
    native_ready_at: float | None = None
    native_enter_at: float | None = None
    helper: bool = False
    p_active_on_dispatch: int | None = None
    p_waiting_on_dispatch: int | None = None

    def receipt(self):
        return {
            'dispatch_queued_at': self.queued_at,
            'dispatch_at': self.dispatch_at,
            'dispatch_wait_ms': (1000 * (self.dispatch_at - self.queued_at)
                                 if self.dispatch_at is not None else None),
            'gate_reason': 'stolen_to_idle_d' if self.helper else 'p_credit',
            'dispatch_p_active': self.p_active_on_dispatch,
            'dispatch_p_waiting': self.p_waiting_on_dispatch,
            'native_ready_at': self.native_ready_at,
            'native_admission_wait_ms': (1000 * (self.native_enter_at - self.native_ready_at)
                                         if self.native_enter_at is not None else None),
        }


class BacklogDispatch:
    """Steal only unissued FIFO work after preserving P's dispatch credits.

    Helpers hold D through their complete streams. Native-ready requests enter
    D in readiness order after the protected helper retires. An uncertain D
    teardown disables new dispatches until this broker is replaced. All
    transitions belong to one loop.
    """

    def __init__(self, prefill_credits, helper_backlog, native_limit, max_helper_tokens):
        if prefill_credits < 1 or helper_backlog < 0 or native_limit < 0 or max_helper_tokens < 1:
            raise ValueError('Expected positive P credits and helper token cap, with nonnegative queue limits')
        self.prefill_credits = prefill_credits
        self.helper_backlog = helper_backlog
        self.native_limit = native_limit
        self.max_helper_tokens = max_helper_tokens
        self._pending_p = deque()
        self._pending_d = deque()
        self._active_p = 0
        self._active_d = 0
        self._helper_active = False
        self.d_unavailable = False

    @property
    def has_d_obligation(self):
        return bool(self._helper_active or self._active_d or self._pending_d)

    async def enter(self, prompt_tokens):
        self._require_available()
        if prompt_tokens < 1:
            raise ValueError('The prompt must contain at least one token')
        route = Dispatch(prompt_tokens, self, asyncio.get_running_loop().create_future())
        self._pending_p.append(route)
        self._dispatch()
        try:
            await route._waiter
            self._require_available()
        except (asyncio.CancelledError, RuntimeError):
            self.leave(route)
            raise
        return route

    async def enter_native(self, route):
        self._require_owner(route)
        if self.d_unavailable:
            self.leave(route)
            self._require_available()
        if route._stage != 'prefill':
            raise ValueError('A native D reservation requires a completed P dispatch')
        route._waiter = asyncio.get_running_loop().create_future()
        route._stage = 'waiting_d'
        route.native_ready_at = monotonic()
        self._pending_d.append(route)
        self._active_p -= 1
        self._dispatch()
        try:
            await route._waiter
            self._require_available()
        except (asyncio.CancelledError, RuntimeError):
            self.leave(route)
            raise

    def leave(self, route, d_uncertain=False):
        self._require_owner(route)
        stage = route._stage
        if stage == 'finished':
            return
        if d_uncertain:
            if stage not in ('native', 'helper'):
                raise ValueError('Only a reserved D request can mark D unavailable')
            self.d_unavailable = True
        if stage == 'waiting_p':
            self._pending_p.remove(route)
        elif stage == 'waiting_d':
            self._pending_d.remove(route)
        elif stage == 'prefill':
            self._active_p -= 1
        elif stage == 'native':
            self._active_d -= 1
        elif stage == 'helper':
            self._helper_active = False
        route._stage = 'finished'
        if not route._waiter.done():
            route._waiter.cancel()
        self._dispatch()

    def _require_owner(self, route):
        if route._owner is not self:
            raise ValueError('Dispatch belongs to another PD broker')

    def _require_available(self):
        if self.d_unavailable:
            raise RuntimeError('Decode dispatch unavailable because D request retirement could not be confirmed')

    @staticmethod
    def _reject_waiters(queue):
        while queue:
            route = queue.popleft()
            route._stage = 'finished'
            if not route._waiter.done():
                # Let the waiter raise in its own task. Futures abandoned by
                # cancellation never retain a detached exception.
                route._waiter.set_result(None)

    @staticmethod
    def _drop_cancelled(queue):
        # Cancellation can mark a future before its coroutine resumes cleanup.
        # Drop all stale entries before using queue length as the assist trigger.
        for _ in range(len(queue)):
            route = queue.popleft()
            if route._waiter.cancelled():
                route._stage = 'finished'
            else:
                queue.append(route)

    def _dispatch(self):
        if self.d_unavailable:
            self._reject_waiters(self._pending_d)
            self._reject_waiters(self._pending_p)
            return
        self._drop_cancelled(self._pending_d)
        self._drop_cancelled(self._pending_p)
        if not self._helper_active:
            while self._pending_d and (not self.native_limit or self._active_d < self.native_limit):
                route = self._pending_d.popleft()
                route._stage = 'native'
                route.native_enter_at = monotonic()
                self._active_d += 1
                route._waiter.set_result(None)

        while self._pending_p and self._active_p < self.prefill_credits:
            self._grant_prompt(helper=False)
        if (self.helper_backlog and len(self._pending_p) >= self.helper_backlog
                and not (self._active_d or self._pending_d or self._helper_active)
                and self._pending_p[0].prompt_tokens <= self.max_helper_tokens):
            self._grant_prompt(helper=True)

    def _grant_prompt(self, helper):
        route = self._pending_p.popleft()
        route.helper = helper
        route._stage = 'helper' if helper else 'prefill'
        route.dispatch_at = monotonic()
        route.p_active_on_dispatch = self._active_p
        route.p_waiting_on_dispatch = len(self._pending_p) + 1
        if helper:
            self._helper_active = True
        else:
            self._active_p += 1
        route._waiter.set_result(None)
