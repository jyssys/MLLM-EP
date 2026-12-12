"""Small probes at the installed scheduler entry point."""

from types import SimpleNamespace as NS
import unittest

from .policy import Config, Cost, RequestState
from .scheduler import PolicyMixin, _inject_schedule


def ready_decode(rid):
    return NS(request_id=rid, num_prompt_tokens=128, num_computed_tokens=130,
              num_tokens_with_spec=146, num_output_placeholders=0,
              next_decode_eligible_step=0, num_stale_output_tokens=0)


def setup(slot_cap):
    fake = object.__new__(PolicyMixin)
    fake.running = [ready_decode("g")]
    fake.waiting = [NS(request_id="p", num_prompt_tokens=1024, num_computed_tokens=0)]
    fake.kv_holding_waiting = []
    fake.current_step = 20
    fake.max_num_scheduled_tokens = 8192
    fake.max_num_active_reqs = slot_cap
    fake.num_waiting_for_streaming_input = 0
    fake.num_spec_tokens = 15
    fake.kv_cache_manager = NS(usage=.45)
    fake._p9_prompt_rows = {}
    fake._p9_hook = lambda *_: NS(num_scheduled_tokens={})
    fake._p9_config = Config(mode="separate")
    fake._p9_cost = Cost()
    fake._p9_no_prompt = 12
    fake._p9_state = {r:RequestState(1) for r in ("g","p")}
    return fake


class RuntimeTest(unittest.TestCase):
    def test_source_pin_and_hooks(self):
        self.assertEqual(_inject_schedule().__name__, "schedule")

    def test_separate_guard_cannot_block_decode_while_admission_is_full(self):
        fake = setup(1)
        fake.schedule()
        self.assertEqual(fake._p9_choice.reason, "generation-only-with-aging")

    def test_separate_guard_still_serves_a_prompt_when_a_slot_opens(self):
        fake = setup(2)
        fake.schedule()
        self.assertEqual(fake._p9_choice.reason, "prompt-only-guard")


if __name__ == "__main__":
    unittest.main()
