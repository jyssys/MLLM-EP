from argparse import Namespace
import asyncio
import json
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer

from .benchmark import completion_body, request_metrics, run, summarize, validate_manifest


class MeasurementTest(unittest.TestCase):
    def test_tail_counts_failures_and_first_gap(self):
        good = dict(scheduled=0, sent=.001, emitter_send=.05, token_times=[.1, .1, .12],
                    done=.13, status="OK", input_tokens=128, output_ids=[1, 2, 3])
        bad = dict(scheduled=.3, sent=.301, emitter_send=.301, token_times=[],
                   done=.35, status="FAILED", input_tokens=128, output_ids=[])
        res = request_metrics(good)
        self.assertAlmostEqual(res["ttft_ms"], 100)
        self.assertAlmostEqual(res["ttft_send_ms"], 99)
        self.assertAlmostEqual(res["tpot_ms"], 10)
        self.assertEqual(res["first_second_ms"], 0)
        self.assertEqual(res["zero_gap_count"], 1)
        self.assertEqual(summarize([good, bad], 0)["decode_attainment"], 0.5)
        self.assertAlmostEqual(summarize([good, bad], 0)["joint_output_tok_s"], 3 / .35)

    def test_request_limits_and_salt(self):
        row = {"id": "a", "at_s": 0, "prompt": [3, 3], "output_tokens": 16, "cache_salt": "a"}
        self.assertEqual(completion_body("test", row)["cache_salt"], "a")
        validate_manifest({"rows": [row]})
        with self.assertRaises(ValueError):
            validate_manifest({"rows": [{**row, "output_tokens": 1}]})
        with self.assertRaises(ValueError):
            validate_manifest({"rows": [row, row]})


class WireTest(unittest.IsolatedAsyncioTestCase):
    async def test_prefill_sample_is_not_exposed(self):
        received = []

        async def p_handler(req):
            payload = await req.json()
            received.append(payload)
            return web.json_response({
                "choices": [{"token_ids": [99]}], "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                "kv_transfer_params": {"do_remote_prefill": True, "remote_block_ids": [[1, 2], [3]]},
            })

        async def d_handler(req):
            payload = await req.json()
            received.append(payload)
            response = web.StreamResponse(headers={"content-type": "text/event-stream"})
            await response.prepare(req)
            for event in [
                {"choices": [{"token_ids": list(range(8))}]},
                {"choices": [{"token_ids": list(range(8, 16)), "finish_reason": "length"}]},
                {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 16}},
            ]:
                await response.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                await asyncio.sleep(.001)
            await response.write(b"data: [DONE]\n\n")
            return response

        async def metrics(_):
            return web.Response(text="vllm:external_prefix_cache_hits_total 4\n")

        p, d = web.Application(), web.Application()
        for app, handler in ((p, p_handler), (d, d_handler)):
            app.router.add_post("/v1/completions", handler)
            app.router.add_get("/metrics", metrics)
        async with TestServer(p) as first, TestServer(d) as second:
            config = Namespace(prefill=[str(first.make_url("/")).rstrip("/")],
                               decode=[str(second.make_url("/")).rstrip("/")], agg=[], model="test", timeout=5)
            record = await run(config, {"rows": [{"id": "w1", "prompt": [2, 3, 4, 5], "at_s": 0, "output_tokens": 16}]})
        one = record["rows"][0]
        self.assertEqual(one["status"], "OK")
        self.assertEqual(received[0]["max_tokens"], 1)
        self.assertEqual(received[1]["kv_transfer_params"]["remote_block_ids"], [[1, 2], [3]])
        self.assertEqual(one["output_ids"], list(range(16)))
        self.assertEqual(one["handoff"]["groups"], [2, 1])
        self.assertTrue(record["summary"]["joint_attainment"])
        self.assertEqual(record["summary"]["zero_gap_count"], 14)


if __name__ == "__main__":
    unittest.main()
