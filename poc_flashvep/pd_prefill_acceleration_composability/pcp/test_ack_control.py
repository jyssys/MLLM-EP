"""CPU checks for the exact vLLM 0.32 connector control."""
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

try:
    if version("vllm").partition("+")[0] != "0.32.0":
        raise unittest.SkipTest("vLLM 0.32.0 is required for this connector test")
except PackageNotFoundError as exc:
    raise unittest.SkipTest("vLLM 0.32.0 is required for this connector test") from exc

from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlPullConnector
from vllm.v1.outputs import KVConnectorOutput

from .nixl_ack_control import NixlConnector


class AckControlTests(unittest.TestCase):
    def test_only_serving_rank_can_complete(self):
        connector = object.__new__(NixlConnector)
        connector.kv_transfer_config = Record(kv_role="kv_producer")
        connector.connector_worker = Record(
            pcp_rank=1, pcp_dcp_sharded=False,
            get_transfer_results=lambda: KVConnectorTransferResults(finished_sending={"r"}),
        )
        self.assertFalse(connector.get_transfer_results(set()).finished_sending)
        aggregate = KVOutputAggregator.from_connector(connector, world_size=2)

        def output(done=None):
            return Record(kv_connector_output=KVConnectorOutput(finished_sending=done))

        self.assertFalse(aggregate.aggregate([output(), output()]).kv_connector_output.finished_sending)
        connector.connector_worker.pcp_rank = 0
        actual = connector.get_transfer_results(set()).finished_sending
        self.assertEqual(aggregate.aggregate([output(actual), output()]).kv_connector_output.finished_sending, {"r"})

    def test_audit_checks_new_block_assignment_before_release(self):
        connector = object.__new__(NixlConnector)
        connector._audit = True
        connector._held, connector._block_owner = {}, {}
        hold = Record(request_id="exporter")
        connector._audit_hold(hold, ([7, 8],), (True, {}))
        work = Record(scheduled_new_reqs=[Record(req_id="other", block_ids=([7],))],
                      scheduled_cached_reqs=Record(req_ids=[], new_block_ids=[]))
        with self.assertRaisesRegex(RuntimeError, "reused.*pending"):
            connector.build_connector_meta(work)
        with patch.object(NixlPullConnector, "update_connector_output"):
            connector.update_connector_output(KVConnectorOutput(finished_sending={"exporter"}))
        self.assertFalse(connector._held)
        self.assertFalse(connector._block_owner)
        with patch.object(NixlPullConnector, "build_connector_meta", return_value="built"):
            self.assertEqual(connector.build_connector_meta(work), "built")


if __name__ == "__main__":
    unittest.main()
