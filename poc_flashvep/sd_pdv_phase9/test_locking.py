"""Check contract validation before a held-out worker starts."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from ..sd_pdv_phase7.common import digest, write
from .locking import arm_command, seal
from .policy import Config
from .serve import check_locked_arm


class LockTest(TestCase):
    def test_launcher_only_accepts_sealed_execution(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            bank, lock = root/"w6.confirm.json", root/"lock.json"
            write(bank, {"rows": [{}, {}, {}, {}]})
            cfg = Config(mode="sass",prefill=2048)
            plan = dict(name="test_smoke",scenario="synthetic",tag="test S6",gpus="0,1",
                        method="dflash",k=15,layouts="agg",workloads="w6:1.2",
                        seed=1010,arrival="bursty",n=3,warm=1,split="confirm",
                        bank=str(bank),bank_sha256=digest(bank),static_global=8192,
                        policy_config=asdict(cfg),native_options=["--port","43110"])
            content = seal(root,[plan],None)
            write(lock,content)
            arm=content["arms"][plan["name"]]
            command=arm_command(lock,arm)
            self.assertEqual(command["args"][:len(arm["native_arguments"])-4],
                             arm["native_arguments"][4:])
            args, sources = arm["native_arguments"], content["scheduler_source_sha256"]
            flags=SimpleNamespace(p9_lock=lock,p9_lock_digest=digest(lock),p9_sample=0,
                p9_cuda_sample=0,p9_verify_cap=0,p9_producer=False,p9_decision_tag=plan["tag"])
            self.assertEqual(check_locked_arm(args,flags,cfg,sources),digest(lock))
            altered=list(args)
            altered[altered.index("--warm")+1]="2"
            with self.assertRaisesRegex(ValueError,"execution options"):
                check_locked_arm(altered,flags,cfg,sources)
            with self.assertRaisesRegex(ValueError,"scheduler source"):
                check_locked_arm(args,flags,cfg,sources | {"policy.py":"different"})
            flags.p9_decision_tag="changed"
            with self.assertRaisesRegex(ValueError,"scheduler configuration"):
                check_locked_arm(args,flags,cfg,sources)
