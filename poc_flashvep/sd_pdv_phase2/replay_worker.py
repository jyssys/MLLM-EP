"""Replay an already valid Native P, D, or speculative V forward call."""

from functools import wraps
import json
import os
from pathlib import Path
from time import monotonic, sleep

import torch
from vllm.v1.worker.gpu_worker import Worker as NativeWorker

from ..sd_pdv_motivation_discovery.stages import batch_shape


def write(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream)


def wait(path, deadline):
    while monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                pass
        sleep(.01)
    raise TimeoutError(f"Missing controller message: {path}")


class Worker(NativeWorker):
    def initialize_from_config(self, config):
        super().initialize_from_config(config)
        self.root = Path(os.environ["SD2_REPLAY_ROOT"])
        self.role = os.environ["SD2_REPLAY_ROLE"]
        self.shape = None
        self.batch = None
        self.triggered = False
        runner = self.model_runner
        gather = runner.gather_batch_req_state
        prep = runner.prepare_inputs
        forward = runner.model.forward
        propose = runner.speculator.propose

        @wraps(gather)
        def collect(scheduler, dummy):
            batch, tokens = gather(scheduler, dummy)
            self.shape = (batch_shape(batch, scheduler)
                          if batch is not None and not dummy and not self.triggered
                          and (self.root/"armed").exists() else None)
            return batch, tokens

        @wraps(prep)
        def capture_inputs(*args, **kwargs):
            out = prep(*args, **kwargs)
            if self.shape is not None:
                self.batch = out
            return out

        @wraps(forward)
        def target(*args, **kwargs):
            if self.role in ("P", "V", "MIX") and self.matches(self.role):
                batch = self.batch

                def evaluate():
                    logits_input = forward(*args, **kwargs)
                    if isinstance(logits_input,tuple):
                        logits_input=logits_input[0]
                    if self.role in ("V","MIX"):
                        sample, _, _ = runner.sample(logits_input, batch, None)
                        return sample.sampled_token_ids
                    return logits_input[-1, :32]

                self.replay(evaluate)
            return forward(*args, **kwargs)

        @wraps(propose)
        def draft(*args, **kwargs):
            if self.role == "D" and self.matches("V"):
                self.replay(lambda: propose(*args, **kwargs))
            return propose(*args, **kwargs)

        runner.gather_batch_req_state = collect
        runner.prepare_inputs = capture_inputs
        runner.model.forward = target
        runner.speculator.propose = draft

    def matches(self, stage):
        if self.triggered or self.shape is None or self.batch is None:
            return False
        p, v, _ar = self.shape["counts"]
        if stage == "MIX":
            return p > 0 and v > 0
        return self.shape["stage"] == stage and len(self.shape["req"]) == 1 and (
            stage != "V" or self.shape["proposals"] == self.model_runner.num_speculative_steps
        )

    def replay(self, evaluate):
        self.triggered = True
        batch = self.batch
        # Keep the real request paused while each replay overwrites the same slots.
        # The native forward and sampler use the same inputs for each trial.
        reference = evaluate().detach().cpu().tolist()
        for _ in range(3):
            evaluate()
        torch.cuda.synchronize()
        write(self.root/f"{self.role}.ready.json",
              dict(shape=self.shape, seq_lens=batch.seq_lens[:batch.num_reqs].cpu().tolist(),
                   reference=reference, pid=os.getpid(), device=torch.cuda.current_device()))
        plan = wait(self.root/"phases.json", monotonic()+120)
        measurements = {}
        for index, (name, active) in enumerate(plan):
            message = wait(self.root/f"{index}.go.json", monotonic()+120)
            start, finish = message["start"], message["finish"]
            record_after = message.get("record_after",start)
            log = []
            if self.role in active:
                sleep(max(0., start-monotonic()))
                first = torch.cuda.Event(enable_timing=True)
                last = torch.cuda.Event(enable_timing=True)
                while monotonic() < finish:
                    host_start = monotonic()
                    first.record()
                    evaluate()
                    last.record()
                    last.synchronize()
                    host_finish = monotonic()
                    if host_start >= record_after and host_finish <= finish:
                        log.append([host_start, host_finish, first.elapsed_time(last)])
            measurements[name] = log
            write(self.root/f"{index}.{self.role}.done.json", dict(n=len(log)))
        final = evaluate().detach().cpu().tolist()
        write(self.root/f"{self.role}.result.json",
              dict(shape=self.shape, exact_replay=final == reference, measurements=measurements))
