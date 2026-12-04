"""Compare first-use and steady CUDA quanta, then interrupt with real decode."""
import argparse
import json
import os
from pathlib import Path
from threading import Event, Thread

from ..pd_tts_salience_workload_reduction.serve import available, sha, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assert-warm-cap", type=float)
    a = p.parse_args()
    uuids = available(list(map(int, a.gpus.split(","))))
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
    import torch
    from .model import Dense, now
    from .cooperative import PackedSpanJob
    rows = json.loads(a.manifest.read_text())["rows"]
    older, later = rows[0]["prompt"], rows[1]["prompt"]
    p_gpu, d = Dense(a.model, "cuda:0"), Dense(a.model, "cuda:1")
    spans = [(128,256), (1024,1152)]
    evidence, resume, errors = [], [], []

    def quantum(stream, job, where, index):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begun = now()
        start.record()
        if job is None:
            job = PackedSpanJob(d, later, spans)
        setup = now()
        job.step(2)
        issued = now()
        end.record()
        stream.synchronize()
        done = now()
        evidence.append(dict(where=where, index=index, setup_ms=setup-begun,
                             submit_ms=issued-setup,sync_wait_ms=done-issued,
                             wall_ms=done-begun,device_envelope_ms=start.elapsed_time(end)))
        return job

    def trials(where, parallel=None):
        try:
            with torch.inference_mode(), torch.cuda.device(d.device), torch.cuda.stream(torch.cuda.Stream(d.device)) as ignored:
                stream = torch.cuda.current_stream()
                if parallel is not None and not parallel.wait(15):
                    raise RuntimeError("P probe did not launch")
                for j in range(6):
                    job = quantum(stream, None, where, j)
                    job = quantum(stream, job, where+"-resume", j)
                    del job
        except BaseException as exc:
            errors.append(repr(exc))

    with torch.inference_mode(), torch.cuda.device(d.device):
        first = PackedSpanJob(d, later, spans)
        first.step(36)
        torch.cuda.synchronize()
        expected = [piece.kv for piece in first.pieces()]
        logits, cache = d.prefill(older[:2048], 16)
        torch.cuda.synchronize()
    for index in range(3):
        thread = Thread(target=trials,args=(f"fresh-thread-{index}",))
        thread.start()
        thread.join()
    launch = Event()
    thread = Thread(target=trials,args=("concurrent-p",launch))
    thread.start()
    with torch.inference_mode(), torch.cuda.device(p_gpu.device):
        launch.set()
        p_gpu.prefill(older, 16)
        torch.cuda.synchronize()
    thread.join()
    if errors:
        raise RuntimeError(errors)
    with torch.inference_mode(), torch.cuda.device(d.device), torch.cuda.stream(torch.cuda.Stream(d.device)):
        cutoff = (6, 14, 22)
        job = PackedSpanJob(d, later, spans)
        sequences = []
        for stop in cutoff:
            t = now()
            job.step(stop-job.cursor)
            torch.cuda.synchronize()
            pause = now()
            try:
                job.pieces()
            except ValueError:
                pass
            else:
                raise RuntimeError("Partial layer state was published")
            older_logits, older_cache = (logits, cache.clone())
            out, _, _ = d.generate(older_logits, older_cache, 2048, 16, True)
            sequences.append(out)
            resume.append(dict(layer=stop, compute_ms=pause-t, intervening_decode_ms=now()-pause))
            del older_cache
        job.step(36-job.cursor)
        got = job.pieces()
        equal = all(torch.equal(a.kv, b) for a,b in zip(got,expected,strict=True))
        if not equal or any(x != sequences[0] for x in sequences):
            raise RuntimeError("Resume corrupted KV or the intervening decode")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,dict(scope="DIAGNOSTIC_AND_CORRECTNESS_ONLY",gpu_uuids=uuids,
                     model_revision=Path(a.model).name,manifest_sha256=sha(a.manifest),
                     quanta=evidence,resume=resume,resumed_kv_bitwise=equal,intervening_tokens_equal=True))
    if a.assert_warm_cap is not None:
        active=[r["wall_ms"] for r in evidence if r["index"] and r["where"].startswith("concurrent-p")]
        if max(active)>a.assert_warm_cap:
            raise RuntimeError(f"Primed concurrent quantum exceeded cap: {max(active):.3f}ms")


if __name__=="__main__":
    main()
