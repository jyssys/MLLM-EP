"""Measure the Graph PV/D peer copy separately from its execution boundary."""

import argparse
from pathlib import Path
from time import monotonic, perf_counter_ns
from multiprocessing import get_context

import numpy as np
import torch

from ..pd_prefill_acceleration_composability.pcp.run_native import available
from ..sd_pdv_phase7.common import write


SIZES = (64,128,1024,8192,24*1024,40*1024,128*1024,640*1024,
         2**20,16*2**20,64*2**20,256*2**20,2**30)


def fit(rows, *, maximum=None):
    terms = [r for r in rows if maximum is None or r["payload_bytes"]<=maximum]
    x = np.asarray([r["payload_bytes"] for r in terms],dtype=float)
    y = np.asarray([r["device_us_per_copy_median"] for r in terms],dtype=float)
    # Seconds per byte from the native P2P service. No system-boundary target.
    slope, intercept = np.linalg.lstsq(np.c_[x/1e6,np.ones(len(x))], y,rcond=None)[0]
    if slope <= 0 or intercept < 0:
        return dict(status="HOLD_FIT",points=len(x),maximum_bytes=maximum)
    pred = intercept+slope*x/1e6
    return dict(status="FITTED",points=len(x),maximum_bytes=maximum,startup_us=float(intercept),
                bandwidth_decimal_gb_s=float(1000/slope),
                mae_us=float(np.mean(np.abs(y-pred))))


def run(gpus, output):
    ids = [str(g) for g in gpus]
    physical = available(ids)
    devices = [torch.device("cuda",int(g)) for g in ids]
    rows = []
    for direction,(src,dst) in enumerate((devices, devices[::-1])):
        if not torch.cuda.can_device_access_peer(dst.index,src.index):
            raise RuntimeError("The selected pair does not support direct peer access.")
        stream = torch.cuda.Stream(device=dst)
        for n in SIZES:
            left=torch.zeros(n,dtype=torch.uint8,device=src)
            right=torch.empty(n,dtype=torch.uint8,device=dst)
            count=min(128,max(2,2**26//n))
            torch.cuda.synchronize(src)
            with torch.cuda.device(dst), torch.cuda.stream(stream):
                for _ in range(8):
                    right.copy_(left,non_blocking=True)
                stream.synchronize()
                gpu,host,blocking=[],[],[]
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                for _ in range(20):
                    start=perf_counter_ns()
                    begin.record()
                    for _ in range(count):
                        right.copy_(left,non_blocking=True)
                    end.record()
                    enqueue_end=perf_counter_ns()
                    end.synchronize()
                    gpu.append(begin.elapsed_time(end)*1000/count)
                    host.append((enqueue_end-start)/1000/count)
                single_event=[]
                for _ in range(20):
                    t=perf_counter_ns()
                    begin.record()
                    right.copy_(left,non_blocking=True)
                    end.record()
                    end.synchronize()
                    blocking.append((perf_counter_ns()-t)/1000)
                    single_event.append(begin.elapsed_time(end)*1000)
            stats=lambda x:float(np.median(x))
            rows.append(dict(direction="V_TO_D" if direction==0 else "D_TO_V",payload_bytes=n,
                iterations=count,samples=len(gpu),device_us_per_copy_median=stats(gpu),
                device_us_single_median=stats(single_event),device_us_p95=float(np.quantile(gpu,.95)),
                host_enqueue_us_median=stats(host),host_blocking_us_median=stats(blocking),
                service_gb_s=float(n/stats(gpu)/1000),transport="torch.copy_ CUDA peer",
                evidence="ISOLATED_MEASURED_P2P"))
    fits={key:dict(all_sizes=fit([r for r in rows if r["direction"]==key]),
                   message_sizes=fit([r for r in rows if r["direction"]==key],maximum=2**20))
          for key in ("V_TO_D","D_TO_V")}
    write(output,dict(gpus=gpus,recorded_gpu_uuids=physical,rows=rows,fits=fits))
    print("Peer microbenchmark:",len(rows),"measured cells.",flush=True)


def init_nixl(gpu, name, size, value):
    from nixl._api import nixl_agent, nixl_agent_config

    torch.cuda.set_device(gpu)
    buf = torch.full((size,),value,dtype=torch.uint8,device=f"cuda:{gpu}")
    torch.cuda.synchronize()
    agent = nixl_agent(name,nixl_agent_config(backends=["UCX"],capture_telemetry=True))
    reg = agent.register_memory([(buf.data_ptr(),size,gpu,"")],"VRAM")
    return agent,buf,reg


def nixl_source(conn, gpu, size):
    producer,buf,reg = init_nixl(gpu,"sdum-nixl-producer",size,43)
    conn.send((producer.get_agent_metadata(),buf.data_ptr()))
    if conn.poll(105):
        conn.recv()
    producer.deregister_memory(reg)


def nixl_read(gpus, output):
    """Use two UCX agents as the P and DV workers do, without a vLLM queue."""
    segment = 65536
    n_primary = 41*64*segment
    span = 2*max(SIZES)
    ctx = get_context("spawn")
    reader,sender = ctx.Pipe()
    source = ctx.Process(target=nixl_source,args=(sender,gpus[0],span))
    source.start()
    sender.close()
    rows = []
    try:
        agent,buf,reg = init_nixl(gpus[1],"sdum-nixl-receiver",span,0)
        if not reader.poll(65):
            raise TimeoutError("The NIXL sender did not publish its registered buffer.")
        metadata,remote_ptr = reader.recv()
        remote = agent.add_remote_agent(metadata)
        experiments = [("contiguous",n) for n in SIZES]+[
            ("64KiB_strided",n) for n in (segment,16*segment,256*segment,
                                         1024*segment,n_primary,4096*segment)]
        for layout,n in experiments:
            block = n if layout=="contiguous" else segment
            offsets = range(0,2*n,2*block)
            local = agent.get_xfer_descs([(buf.data_ptr()+i,block,gpus[1]) for i in offsets],"VRAM")
            incoming = agent.get_xfer_descs([(remote_ptr+i,block,gpus[0]) for i in offsets],"VRAM")
            times = []
            # One READ in flight. Construction time is not Backend READ service.
            for j in range(23):
                t0 = perf_counter_ns()
                h = agent.initialize_xfer("READ",local,incoming,remote)
                t1 = perf_counter_ns()
                if j == 0:
                    backend = agent.query_xfer_backend(h)
                state = agent.transfer(h)
                deadline = monotonic()+4
                while state=="PROC" and monotonic()<deadline:
                    state=agent.check_xfer_state(h)
                t2 = perf_counter_ns()
                if state!="DONE":
                    raise RuntimeError(f"NIXL {layout} {n} B READ did not complete: {state}")
                data = agent.get_xfer_telemetry(h)
                if data.totalBytes!=n:
                    raise ValueError("NIXL reported a different payload")
                if j>=3:
                    times.append((data.xferDuration,data.postDuration,(t2-t1)/1000,(t1-t0)/1000))
                descs = int(data.descCount)
                h.release()
            # Senders own a different value than receiver after perturbation.
            torch.cuda.synchronize()
            if int(buf[0].item())!=43:
                raise RuntimeError("NIXL payload sentinel mismatch")
            x = np.array(times)
            rows.append(dict(direction="P_TO_DV",layout=layout,payload_bytes=n,
                samples=len(x),iterations=1,device_us_per_copy_median=float(np.median(x[:,0])),
                device_us_p95=float(np.quantile(x[:,0],.95)),
                api_backend_post_us_median=float(np.median(x[:,1])),
                host_blocking_us_median=float(np.median(x[:,2])),
                initialize_us_median=float(np.median(x[:,3])),
                descriptor_count=descs,transport=f"NIXL READ {backend}",
                evidence="ISOLATED_MEASURED_BACKEND_SERVICE"))
        agent.remove_remote_agent(remote)
        agent.deregister_memory(reg)
    finally:
        if source.is_alive():
            reader.send(None)
        source.join(timeout=12)
        if source.is_alive():
            source.terminate()
            source.join(timeout=6)
        reader.close()
    by_layout={k:fit([r for r in rows if r["layout"]==k])
               for k in ("contiguous","64KiB_strided")}
    write(output,dict(gpus=gpus,rows=rows,fits=by_layout,
                      caveat="Two processes; isolated service. Strided page descriptors are a synthetic layout."))
    print("NIXL microbenchmark:",len(rows),"measured cells.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",nargs=2,type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--transport",choices=("peer","nixl","both"),default="peer")
    p.add_argument("--nixl-out",type=Path)
    a=p.parse_args()
    if a.transport=="both":
        if a.nixl_out is None:
            p.error("--transport both requires --nixl-out")
        run(a.gpus,a.out)
        nixl_read(a.gpus,a.nixl_out)
    else:
        (nixl_read if a.transport=="nixl" else run)(a.gpus,a.out)


if __name__=="__main__":
    main()
