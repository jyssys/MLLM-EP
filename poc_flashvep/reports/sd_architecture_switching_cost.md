# Agg and PD switching costs

## Native support and state ownership

The installed SGLang 0.5.23's PD role switch validates the target role as `prefill` or `decode` and requires a currently disaggregated worker. Its startup validation rejects speculative algorithms alongside `--enable-pd-role-switch` because the role change does not rebuild that state. The released API can defer CUDA graph capture on an allowed P→D transition, so even an allowed AR transition can have a graph initialization cost. These constraints apply to that native API and version. [SGLang native role switch](https://github.com/sgl-project/sglang/pull/28403), [Role-switch source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/disaggregation/role_switch.py)

The pinned vLLM NIXL endpoints use producer and consumer roles selected at launch. Native pull and export are triggered by the request's KV transfer parameters. A local generation request carries no such parameters. This permits a controlled resident route probe: keep both endpoints initialized, finish existing requests, and admit the next request through either local generation or the packed P/D path. Tensor placement and cache capacity are audited on both GPUs. This is a change of route on existing engine capabilities. The newer documentation marks `kv_both` as deprecated, so the probe uses ordinary producer and consumer registration. [NIXL routing and cache contracts](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)

SGLang also has a public conditional-aggregation proposal for routing a new short or prefix-cached request to the decode worker that can prefill it locally. The proposed router checks uncached suffix length and a circuit breaker, and its published H200 devbox checks cover mixed local and transferred requests through Mooncake. Its reported tests do not evaluate EAGLE3 or DFlash selection. This establishes close prior art for the resident routing mechanism itself. The broader native P↔D role switch is already merged. The roadmap lists additional transport and router-driven role-switch support separately. [Conditional aggregation RFC](https://github.com/sgl-project/sglang/issues/45416), [SGLang implementation and validation](https://github.com/sgl-project/sglang/pull/51166), [Q4 roadmap](https://github.com/sgl-project/sglang/issues/43699)

## Measurement contract

The restart probe and resident route probe each alternate Agg and PD three times in each direction on Qwen3-8B EAGLE3 width 3. Each closes admission with two submitted 16K/128 requests and keeps their original streams alive to completion. The next request is recorded as arriving at the close time and waits for the new route. The process-restart path stops its own engines and includes model reinitialization, graph setup, and first native handoff. The resident path uses the original worker PIDs and warms an actual packed handoff before the measured transitions. The static hybrid probe times request dispatch across simultaneously resident pools on four GPUs.

## Resident route change

With fixed EAGLE3 K3, Agg→PD closes admission for a median 0.690 s and PD→Agg for 1.333 s. The actual in-process route update itself takes about 7–13 µs. Drain dominates both measurements. The first waiting request sees median arrival-to-first-token of 1.344 and 1.888 s, respectively. All six transitions preserve the original engine PIDs, complete the two submitted requests and return the next request's 128-token sequence equal to its initial Agg control. This is an operational probe with one repeated continuity prompt and already resident layouts.

Native NIXL counters report 2,483,027,968 bytes on each Agg→PD step and 4,966,055,936 bytes on each PD→Agg step. The latter steps drain two old PD requests. These are the normal handoffs for newly admitted or already submitted PD requests. The route changes carry zero live migrated state. The engine role tuple is unchanged. The measurements cover a drained change of path through existing registered endpoints. They do not establish native P↔D engine reconfiguration cost.

Fixed DFlash K15 repeats the resident probe on the same request contract. Median admissions stop for 0.721 s on Agg→PD and 1.331 s on PD→Agg. The first waiting TTFT is 1.367 and 1.888 s, respectively. Normal NIXL traffic is 2,751,463,424 and 5,502,926,848 bytes across the corresponding drain and admission steps. Every DFlash result agrees with its own warmed destination path in this probe. The Agg and PD references differ at generated token 75, and that difference recurs on all three PD admissions. The repeat verifies same-path continuity and leaves cross-architecture greedy equivalence unresolved.

## Managed process restart

| Direction | Path | Drain median (s) | Start to health (s) | Closed-admission median (s) | First waiting TTFT median (s) |
|---|---|---:|---:|---:|---:|
| Agg→PD | Resident | 0.690 | — | 0.690 | 1.344 |
| PD→Agg | Resident | 1.333 | — | 1.333 | 1.888 |
| Agg→PD | Process restart | 0.891 | 69.322 | 71.243 | 72.429 |
| PD→Agg | Process restart | 1.295 | 63.239 | 66.398 | 67.186 |

Each cell contains three physical transitions using the same EAGLE3 K3 checkpoint pair and two H200s. The cold path measures a process restart with host page and compiler caches available. Engine startup includes loading target and draft weights, CUDA graph setup and connector initialization where needed. The first new PD request also performs the native packed KV handoff. Medians are taken separately from the six underlying transition receipts, and their component medians need not sum to the median request time. All old requests and the first waiting request complete. The waiting request's 128-token output agrees with the repeated probe control in all six restarts. That result covers a controlled repeated prompt.

Every measured process restart closes admission longer than 60 seconds. The resident paths can admit substantially sooner, although the first waiting TTFT still includes drain. At a 5-second period the two resident median drains occupy 13.8% and 26.7% of the period, before another observation delay. A cold restart cannot fit in any of the specified 1–60-second windows. A dynamic worker-role reconstruction primitive or in-flight state migration is NOT_RUN.
