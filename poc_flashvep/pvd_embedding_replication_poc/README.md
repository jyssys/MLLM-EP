# Graph PV/D embedding replication audit

This independent experiment checks the original Graph PV/D architecture. It does not modify embedding placement or transport. It does not alter Phase XIII.

`serve.py` attaches `worker.py` to the retained Graph PV/D worker. The observer reads four parameter storages. It checks exact BF16 lookup results and records the physical GPU for the lookup kernel. It records the fields and native byte counters of the existing packed proposal transfers. The profiler and logging are diagnostic. They do not qualify a latency comparison.

`campaign.py` and `scope.py` limit reservations to four GPU-hours. The scope refuses GPUs with a Phase XIII reservation or unrelated processes. It restores and verifies only the borrowed pair. The raw archive contains commands, immutable source snapshots, CUDA profiles, packet observations, and per-request results. The public branch does not contain prompt text, output token arrays, or storage addresses.

Use the commands and pinned models in the archive at `/home/esjung/external/pvd-embedding-replication-20261214/`. Run `python -B -m poc_flashvep.pvd_embedding_replication_poc.analyze --out <new-directory>` with the pinned runtime. Run the `plotting` module on that result directory. The expected gate artifact is `gate_decision.json`. `NOT_RUN` is an evidence status, not zero latency.
