"""Observe only events available by the checkpoint. An in-flight RPC is not a GPU queue."""

from math import inf
from statistics import median


LADDER = (32, 64, 128, 256, 512, 1024, 2048)


def finished_by(row, cut):
    return row.get("observed_complete", row.get("done", inf)) <= cut


def valid(row):
    return row.get("status") == "OK" and (
        bool(row.get("verified")) or row.get("search_algorithm") == "cot")


def end_v(v, ended):
    return min(v.get("v_ready", v.get("ended", inf)), ended)


def end_d(slot, ended):
    return min(slot.get("d_end", slot.get("d_ready", slot.get("ended", inf))), ended)


def snapshot(rows, *, zero, cut, deadline, add_burst=False):
    offered = matured = on_time = settled = 0
    v_submitted = v_completed = g_submitted = g_completed = 0
    blocking_groups = active_candidates = 0
    completed = []
    burst = [0]*40 if add_burst and cut>=zero+20 else []
    for row in rows:
        if row["scheduled"] >= cut:
            continue
        offered += 1
        observed = finished_by(row, cut)
        end = row.get("observed_complete", row.get("done", inf))
        passed = observed and valid(row) and row["final_ms"] <= deadline*1000
        if observed:
            settled += 1
            if valid(row):
                completed.append(row["final_ms"]/1000.)
        if row["scheduled"] + deadline <= cut:
            matured += 1
            on_time += int(passed)
        for v in row.get("verifications", []):
            if v.get("v_submit", inf) >= cut:
                continue
            if burst and v["v_submit"]>=cut-20:
                i=int((v["v_submit"]-cut+20)*2)
                if 0<=i<len(burst):
                    burst[i]+=len(v.get("branches", ()))
            v_submitted += 1
            if end_v(v, end) < cut:
                v_completed += 1
            else:
                # Branch cardinality is known before the call. Do not use
                # returned scores or token counts to estimate the backlog.
                active_candidates += len(v.get("branches", ()))
                blocking_groups += int(bool(v.get("blocking")))
        for g in row.get("generations", []):
            for slot in g.get("emissions", []):
                if slot.get("d_submit", inf) >= cut:
                    continue
                g_submitted += 1
                if end_d(slot, min(end, g.get("ended", inf))) < cut:
                    g_completed += 1
    completed.sort()
    result=dict(
        cut_s=cut-zero, offered=offered, matured=matured, on_time_matured=on_time,
        settled=settled, valid_settled=len(completed), outstanding=offered-settled,
        completed_p50_s=median(completed) if completed else None,
        completed_p95_s=completed[min(len(completed)-1, int(.95*len(completed)))] if completed else None,
        v_submitted=v_submitted, v_settled=v_completed, v_outstanding=v_submitted-v_completed,
        d_submitted=g_submitted, d_settled=g_completed, d_outstanding=g_submitted-g_completed,
        v_active_candidates=active_candidates, blocking_v_outstanding=blocking_groups,
        semantics="Observed client states, not native sequence queue or GPU active time.")
    if burst:
        result.update(recent_v_peak_to_mean=max(burst)*len(burst)/max(1,sum(burst)),
                      recent_v_p95_candidates=sorted(burst)[37])
    return result


def rates(previous, now):
    duration = now["cut_s"]-previous["cut_s"]
    if duration <= 0:
        raise ValueError("Checkpoints must be ordered.")
    return {k+"_per_s": (now[k]-previous[k])/duration for k in
            ("offered","settled","valid_settled","outstanding","v_submitted","v_outstanding",
             "d_submitted","d_outstanding","v_active_candidates","blocking_v_outstanding")}


def offline_prefixes(raw, deadline, *, ladder=LADDER, add_burst=True):
    rows = raw["rows"]
    result = []
    for n in ladder:
        if len(rows) <= n:
            break
        cut = rows[n]["scheduled"]
        result.append(dict(rung=n, **snapshot(rows[:n],zero=raw["zero"],cut=cut,deadline=deadline,
                                              add_burst=add_burst)))
    return result
