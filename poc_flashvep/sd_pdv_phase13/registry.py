"""Record discovery decisions and separate bounds from measured effects."""

import argparse
from collections import defaultdict
from pathlib import Path

from ..sd_pdv_phase7.common import write
from .analysis import csv_write
from .release import read_csv


def item(id_, name, phenomenon, specificity, proposal, eliminated, costs, prior,
         baseline, falsification, risks, scalability, headroom, verdict):
    return dict(id=id_, name=name, observed_phenomenon=phenomenon, why_pdv=specificity,
        mechanism=proposal, expected_eliminated_work=eliminated, added_cost=costs, closest_prior_work=prior,
        strongest_control=baseline, cheapest_falsification=falsification,
        correctness_risk=risks, scaling_design=scalability, headroom_evidence=headroom, verdict=verdict)


def release(out, verdict):
    rows=[
        item('A1','Fused context instead of Draft KV','DFlash context features can expand into a larger KV tensor.',
            'A one-time P-to-DV handoff can choose the wire representation.',
            'Send exact BF16 fused features and rebuild the Draft KV on DV.',
            '60% of Draft-only payload in the isolated representation replay.',
            'Include the destination reconstruction and a changed admission path. Do not count all Target KV as removable.',
            'TensorRT-LLM DFlash shared Draft KV transfer; vLLM producer context KV.',
            'Ready Draft KV copy, plus existing whole-model NIXL import.',
            'Use checkpoint weights to compare dense peer copy with copy plus reconstruction.',
            'Preserve RoPE, exact KV bits, position, and layout at the consumer.',
            'No fixed pairing. Each DV reconstructs at import.', 'representation_replay.csv',
            'NO_STRUCTURAL_HEADROOM_ON_TESTED_LINK'),
        item('A2','Direct EAGLE3 KV writer','The producer does not use the Draft forward suffix after writing KV.',
            'The DV worker takes the cache and uses a separate prompt-tail resume contract.',
            'Recompute the cache with only input projection and KV update.',
            'Remove the attention read, downstream projections, MLP, and sample from eligible P work.',
            'Duplicated model arithmetic diverges from the native Draft state.',
            'DFlash context-only prefill; EAGLE K=0 synchronization.',
            'Native EAGLE3 and K=0 without sampling.',
            'Compare cache bits on the same frozen slots before ranking serving.',
            'Exact generated tokens do not prove an equal Draft cache.',
            'Role-local but not qualified.', 'correctness_receipts.json', 'HOLD_CORRECTNESS'),
        item('A3','DFlash context-only producer','Context KV production is already factored from the query forward.',
            'The producer sends Draft KV but not a sequence of required remote Draft proposals.',
            'Write context KV only on the producer.',
            'Remove unused producer queries.', 'Preserve the native cache layout. Local probe retains the startup weights.',
            'vLLM prefill_context_kv_only; TensorRT-LLM shared Draft KV.',
            'Official DFlash context-only mode.',
            'Check the flag and use a small local trace.',
            'Identify the native context state and avoid suppressing a model that uses the query output.',
            'Role-local.', 'online_serving_results.csv', 'ALREADY_SUPPORTED_UPSTREAM'),
        item('B1','Remove unused producer weights','P and DV load the same model categories in the observed native plans.',
            'Only DV needs the Draft generation suffix after import.',
            'Allocate only used P modules and graph buffers.',
            'Possible resident memory reduction, not measured.',
            'Captured graphs can still reference weights. Cache capacity must improve for a serving result.',
            'vLLM DFlash context-only weight pruning.',
            'Strongest supported model-specific P-only feature.',
            'Audit storage ownership and check whether P memory constrains admission.',
            'Do not release parameters referenced by native fallback or captured work.',
            'Use a per-role loader.', 'memory_breakdown.csv', 'NOT_RUN_WEIGHT_REMOVAL'),
        item('C1-C3','Joint prefix reuse','Native NIXL transfers a suffix when its local prefix cache hits.',
            'P and DV have separate cache instances. Their import uses the tested shared Target/Draft group.',
            'Reuse the already supported cache state. Test without an artificial partial Draft hit.',
            'Avoid repeated prefix transfer and computation.',
            'Cache retention and matching geometry constrain reusable pages.',
            'Native vLLM APC; SGLang disaggregated radix cache; TensorRT-LLM cache reuse.',
            'Native APC ON with both caches reset before warmup.',
            'Repeat a shared-prefix bank with identical arrivals and equal warmup.',
            'Prefix validation, both cache states, and next-token alignment.',
            'Cache-local allocation and multi-worker routing are future work.',
            'structural_phenomena.csv', 'ALREADY_SUPPORTED_UPSTREAM'),
        item('D1','First-round boundary shift','A native producer continuation can track more positions than it commits.',
            'Only one prefill-to-decode frontier crosses the connection.',
            'Try a two-token committed frontier after P performs local work.',
            'Potentially reduce the first DV work only.',
            'P does extra work and the diagnostic buffers the first output.',
            'Elastic PD and first-draft seed transfer with SGLang.',
            'Native one-token handoff.',
            'Require a valid descriptor before resuming the same request.',
            'Pollution by provisional tokens beyond the committed frontier.',
            'No fixed pairing, but not promoted.', 'handoff_accounting.csv', 'DIAGNOSTIC_ONLY'),
        item('E01','Remove imported-tail placeholder rows','The first real DV pass can schedule 6 EAGLE3 or 16 DFlash rows.',
            'There is no valid local proposal at the import boundary.',
            'Use a one-query imported tail and retain steady-state K.',
            'Avoid invalid placeholder rows in one pass.',
            'A masked or mixed batch can lose a uniform decode graph.',
            'SGLang first-draft seed; vLLM Neuron one-token fallback.',
            'Native padded CUDA Graph path.',
            'Trace first queries under native, variable-width, and dual-width graph policies.',
            'Rejection bookkeeping and mixed-batch graph eligibility.',
            'Role-local scheduler and graph change.', 'structural_phenomena.csv', 'NO_ONLINE_BENEFIT_ESTABLISHED'),
        item('E02','DV graph specialization','Native full-and-piecewise capture reserves more graph space than decode-only capture in the probe.',
            'A dedicated DV does not usually execute a fresh long prompt.',
            'Use the existing native decode-only graph setting.',
            'Reduce captured graph storage in the probe.',
            'Import/fallback can run in a different graph mode. Total reserved memory can vary.',
            'Native vLLM decode-only graph policy.',
            'Native full-decode-only mode.',
            'Read graph capture and overall allocator measurements separately.',
            'Do not remove a graph required for a fallback.',
            'A per-DV setting.', 'memory_breakdown.csv', 'ALREADY_SUPPORTED_UPSTREAM'),
        item('E03','Sub-page import','The 8K-near EAGLE3 import transferred the same bytes for all 16 length residues.',
            'The two-role connector must allocate and copy whole cache pages.',
            'Transfer only the useful fraction of the last page.',
            'At most one 2,424,832 B page per tested EAGLE3 handoff.',
            'An extra descriptor or staging copy can cost more than it saves.',
            'Paged NIXL descriptors and native radix reuse.',
            'Existing paged NIXL transfer.',
            'Sweep the input remainder and bound the last-page share.',
            'Both Target and position-shifted Draft cache must remain accurate.',
            'A connector change, not a fixed GPU mapping.', 'structural_phenomena.csv', 'NO_STRUCTURAL_HEADROOM'),
        item('E04','Release the producer lease earlier','Sender acknowledgement follows the producer reply.',
            'P owns pages while DV imports them.',
            'Avoid extra retained pages when the receiver cannot accept a transfer yet.',
            'A shorter page lifetime, not a demonstrated latency gain.',
            'Needs destination admission or native push. The same issue exists in AR PD.',
            'NIXL push and existing PD cache-aware admission.',
            'Native NIXL read lifetime.',
            'Join acknowledgement and readiness on the same request.',
            'Never free a page before the transfer and reference release.',
            'Connector lifetime policy.', 'structural_phenomena.csv', 'ORTHOGONAL_OPTIMIZATION'),
        item('E05','Exit at the native Draft KV write','The eligible EAGLE3 producer cache is complete before the Draft forward suffix.',
            'The one-time handoff consumes the cache. It does not consume the regular Draft hidden state or suffix.',
            'Reuse the real native write and exit at that boundary for large pure Prefill batches.',
            'Remove the downstream Draft computation without reimplementing cache arithmetic.',
            'Pinned worker hook. It uses native fallback for small or other batches.',
            'DFlash producer context-only KV; vLLM EAGLE K=0 no-sampling path.',
            'Full Native and K=0 without sampling, with both available for 2GPU.',
            'Match same-slot KV, independent greedy outputs, cancellation, and sustained serving.',
            'A later design must guarantee the prefiller does not consume omitted outputs.',
            'No fixed pairing. Update P capacity in the existing worker allocator.',
            'candidate_headroom.csv; heldout_online_serving.csv', verdict),
        item('E06','Clip the speculative frontier','The advertised count exceeded the committed frontier in some two-token trials.',
            'The connector exports the live producer state after its partial round.',
            'Clip only the diagnostic descriptor to the committed frontier.',
            'Unsafe provisional positions, not measured bytes in the aligned probe.',
            'Requires a fence and admission contract if generalized.',
            'Native rollback and elastic phase boundaries.',
            'Native one-token contract.',
            'Record advertised and effective positions on both sides of the import.',
            'Do not modify source ownership or a committed token.',
            'Frontier validity rule only.', 'handoff_accounting.csv', 'DIAGNOSTIC_ONLY'),
    ]
    contrasts=[]
    comps=read_csv(out/'cuda_components.csv')
    for r in comps:
        if (r['case']=='i32k128' and r['role']=='p' and r['component']=='draft_total'
                and r['scope'] in ('eagle_native_events_retry','resume_sync_physical','resume_prefix_physical')):
            contrasts.append(dict(candidate='E05',scope=r['scope'],level='component',unit='ms per Draft call',
                                  statistic='median',value=r['median_ms'],n=r['count'],evidence=r['evidence']))
    contrasts.append(dict(candidate='E03',scope='resume_geometry_eagle',level='component bound',unit='bytes/request',
                          statistic='one-page bound',value=2424832,n=24,evidence='STRUCTURAL_BOUND'))
    for r in read_csv(out/'independent_confirmation.csv'):
        if r.get('strict_goodput_difference'):
            contrasts.append(dict(candidate='E05',scope=f"start{r['repeat']} against {r['baseline']}",qps=r['qps'],
                level='system',statistic='paired SLO-goodput difference',unit='req/s',
                value=r['strict_goodput_difference'],n=r['requests'],evidence='SUSTAINED_HELDOUT_COMPARISON'))
    caps=defaultdict(list)
    for r in read_csv(out/'heldout_online_serving.csv'):
        if r.get('strict_feasible'):
            caps[r['arm']].append(r)
    capacity=[]
    for arm,cohorts in sorted(caps.items()):
        for repeat in sorted({r['repeat'] for r in cohorts}):
            points=[r for r in cohorts if r['repeat']==repeat]
            good=[r for r in points if r['strict_feasible']=='True']
            peak=max((float(r['qps']) for r in good),default=None)
            next_fail=min((float(r['qps']) for r in points if r['strict_feasible']=='False'
                           and (peak is None or float(r['qps'])>peak)),default=None)
            capacity.append(dict(arm=arm,repeat=repeat,max_tested_feasible_qps=peak,next_tested_infeasible_qps=next_fail,
                                max_tested_feasible_goodput=max((float(r['strict_goodput']) for r in good),default=None),
                                measured_points=len(points),no_interpolation=True))
    write(out/'candidate_registry.json',dict(candidates=rows,phase_verdict=verdict))
    csv_write(out/'candidate_verdicts.csv',[{key:r[key] for key in ('id','name','verdict','headroom_evidence')} for r in rows])
    csv_write(out/'candidate_headroom.csv',contrasts)
    csv_write(out/'sustainable_capacity.csv',capacity)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verdict',choices=('GO_PDV_SPECIFIC_STRUCTURAL_ALPHA','CONDITIONAL_ONLINE_BENEFIT',
        'NO_QUALIFIED_ALPHA_FOUND','HOLD_CORRECTNESS','HOLD_NOVELTY'),required=True)
    a=p.parse_args()
    release(a.out,a.verdict)


if __name__=='__main__':
    main()
