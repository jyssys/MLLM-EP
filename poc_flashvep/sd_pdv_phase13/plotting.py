"""Generate paper figures from measured Phase XIII evidence."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

from .release import read_csv


COLORS={'native':'#496577','sync':'#b16f32','sink':'#16765f'}
LABELS={'native':'Native P/DV','sync':'K=0 synchronization','sink':'Native prefix exit'}


def save(fig,out,name):
    for ext in ('png','pdf'):
        fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=190)
    plt.close(fig)


def lifecycle(out):
    fig,ax=plt.subplots(figsize=(11,3.1))
    ax.set(xlim=(0,11),ylim=(0,4)); ax.axis('off')
    boxes=[(.25,2.6,'Target prompt\nfeatures','#e6ecf3'),
           (2.45,2.6,'Native EAGLE3\ninputs and projection','#e6ecf3'),
           (4.65,2.6,'Native Draft\nKV write','#d0e8df'),
           (7.3,2.6,'Attention read, MLP,\nand sampling','#f0e4d8'),
           (7.3,.85,'DV imports KV and runs\nlocal Draft and Verify','#d0e8df')]
    for x,y,label,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y-.44),1.92,.88,boxstyle='round,pad=.06',
                                    facecolor=color,edgecolor='#7c8892',linewidth=1))
        ax.text(x+.96,y,label,ha='center',va='center',fontsize=10)
    for end,start in ((2.42,2.2),(4.62,4.42),(7.26,6.64)):
        ax.annotate('',(end,2.6),(start,2.6),arrowprops=dict(arrowstyle='->',color='#4c6171'))
    ax.annotate('',(7.26,.85),(5.61,2.08),arrowprops=dict(arrowstyle='->',color=COLORS['sink'],lw=1.8))
    ax.text(5.1,.85,'One-time Target and Draft KV import',ha='center',fontsize=9.5,color=COLORS['sink'])
    ax.text(8.25,1.98,'Unused on the dedicated producer',ha='center',fontsize=8.5)
    ax.text(.2,3.63,'EAGLE3 Producer Execution Stops at the Existing KV Write',fontsize=14,weight='bold')
    ax.text(.2,.16,'Design schematic. The transfer layout and steady-state DV execution do not change.',fontsize=9.5,color='#485968')
    save(fig,out,'01_native_prefix_design')


def components(rows,out):
    scopes={'eagle_native_events_retry':'Native','resume_sync_physical':'K=0 synchronization',
            'resume_prefix_physical':'Native prefix exit'}
    picked=[r for r in rows if r['scope'] in scopes and r['case']=='i32k128'
            and r['role']=='p' and r['component']=='draft_total']
    if not picked:
        return
    picked.sort(key=lambda r:list(scopes).index(r['scope']))
    fig,ax=plt.subplots(figsize=(8.6,3.9))
    for i,r in enumerate(picked):
        m=float(r['median_ms']); p95=float(r['p95_ms'])
        ok=r['evidence']=='QUALIFIED_HOST_WINDOW'
        ax.bar(i,m,.58,color='#227f64' if r['scope']=='resume_prefix_physical' else '#587690',
               hatch='' if ok else '//',alpha=.93 if ok else .45)
        ax.plot([i,i],[m,p95],color='#36424d',lw=1.4,marker='_')
        ax.text(i,p95+.45,f'{m:.2f} ms median\n{r["count"]} calls',ha='center',fontsize=9.5)
    ax.set_xticks(range(len(picked)),[scopes[r['scope']] for r in picked])
    ax.set_ylabel('Producer Draft call time (ms)')
    ax.set_title('32K/128 EAGLE3: Native Draft KV Prefix',weight='bold')
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    ax.set_ylim(0,max(float(r['p95_ms']) for r in picked)*1.22)
    fig.text(.5,-.03,'Whiskers show p95. Hatched bars are diagnostic. Calls are not end-to-end requests.',
             ha='center',fontsize=9)
    save(fig,out,'02_producer_cost')


def qps_curves(rows,out):
    groups=defaultdict(list)
    for r in rows:
        if r.get('arrival_seconds') and r.get('strict_goodput'):
            groups[r['arm'],int(r['repeat'])].append(r)
    if not groups:
        return
    fig,axs=plt.subplots(2,2,figsize=(10.4,6.9),sharex=True)
    for ax,key,unit,limit in zip(axs.flat,
        ('strict_goodput','ttft_ms_p95','tpot_ms_p95','e2e_ms_p95'),
        ('SLO-goodput (req/s)','TTFT p95 (ms)','TPOT p95 (ms/token)','E2E p95 (s)'),
        (None,2000,10,9.224),strict=True):
        for (arm,repeat),points in sorted(groups.items(),key=lambda t:(list(LABELS).index(t[0][0]),t[0][1])):
            points.sort(key=lambda r:float(r['qps']))
            x=[float(r['qps']) for r in points]
            y=[float(r[key])/(1000 if key=='e2e_ms_p95' else 1) for r in points]
            both=(repeat==1 or (arm,1) not in groups)
            bad=any(r['evidence']!='SUSTAINED_HELDOUT' for r in points)
            name=LABELS[arm]+(' (diagnostic)' if bad else '')
            ax.plot(x,y,ls='-' if repeat==1 else '--',color=COLORS[arm],lw=1.55,
                    label=name if both else None)
            for xx,yy,r in zip(x,y,points,strict=True):
                ax.plot(xx,yy,marker='o' if repeat==1 else 's',ms=4.7,color=COLORS[arm],
                        markerfacecolor=COLORS[arm] if not bad and r['strict_feasible']=='True' else 'white')
        ax.set_ylabel(unit); ax.grid(alpha=.19); ax.spines[['top','right']].set_visible(False)
        if limit is not None:
            ax.axhline(limit,color='#6e7070',lw=1,ls=':',label=None)
    for ax in axs[1]:
        ax.set_xlabel('Offered load (requests/s)')
    qps=sorted({float(r['qps']) for part in groups.values() for r in part})
    axs[0,0].plot(qps,qps,ls=':',color='#777777',lw=1,label='Ideal offered load')
    for ax in axs[1]:
        ax.set_xticks(qps,[f'{q:g}' for q in qps],rotation=55,ha='right',fontsize=9)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,.94),frameon=False)
    fig.suptitle('EAGLE3 K5 on 2 H100s: Sustained 16K/128 Held-out Serving',fontsize=15,weight='bold')
    fig.text(.5,.005,'Circles and squares denote server starts. Open markers fail the primary gate. Each point uses 384 requests.',
             ha='center',fontsize=9)
    fig.subplots_adjust(top=.84,bottom=.17,wspace=.32,hspace=.15)
    save(fig,out,'03_heldout_qps')


def payload(rows,out):
    wanted=('eagle_native_events_retry','native_lifecycle_dflash','prefix_eagle_apc_matched',
            'prefix_eagle_off_matched')
    data=[r for r in rows if r['scope'] in wanted and r['median_nixl_payload_bytes']]
    if not data:
        return
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.7,3.8))
    for scope,label,color in ((wanted[0],'EAGLE3 K5','#2876a1'),(wanted[1],'DFlash K15','#1d8565')):
        part=sorted([r for r in data if r['scope']==scope],key=lambda r:int(r['case'][1:].split('k')[0]))
        xs=[int(r['case'][1:].split('k')[0]) for r in part]
        ys=[float(r['median_nixl_payload_bytes'])/1e9 for r in part]
        ax.plot(xs,ys,color=color,lw=1.5,label=label)
        for x,y,r in zip(xs,ys,part,strict=True):
            ax.scatter(x,y,edgecolor=color,facecolor=color if r['evidence']=='QUALIFIED_HOST_WINDOW' else 'white',zorder=3)
    ax.set(title='Native P/DV KV Import',xlabel='Input length (Ki tokens)',ylabel='NIXL payload (GB)')
    ax.legend(frameon=False); ax.grid(alpha=.18)
    apc=[r for name in wanted[2:] for r in data if r['scope']==name]
    if apc:
        vals=[float(r['median_nixl_payload_bytes'])/1e9 for r in apc]
        names=['Native APC ON' if r['scope']==wanted[2] else 'Native APC OFF' for r in apc]
        bx.bar(names,vals,color=['#7ea68f' if r['scope']==wanted[2] else '#849cb4' for r in apc],width=.62)
        for i,v in enumerate(vals): bx.text(i,v+.045,f'{v:.3f}',ha='center',fontsize=10)
        bx.set(title='Shared 8K Prefix Control',ylabel='NIXL payload (GB)',ylim=(0,max(vals)*1.2))
    fig.text(.5,-.045,'Open markers and the APC contrast are diagnostic. Payload bytes do not measure exposed latency.',
             ha='center',fontsize=9)
    fig.tight_layout()
    save(fig,out,'04_observed_kv_handoff')


def memory(rows,out):
    sources=(('eagle_native_events_retry','EAGLE3'),('dflash_context_probe','DFlash control'))
    labels=[]
    values=[]
    for scope,model in sources:
        for role in ('p','d'):
            part=[r for r in rows if r['scope']==scope and r['role']==role]
            if not part:
                continue
            labels.append(f'{model}\n{"Prefill" if role=="p" else "DV"}')
            mib=lambda n:int(n)/2**30
            weights=sum(mib(r['bytes']) for r in part if r['evidence']=='OBSERVED_DISTINCT_MODEL_STORAGE')
            kv=sum(mib(r['bytes']) for r in part if r['component']=='kv_allocation_config_sum')
            alloc=next((mib(r['bytes']) for r in part if r['component']=='after_graph_allocated_bytes'),None)
            values.append((weights,kv,alloc))
    if not values:
        return
    fig,ax=plt.subplots(figsize=(8,4))
    xs=range(len(values))
    a,b,c=zip(*values,strict=True)
    ax.bar(xs,a,.53,label='Distinct model storage',color='#476f8a')
    ax.bar(xs,b,.53,bottom=a,label='Configured KV tensors',color='#77a992')
    ax.scatter([x for x,y in zip(xs,c,strict=True) if y is not None],
               [y for y in c if y is not None],marker='D',color='#34383d',label='Allocator after capture',zorder=3)
    ax.set_xticks(list(xs),labels)
    ax.set(ylabel='GiB',title='Retained Model Storage and KV Allocation by Role')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,frameon=False)
    ax.set_ylim(0,max(max(x+y,z or 0) for x,y,z in values)*1.1)
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    save(fig,out,'05_role_memory')


def kernel_timeline(rows,out):
    if not rows or not rows[0].get('start_ns'):
        return
    groups=defaultdict(list)
    for r in rows:
        groups[r['scope'],r['role']].append(r)
    fig,ax=plt.subplots(figsize=(10.6,3.9))
    stage_colors={'P':'#4082a4','D':'#56a68a','V':'#b46b43'}
    used=set()
    for i,((scope,role),part) in enumerate(sorted(groups.items())):
        stages=defaultdict(list)
        for r in part:
            stages[r['stage']].append((int(r['start_ns'])/1e6,(int(r['end_ns'])-int(r['start_ns']))/1e6))
        for stage,windows in stages.items():
            ax.broken_barh(windows,(i-.30,.60),facecolors=stage_colors.get(stage,'#90979d'),edgecolors='none')
            used.add(stage)
    ax.set_yticks(range(len(groups)),[f'{"Native" if s.endswith("_native") else "Prefix exit"} · {"P" if r=="p" else "DV"}'
                                    for s,r in sorted(groups)])
    ax.invert_yaxis()
    ax.set(xlabel='Time from each capture excerpt start (ms)',xlim=(0,120),
           title='CUPTI Kernel Activity: Diagnostic Capture')
    handles=[Patch(facecolor=stage_colors[k],label=v) for k,v in
             (('P','Prefill'),('D','Draft'),('V','Verify')) if k in used]
    if used-stage_colors.keys():
        handles.append(Patch(facecolor='#90979d',label='Other kernel work'))
    ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.20),ncol=4,frameon=False)
    ax.grid(axis='x',alpha=.16); ax.set_axisbelow(True)
    fig.text(.5,-.09,'Independent excerpts. The observer exceeded the 5% gate. Do not interpret lane differences as a measured gain.',
             ha='center',fontsize=9)
    save(fig,out,'06_diagnostic_cuda_timeline')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    a=p.parse_args()
    out=a.results/'figures'
    out.mkdir()
    lifecycle(out)
    components(read_csv(a.results/'cuda_components.csv'),out)
    qps_curves(read_csv(a.results/'heldout_online_serving.csv'),out)
    payload(read_csv(a.results/'structural_phenomena.csv'),out)
    memory(read_csv(a.results/'memory_breakdown.csv'),out)
    kernel_timeline(read_csv(a.results/'gpu_activity_excerpt.csv'),out)


if __name__=='__main__':
    main()
