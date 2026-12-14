"""Generate the measured Phase XII plots without filling unmeasured points."""

import argparse
from collections import defaultdict
import html
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from .closeout import rows


ALGS={'dflash':'DFlash K15','eagle3':'EAGLE3 K5'}
DC='#bf5b21'
VC='#255d9f'
GRAY='#a9b4c1'
HEAT=TwoSlopeNorm(vmin=-6,vcenter=0,vmax=10)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#17283c',
                     'grid.color':'#d9e2ec','grid.alpha':.65,'figure.dpi':120})


def save(fig,out,name,caption):
    for suffix in ('png','pdf'):
        fig.savefig(out/f'{name}.{suffix}',dpi=190,bbox_inches='tight',facecolor='white')
    (out/f'{name}.caption.txt').write_text(caption+'\n',encoding='utf-8')
    plt.close(fig)


def structure(out):
    from matplotlib.patches import FancyBboxPatch

    fig,ax=plt.subplots(figsize=(9.4,2.75),layout='constrained')
    ax.set(xlim=(0,10),ylim=(0,3));ax.axis('off')
    def box(x,y,w,h,label,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025,rounding_size=.09',
                                 fc=color,ec='#607f9c',lw=.85))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center')
    ax.text(.15,2.71,'Native P/DV serving',weight='bold')
    box(2.72,2.31,2.22,.63,'H100 1: Prefill','#eff3f8')
    box(6.14,2.31,3.45,.63,'H100 2: Draft then Verify','#e1eaf6')
    ax.annotate('',(6.12,2.61),(4.96,2.61),arrowprops=dict(arrowstyle='->',color=VC))
    ax.text(5.55,2.82,'NIXL KV',ha='center',fontsize=8)
    ax.text(.15,1.26,'Offline same-GPU replay',weight='bold')
    box(2.72,.33,6.87,1.39,'','#eef1f5')
    ax.text(6.16,1.53,'One H100 and one CUDA process',ha='center',fontsize=8)
    box(2.95,.56,3.08,.73,'Draft group B\nIndependent KV and graph pool','#fae8d8')
    box(6.26,.56,3.09,.73,'Verify group A\nIndependent KV and graph pool','#dce8f7')
    ax.text(6.16,.13,'Execute the two stages serially or concurrently',ha='center',fontsize=8)
    save(fig,out,'00_measured_execution_layout',
         'The top row shows the measured Native reference. The bottom row shows the implemented physical replay fixture. '
         'The fixture does not represent an online SISP deployment.')


def selected(r):
    return [x for x in r if x['run'].startswith('replay_matrix_') and x['mode']=='C_DV' and x.get('reduction_pct')]


def matrix_plot(data,out,context=False):
    groups=([f'{p}K' for p in (1,4,8,16,32)] if context else [1,2,4,8,16])
    axes=[1,2,4,8,16]
    fig,axs=plt.subplots(1,2,figsize=(10,3.85),layout='constrained',sharey=True)
    for ax,(a,name) in zip(axs,ALGS.items(),strict=True):
        arr=np.full((len(axes),len(groups)),np.nan)
        flags={}
        for x in selected(data):
            if x['algorithm']!=a:
                continue
            d,v=int(x['d_batch']),int(x['v_batch'])
            if context:
                if d!=v or x['case'].startswith(('mixed','longbench')):
                    continue
                nominal=next((k for k in (32,16,8,4) if f'_{k}k_' in x['case']),1)
                col=f'{nominal}K'
            else:
                if not x['case'].startswith('short_'):
                    continue
                col=v
            i,j=axes.index(d),groups.index(col)
            arr[i,j]=float(x['reduction_pct'])
            flags[i,j]=x['evidence'].startswith('QUALIFIED')
        image=ax.imshow(arr,cmap='RdBu',norm=HEAT,aspect='auto',interpolation='none')
        ax.set_title(name,loc='left'); ax.set_xticks(range(len(groups)),groups)
        ax.set_yticks(range(len(axes)),axes)
        ax.set_xlabel('Nominal prompt length' if context else 'Verify batch size')
        for (i,j),value in np.ndenumerate(arr):
            if np.isfinite(value):
                label=f'{value:+.1f}'+('†' if not flags[i,j] else '')
                if abs(value)<=2:
                    ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='#788ca4',linewidth=.8))
                ax.text(j,i,label,ha='center',va='center',color='white' if abs(value)>6.5 else '#13243b')
    axs[0].set_ylabel('Requests per stage' if context else 'Draft batch size')
    fig.colorbar(image,ax=axs,label='Reduction vs. standalone sum (%)',shrink=.8)
    fig.suptitle('Makespan by Prompt Length' if context else 'Makespan by Draft and Verify Batch Size')
    save(fig,out,'05_context_headroom' if context else '04_batch_headroom',
         'Default Native CUDA Graph offline replay on one H100. Draft submits first. Blank cells were not measured. '
         'Outlines mark practical ties within 2%. A dagger marks diagnostic evidence.')


def timeline(data,out):
    pair=next(x for x in selected(data) if x['case']=='short_1x1' and x['algorithm']=='eagle3')
    keep=defaultdict(list)
    with (out.parent/'concurrent_kernel_events.csv').open() as f:
        import csv
        for r in csv.DictReader(f):
            if r['run']==pair['run'] and r['case']==pair['case'] and r['mode'] in ('DV','C_DV') and r['repeat']=='0':
                start=int(r['offset_ns'])/1e6
                keep[r['mode'],r['role']].append((start,start+int(r['duration_ns'])/1e6))
    fig,ax=plt.subplots(figsize=(9.5,3.55),layout='constrained')
    labels=[]
    maximum=0.
    for i,(mode,role) in enumerate([('C_DV','V'),('C_DV','D'),('DV','V'),('DV','D')]):
        segs=keep[mode,role]
        if not segs:
            raise ValueError('The registered physical timeline is missing.')
        maximum=max(maximum,max(h for _,h in segs))
        ax.add_collection(LineCollection([[(l,i),(h,i)] for l,h in segs],colors=DC if role=='D' else VC,
                          linewidths=6,capstyle='butt'))
        labels.append(('Concurrent ' if mode=='C_DV' else 'Serial ')+('Draft' if role=='D' else 'Verify'))
    ax.set_xlim(0,maximum*1.02); ax.set_ylim(-.55,3.55); ax.set_yticks(range(4),labels)
    ax.axhline(1.5,color=GRAY,linewidth=.8); ax.grid(axis='x')
    ax.set_xlabel('Time from first labeled GPU kernel (ms)')
    ax.set_title('Actual Same-GPU Kernel Intervals | EAGLE3 K5, 1K, 1+1 Requests',loc='left')
    save(fig,out,'01_kernel_timeline',
         'CUPTI timestamps mark actual GPU kernels. Each serial or concurrent pair resets its time origin. '
         'Draft and Verify use independent request groups and CUDA graph pools. This is offline stage replay.')


def makespan(data,out):
    cases=['short_1x1','short_8x8','balanced_8k_2x2','long_32k_1x1']
    titles=['1K / 1+1','1K / 8+8','8K / 2+2','32K / 1+1']
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained',sharey=True)
    for ax,(alg,label) in zip(axs,ALGS.items(),strict=True):
        m={x['case']:x for x in selected(data) if x['algorithm']==alg}
        for i,c in enumerate(cases):
            if c not in m:
                continue
            one=m[c]
            for shift,col,key in ((-.18,GRAY,'measured_serial_ms'),(.18,VC,'concurrent_ms')):
                ax.bar(i+shift,float(one[key]),width=.33,color=col,
                       hatch='//' if not one['evidence'].startswith('QUALIFIED') else None)
            ax.text(i,float(one['measured_serial_ms'])+.12,f"{float(one['serial_reduction_pct']):+.1f}%",ha='center',fontsize=8)
        ax.set_title(label,loc='left'); ax.set_xticks(range(len(cases)),titles,rotation=12)
        ax.set_xlabel('Context / Draft+Verify requests'); ax.grid(axis='y')
    axs[0].set_ylabel('Median makespan (ms)')
    handles=[plt.Rectangle((0,0),1,1,color=GRAY,label='Measured serial'),
             plt.Rectangle((0,0),1,1,color=VC,label='Concurrent'),
             plt.Rectangle((0,0),1,1,fill=False,hatch='//',label='Diagnostic')]
    axs[1].legend(handles=handles,frameon=False,loc='upper left')
    fig.suptitle('Same Work, Measured Serial and Concurrent Execution')
    save(fig,out,'02_serial_vs_concurrent',
         'The same native Draft and Verify work runs on one H100. Each bar is a CUDA event median. '
         'Text shows reduction versus the faster observed serial order. This is not online latency.')


def resource(resource_rows,out):
    keys=[('sm_active_pct','SM active'),('sm_occupancy_pct','SM occupancy'),
          ('tensor_active_pct','Tensor Core active'),('hbm_bw_pct','HBM bandwidth')]
    selected_rows=[r for r in resource_rows if r['run'].startswith('replay_matrix_') and r['case']=='short_4x4'
                   and r['resource_evidence']=='ISOLATED_STAGE_WINDOW']
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.6),layout='constrained',sharey=True)
    for ax,(a,label) in zip(axs,ALGS.items(),strict=True):
        for offs,role,col in ((-.17,'D',DC),(.17,'V',VC)):
            for i,(key,_) in enumerate(keys):
                values=[float(r[key]) for r in selected_rows if r['algorithm']==a and r['role']==role and r[key]]
                if values:
                    ax.bar(i+offs,np.median(values),width=.32,color=col)
                    ax.scatter([i+offs]*len(values),values,s=9,color='#162331',alpha=.7)
        ax.set_title(label,loc='left'); ax.set_xticks(range(len(keys)),[x[1] for x in keys],rotation=14)
        ax.set_ylim(0,100); ax.grid(axis='y')
    axs[0].set_ylabel('GPM window (%)')
    axs[1].legend(handles=[plt.Rectangle((0,0),1,1,color=DC,label='Draft'),
                           plt.Rectangle((0,0),1,1,color=VC,label='Verify')],frameon=False)
    fig.suptitle('Isolated Stage Resource Use | 1K Context, 4 Requests')
    save(fig,out,'03_resource_utilization',
         'NVML GPM measures device-wide windows with only one stage active. Dots show sampled windows. '
         'Neither occupancy nor bandwidth alone identifies a causal bottleneck.')


def slowdown(data,out):
    fig,ax=plt.subplots(figsize=(6.4,4.15),layout='constrained')
    for a, marker,col in (('dflash','o',DC),('eagle3','^',VC)):
        values=[r for r in selected(data) if r['algorithm']==a and r['evidence']=='QUALIFIED_OFFLINE_PAIR']
        ax.scatter([float(r['draft_slowdown']) for r in values],[float(r['verify_slowdown']) for r in values],
                   c=col,marker=marker,label=ALGS[a],alpha=.7)
    ax.axhline(1,color=GRAY,linestyle='--');ax.axvline(1,color=GRAY,linestyle='--')
    ax.set(xlabel='Draft concurrent / standalone stage time',ylabel='Verify concurrent / standalone stage time',
           title='Draft and Verify Interference Under Concurrent Replay')
    ax.legend(frameon=False);ax.grid()
    save(fig,out,'06_stage_slowdown',
         'Each symbol represents a qualified pair with Draft-first submission. '
         'A stage can slow down while the combined makespan decreases.')


def frequency(data,out):
    labs=['i1k512','i4k256','i8k512','i16k128','i16k512','i32k128','longbench','mixed']
    titles=['1K/512','4K/256','8K/512','16K/128','16K/512','32K/128','LongBench','Mixed']
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharex=True,sharey=True)
    use=[x for x in data if x['scope'].split('/')[0] in ('native_dflash_shapes','native_eagle_shapes')
         and x['stage']=='FULL_VERIFY']
    bins=[(lambda n:n>=2,'At least 2',VC),(lambda n:n>=4,'At least 4','#8cafcd'),(lambda n:n>=8,'At least 8',DC)]
    for ax,(a,label) in zip(axs,ALGS.items(),strict=True):
        for i,(w,name) in enumerate(zip(labs,titles,strict=True)):
            rr=[r for r in use if r['algorithm']==a and r['workload']==w]
            total=sum(int(r['count']) for r in rr)
            if not total:
                continue
            for j,(test,lab,col) in enumerate(bins):
                v=100*sum(int(r['count']) for r in rr if test(int(r['batch'])))/total
                ax.barh(i+(j-1)*.19,v,height=.18,color=col,
                        hatch='//' if not rr[0]['evidence'].startswith('QUALIFIED') else None)
            ax.text(102,i,f'{total}',va='center',fontsize=8)
        ax.set_title(label,loc='left');ax.set_yticks(range(len(labs)),titles);ax.set_xlim(0,116)
        ax.set_xlabel('Share of full Verify batches (%)');ax.grid(axis='x')
    axs[0].invert_yaxis()
    axs[1].legend(handles=[plt.Rectangle((0,0),1,1,color=col,label=lab) for _,lab,col in bins],frameon=False)
    fig.suptitle('Native Serving Batch Sizes Bound Possible Request Splits')
    save(fig,out,'07_native_shape_frequency',
         'Each denominator is the number of complete full-K Verify batches in the Native trace. '
         'Hatched bars are diagnostic. These counts do not measure independent Draft and Verify readiness.')


def fragmentation(data,out):
    show=[x for x in data if x.get('intact_serial_ms') and x['run'].startswith('replay_fragment_')]
    if not show:
        return
    fig,ax=plt.subplots(figsize=(8.6,3.7),layout='constrained')
    cols=[(GRAY,'intact_serial_ms','Intact serial'),(DC,'split_serial_ms','Split serial'),
          (VC,'split_concurrent_ms','Split concurrent')]
    labels=[]
    for i,x in enumerate(show):
        labels.append(ALGS[x['algorithm']]+'\n'+x['shape'].capitalize())
        for j,(col,k,lab) in enumerate(cols):
            ax.bar(i+(j-1)*.24,float(x[k]),width=.22,color=col,label=lab if i==0 else None)
    ax.set_xticks(range(len(labels)),labels); ax.legend(frameon=False,ncol=3)
    ax.set_ylabel('Measured stage time (ms)');ax.grid(axis='y')
    ax.set_title('Splitting One Batch Can Cost More Than Overlap Saves',loc='left')
    save(fig,out,'08_batch_fragmentation',
         'Use the same fixed prompt groups. The two split pairs account for Draft and Verify once per group. '
         'The result is an offline GPU contrast, not a serving queue measurement.')


def native_active(data,out):
    data=[x for x in data if x['role']=='DV']
    if not data:
        return
    fig,ax=plt.subplots(figsize=(8,3.55),layout='constrained')
    for i,x in enumerate(data):
        d,v=float(x['draft_s']),float(x['verify_s'])
        w=float(x['window_s']);active=float(x['active_pct'])/100*w
        vals=[d,v,max(0.,active-d-v),max(0.,w-active)]
        total=0.
        for value,col,name in zip(vals,(DC,VC,GRAY,'#e8edf3'),('Pure Draft','Pure Verify','Other kernels','Kernel idle'),strict=True):
            pc=100*value/w
            ax.barh(i,pc,left=total,color=col,hatch='//' if x['evidence']!='QUALIFIED_PHYSICAL_PROFILE' else None,
                    label=name if i==0 else None,height=.55)
            total+=pc
    ax.set_yticks(range(len(data)),[ALGS[x['algorithm']]+'  '+x['workload'].replace('i','',1).replace('k','K/')
                                  for x in data]);ax.invert_yaxis()
    ax.set_xlabel('Share of the CUPTI capture window (%)'); ax.legend(frameon=False,ncol=2,loc='lower right')
    ax.set_title('Native P/DV Kernel Time on the DV GPU',loc='left')
    save(fig,out,'09_native_physical',
         'Kernel time is a union on the Native DV GPU. Other kernels include runtime and mixed work. '
         'Hatching marks failed physical qualification.')


def numeric_mode(data,out):
    data=[r for r in data if r['case'] in ('short_whole','medium_whole')]
    if not data:
        return
    fig,axs=plt.subplots(1,2,figsize=(9.8,3.9),layout='constrained',sharey=True)
    for ax,(a,label) in zip(axs,ALGS.items(),strict=True):
        for i,case in enumerate(('short_whole','medium_whole')):
            rec=next((r for r in data if (r['algorithm'],r['case'])==(a,case)),None)
            if not rec:
                continue
            for j,(kind,color) in enumerate((('default',VC),('invariant',DC))):
                for q,mode in enumerate(('serial','concurrent')):
                    pos=i+(j-.5)*.45+(q-.5)*.2
                    ax.bar(pos,float(rec[f'{kind}_{mode}_ms']),width=.18,color=color,
                           alpha=.45 if mode=='serial' else 1)
                ax.text(i+(j-.5)*.45,float(rec[f'{kind}_serial_ms'])+.4,
                        f"{float(rec[f'{kind}_reduction_pct']):+.1f}%",ha='center',fontsize=8)
        ax.set_title(label,loc='left'); ax.set_xticks([0,1],['1K / 8+8','8K / 4+4']);ax.grid(axis='y')
    axs[0].set_ylabel('Median makespan (ms)');axs[1].set_ylim(bottom=0)
    axs[1].legend(handles=[plt.Rectangle((0,0),1,1,color=VC,label='Default'),
        plt.Rectangle((0,0),1,1,color=DC,label='Batch-invariant'),
        plt.Rectangle((0,0),1,1,color=GRAY,alpha=.45,label='Serial, light')],frameon=False,ncol=1)
    fig.suptitle('The Batch-Invariant Gain Does Not Beat Default Serial Execution')
    save(fig,out,'10_numerical_mode',
         'Independent offline starts use the same prompt fixtures. Text gives the reduction from each mode’s own serial control. '
         'The default and batch-invariant modes can use different kernels.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables',type=Path,required=True)
    a=p.parse_args()
    out=a.tables/'figures';out.mkdir()
    data=rows(a.tables/'overlap_headroom.csv')
    structure(out)
    timeline(data,out)
    makespan(data,out)
    resource(rows(a.tables/'dv_resource_profile.csv'),out)
    matrix_plot(data,out)
    matrix_plot(data,out,context=True)
    slowdown(data,out)
    frequency(rows(a.tables/'serving_shape_distribution.csv'),out)
    fragmentation(rows(a.tables/'batch_fragmentation.csv'),out)
    native_active(rows(a.tables/'native_physical.csv'),out)
    numeric_mode(rows(a.tables/'numerical_mode_comparison.csv'),out)
    text=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Phase XII evidence</title>',
          '<style>body{font:16px system-ui;max-width:960px;margin:2rem auto;color:#15283b}img{max-width:100%}</style>',
          '<h1>Phase XII: Measured D/V overlap evidence</h1>']
    for f in sorted(out.glob('*.caption.txt')):
        stem=f.name.removesuffix('.caption.txt')
        text.append(f'<details open><summary>{html.escape(stem.replace("_"," "))}</summary><figure>'
                    f'<img src="{stem}.png" alt="{html.escape(stem)}"><figcaption>'
                    f'{html.escape(f.read_text().strip())} <a href="{stem}.pdf">PDF</a></figcaption></figure></details>')
    (out/'index.html').write_text('\n'.join(text)+'</html>\n',encoding='utf-8')


if __name__ == '__main__':
    main()
