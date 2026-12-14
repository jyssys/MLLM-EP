"""Plot measured placement and proposal payloads. Do not invent an M0 arm."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch


def save(fig,folder,name):
    for ext in ('png','pdf'):
        fig.savefig(folder/f'{name}.{ext}',bbox_inches='tight',dpi=175)
    plt.close(fig)


def overview(folder):
    fig,ax=plt.subplots(figsize=(9.4,3.1))
    ax.set(xlim=(0,10),ylim=(0,4)); ax.axis('off')
    boxes=[(.35,'GPU 0 · Prefill + Verify','Target embedding\nTarget transformer and LM head','#e3eef9'),
           (6.6,'GPU 1 · Draft','Resident embedding\nDraft transformer and LM head','#e4f0e9')]
    for x,title,text,color in boxes:
        ax.add_patch(FancyBboxPatch((x,1.08),3.05,1.98,boxstyle='round,pad=.08',
                                    edgecolor='#53606b',facecolor=color,linewidth=1.25))
        ax.text(x+1.525,2.6,title,fontsize=11,weight='bold',ha='center')
        ax.text(x+1.525,1.8,text,fontsize=9.5,ha='center',va='center',linespacing=1.45)
    ax.annotate('',xy=(6.56,2.35),xytext=(3.49,2.35),arrowprops=dict(arrowstyle='->',lw=1.4,color='#276388'))
    ax.text(5.02,2.52,'Hidden features + token/control IDs',ha='center',fontsize=8.3)
    ax.annotate('',xy=(3.49,1.65),xytext=(6.56,1.65),arrowprops=dict(arrowstyle='->',lw=1.4,color='#276388'))
    ax.text(5.02,1.37,'Proposal token IDs',ha='center',fontsize=8.7)
    ax.text(5,3.63,'Existing Graph PV/D already performs local draft lookup',ha='center',fontsize=14,weight='bold')
    ax.text(5,.48,'Extra replication adds no new lookup path. No candidate runtime was needed.',
            ha='center',fontsize=9.5,color='#343941')
    save(fig,folder,'01_architecture')


def placement(rows,folder):
    models=list(dict.fromkeys(x['method'] for x in rows))
    roles=[(m,r) for m in models for r in ('target','draft')]
    roles=[(m,r) for m,r in roles if any(x['method']==m and x['role']==r for x in rows)]
    if not roles:
        return
    lookup={(x['method'],x['role'],x['component']):int(x['parameter_bytes'])/2**30 for x in rows}
    Emb=[lookup[m,r,'embedding'] for m,r in roles]
    head=[lookup[m,r,'lm_head'] for m,r in roles]
    fig,ax=plt.subplots(figsize=(8.6,3.8))
    ax.bar(range(len(roles)),Emb,label='Input embedding',color='#296995',width=.65)
    ax.bar(range(len(roles)),head,bottom=Emb,label='LM head',color='#67a88b',width=.65)
    for i,(e,h) in enumerate(zip(Emb,head,strict=True)):
        ax.text(i,e/2,f'{e:.3f}',ha='center',va='center',color='white',weight='bold')
        ax.text(i,e+h/2,f'{h:.3f}',ha='center',va='center',color='#143225',weight='bold')
    labels=[f'{"EAGLE3 K5" if m=="eagle3" else "DFlash K15"}\n{"PV · GPU 0" if r=="target" else "D · GPU 1"}'
            for m,r in roles]
    ax.set_xticks(range(len(roles)),labels)
    ax.set_ylabel('Resident parameter size (GiB)')
    ax.set_title('Measured Embedding and LM Head Placement',weight='bold')
    ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.0))
    ax.set_ylim(0,2.9); ax.spines[['top','right']].set_visible(False)
    save(fig,folder,'02_resident_weights')


def communication(rows,folder):
    rows=[r for r in rows if r.get('phase')=='all']
    if not rows:
        return
    fig,ax=plt.subplots(figsize=(8.8,3.9))
    names=[('target_hidden_feature_bytes','Target hidden features','#296995'),
           ('token_id_bytes','Outbound token IDs','#67a88b'),
           ('other_metadata_and_padding_bytes','Other control and padding','#e59748'),
           ('draft_to_verify_token_bytes','Proposal return','#8f72b4')]
    width=.18
    for j,(key,label,color) in enumerate(names):
        x=[i+(j-1.5)*width for i in range(len(rows))]
        ax.bar(x,[int(r[key]) for r in rows],width,label=label,color=color)
    ax.set_yscale('log')
    ax.set_xticks(range(len(rows)),[f'{"EAGLE3 K5" if r["method"]=="eagle3" else "DFlash K15"}\n'
                                    f'{int(r["proposal_calls"]):,} observed proposal calls' for r in rows])
    ax.set_ylabel('Payload bytes across observed calls (log scale)')
    ax.set_title('Graph PV/D Transfers Features, Not Embedding Vectors',weight='bold')
    ax.text(.5,.91,'Embedding vectors: 0 bytes in the audited packs',transform=ax.transAxes,
            ha='center',fontsize=10,style='italic')
    ax.grid(axis='y',alpha=.23); ax.set_axisbelow(True)
    ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.22))
    save(fig,folder,'03_proposal_payloads')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    a=p.parse_args()
    folder=a.results/'figures'
    folder.mkdir()
    overview(folder)
    with (a.results/'embedding_placement.csv').open() as f:
        placement(list(csv.DictReader(f)),folder)
    with (a.results/'communication_breakdown.csv').open() as f:
        communication(list(csv.DictReader(f)),folder)


if __name__=='__main__':
    main()
