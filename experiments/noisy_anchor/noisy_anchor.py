"""Sensitivity test. Usage: python noisy_anchor.py /path/to/proact_final_artifact [output_dir]"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(sys.argv[1]).resolve(); OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'src'))
from run_experiments import _observed_test_frame
from proact_icpm.generators import generate_mental_health, DEFAULT_COMPATIBILITY as COMP
from proact_icpm.algorithms import train_transition_model, proact_semantic, proact_hybrid, process_model_greedy
from proact_icpm.metrics import partition_metrics
LEVELS=(0,1,2,5,10); SEEDS=range(23000,23020)
PARAMS=dict(entities_per_domain=20,anchor_coverage=.85,boundary_recall=.98,false_boundary_rate=.002)

def corrupt(events, mode, rate, seed):
    rng=np.random.default_rng(seed+(100000 if mode=='record' else 200000))
    out=events.copy(); anchored=events[events.anchor.notna()]
    groups={ent:{case:g.anchor.iloc[0] for case,g in eg.groupby('true_case_id')} for ent,eg in anchored.groupby('entity_id')}
    assert all(g.anchor.nunique()==1 for _,g in anchored.groupby('true_case_id'))
    assert anchored.groupby(['entity_id','anchor']).true_case_id.nunique().max()==1
    eligible=[i for i,r in anchored.iterrows() if len(groups[r.entity_id])>1]
    if mode=='record':
        units=list(eligible); denominator=len(anchored)
    else:
        units=[(ent,case) for ent,gg in groups.items() if len(gg)>1 for case in gg]; denominator=sum(map(len,groups.values()))
    u=rng.random(); perm=rng.permutation(len(units)); n=int(np.floor(rate*denominator/100+u)); assert n<=len(units)
    chosen=[units[j] for j in perm[:n]]
    if mode=='record':
        targets={i:rng.choice([a for c,a in groups[events.at[i,'entity_id']].items() if c!=events.at[i,'true_case_id']]) for i in units}
        for i in chosen: out.at[i,'anchor']=targets[i]
    else:
        targets={(ent,c):rng.choice([a for cc,a in groups[ent].items() if cc!=c]) for ent,c in units}
        for ent,c in chosen:
            mask=(events.entity_id==ent)&(events.true_case_id==c)&events.anchor.notna()
            out.loc[mask,'anchor']=targets[ent,c]
    changed=int((out.loc[anchored.index,'anchor']!=anchored.anchor).sum())
    assert out.anchor.notna().equals(events.anchor.notna())
    mixed=int((out.dropna(subset=['anchor']).groupby(['entity_id','anchor']).true_case_id.nunique()>1).sum())
    return out,dict(changed_units=n,total_units=denominator,wrong_record_fraction=changed/len(anchored),mixed_anchor_groups=mixed)

def evaluate():
    model=train_transition_model(generate_mental_health(seed=71,**{**PARAMS,'entities_per_domain':48}))
    rows=[]
    for seed in SEEDS:
        e=generate_mental_health(seed=seed,**PARAMS)
        pa=process_model_greedy(_observed_test_frame(e),model)
        for mode in ('record','episode'):
            for rate in LEVELS:
                x,meta=corrupt(e,mode,rate,seed); obs=_observed_test_frame(x); assert 'true_case_id' not in obs
                for name,p in [('Process-aware',pa),('PRO-ACT-S',proact_semantic(obs,COMP)),('PRO-ACT-H',proact_hybrid(obs,COMP,model))]:
                    rows.append(dict(seed=seed,mode=mode,rate=rate,method=name,**meta,**partition_metrics(e.true_case_id,p)))
        print(seed,flush=True)
    return pd.DataFrame(rows)

def plot(raw):
    metrics=['f1','cor','precision','recall','apcr','dar','adi','wrong_record_fraction','mixed_anchor_groups']
    rows=[]
    for (mode,rate,method),g in raw.groupby(['mode','rate','method']):
        row=dict(mode=mode,rate=rate,method=method,n=len(g),realized_unit_rate=100*g.changed_units.sum()/g.total_units.sum())
        for m in metrics:
            v=g[m]; row[m]=v.mean(); row[m+'_ci']=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        rows.append(row)
    summary=pd.DataFrame(rows); summary.to_csv(OUT/'noisy_anchor_summary.csv',index=False)
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    styles={'Process-aware':('gray','--','s'),'PRO-ACT-S':('#D55E00','-.','^'),'PRO-ACT-H':('#0072B2','-','o')}
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.7),sharex=True)
    for j,mode in enumerate(('record','episode')):
        for i,(metric,ylabel) in enumerate([('f1','Pairwise F1'),('cor','Collapsed-obligation rate (COR)')]):
            ax=axes[i,j]
            for method,(color,ls,marker) in styles.items():
                d=summary[(summary['mode']==mode)&(summary.method==method)].sort_values('rate'); x=d.rate.to_numpy(); y=d[metric].to_numpy(); err=d[metric+'_ci'].to_numpy()
                ax.plot(x,y,label=method,color=color,ls=ls,marker=marker,ms=4,lw=1.4); ax.fill_between(x,np.maximum(0,y-err),np.minimum(1,y+err) if metric=='f1' else y+err,color=color,alpha=.12,linewidth=0)
            ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.23); ax.set_xticks(LEVELS)
            if i==0: ax.set_title('A. Incorrect event anchors' if j==0 else 'B. Episode-token reuse',loc='left',fontweight='bold')
            else: ax.set_xlabel('Target corruption (%)')
    for i in range(2):
        lo=min(ax.get_ylim()[0] for ax in axes[i]); hi=max(ax.get_ylim()[1] for ax in axes[i])
        for ax in axes[i]: ax.set_ylim(lo,hi)
    handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.015)); fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig(OUT/'noisy_anchor_robustness.pdf',bbox_inches='tight'); fig.savefig(OUT/'noisy_anchor_robustness.png',dpi=300,bbox_inches='tight'); plt.close(fig)

if __name__=='__main__':
    raw=evaluate(); raw.to_csv(OUT/'noisy_anchor_raw.csv',index=False); plot(raw)
