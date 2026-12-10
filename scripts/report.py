"""Regenerate paper table means and analytical figures from run-level CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--holdout', type=Path, default=ROOT/'results_holdout')
    p.add_argument('--noisy', type=Path, default=ROOT/'experiments/noisy_anchor')
    p.add_argument('--out', type=Path, default=ROOT/'reproduced/report')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    def load(stem): return pd.read_csv(a.holdout/(stem+'_raw.csv'))
    def combine(parts): return pd.concat([frame.assign(paper_regime=name) for name,frame in parts],ignore_index=True)
    mental = combine([('Primary',load('mental_health_primary')),('Semantic shift',load('mental_health_shift'))])
    pub = load('public_trace_replay')
    cross = combine([('4-domain primary',load('cross_domain_primary')),('Semantic shift',load('cross_domain_shift')),('Running replay',pub[pub.dataset=='running-example']),('Regular replay',pub[pub.dataset=='correlation-mining'])])
    semantic = ['Process-aware','PRO-ACT-S','PRO-ACT-H']
    keys = ['paper_regime','method']; metrics = ['f1','apcr','adi']
    mental[mental.method.isin(semantic)].groupby(keys,sort=False)[metrics].mean().to_csv(a.out/'table4.csv')
    cross[(~cross.paper_regime.isin(['Running replay','Regular replay'])) | cross.method.isin(semantic)].groupby(keys,sort=False)[metrics].mean().to_csv(a.out/'table5.csv')
    cross[cross.method.isin(semantic)].groupby(keys,sort=False)[['dfg_jsd','variant_jsd','bottleneck_spearman']].mean().to_csv(a.out/'table6.csv')
    load('ablation').groupby('variant',sort=False)[metrics].mean().to_csv(a.out/'table7.csv')
    cov = load('semantic_coverage')
    raw = pd.read_csv(a.noisy/'noisy_anchor_raw.csv')
    styles = {'Process-aware':('#777777','--','s'),'PRO-ACT-S':('#D55E00','-.','^'),'PRO-ACT-H':('#0072B2','-','o')}
    def draw(ax, frame, xkey, metric, multiplier=1):
        for method,(color,ls,marker) in styles.items():
            g = frame[frame.method==method].groupby(xkey)[metric].agg(['mean','std','count'])
            x=g.index.to_numpy(float)*multiplier; y=g['mean'].to_numpy(); err=t.ppf(.975,g['count']-1)*g['std']/np.sqrt(g['count'])
            lower=np.maximum(0,y-err); upper=np.minimum(1,y+err) if metric=='f1' else y+err
            ax.plot(x,y,label=method,color=color,ls=ls,marker=marker); ax.fill_between(x,lower,upper,color=color,alpha=.12); ax.grid(alpha=.2)
    plt.rcParams.update({'pdf.fonttype':42,'font.size':9})
    fig,ax=plt.subplots(figsize=(6,3.8)); draw(ax,cov,'anchor_coverage','f1',100); ax.set(xlabel='Reliable anchor coverage (%)',ylabel='Pairwise F1'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(a.out/'figure3.pdf'); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.7),sharex=True,sharey='row')
    for j,(mode,title) in enumerate([('record','A. Incorrect event anchors'),('episode','B. Episode-token reuse')]):
        axes[0,j].set_title(title)
        for i,(metric,label) in enumerate([('f1','Pairwise F1'),('cor','Collapsed-obligation rate (COR)')]):
            ax=axes[i,j]; draw(ax,raw[raw['mode']==mode],'rate',metric); ax.set_ylabel(label); ax.set_xticks([0,1,2,5,10]);
        axes[1,j].set_xlabel('Target corruption (%)')
    handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False); fig.tight_layout(rect=(0,.08,1,1)); fig.savefig(a.out/'figure4.pdf'); plt.close(fig)

if __name__=='__main__': main()
