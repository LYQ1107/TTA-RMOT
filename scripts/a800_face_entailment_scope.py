"""Offline bound on corrections confined to registered query-graph endpoints."""
from collections import defaultdict,Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.a800_face_entailment import ROOT,cohort,read,file_sha,atomic_json,PAIRS
from scripts.a800_face_measurement_tables import PUBLIC,table
from scripts.a800_face_predicate_ceiling import ROOT as ORACLE,matrices,hota

SCOPES=('NONE','EQUIVALENT','STRICT','GRAPH','ALL')


def run():
    raw=read(ROOT/'full_seal.json');truth=read(ORACLE/'oracle_seal.json')
    official=read(ORACLE/'official.json')
    assert official['parent']==file_sha(ORACLE/'oracle_seal.json')
    hashes={a['folder']:a for a in truth['tasks']}
    target={}
    ref=read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    measured=read(PUBLIC/'face_entailment_20261201.json')['directions']
    summed=defaultdict(lambda:np.zeros((2,2,19)));counts=Counter()
    for c in cohort('full'):
        p,v,t=c['pair'],c['evaluated_video'],c['target']
        d=ROOT/p/v;assert raw['units'][str(d)]==file_sha(d/'sealed.json');s=read(d/'sealed.json')
        path=ORACLE/'oracle'/t/v
        if str(path) not in target:
            meta=hashes[str(path)]
            assert file_sha(path/'bounds.json')==meta['bound'] and file_sha(path/'predictions_seal.json')==meta['pred']
            target[str(path)]=(matrices(path),read(path/'bounds.json'))
        oracle,bounds=target[str(path)]
        parent=matrices(Path(s['parent']['folder']))
        qs=[q['query_id'] for q in read(Path(c['temporal_queries']))['queries']]
        descriptors=[r['predicates'] for r in s['descriptions']]
        endpoints={k:set() for k in SCOPES};endpoints['ALL']=set(range(len(qs)))
        for i,j in s['edges']:
            typ='EQUIVALENT' if descriptors[i]==descriptors[j] else 'STRICT'
            endpoints[typ].update((i,j));endpoints['GRAPH'].update((i,j))
        for scope,selected in endpoints.items():
            counts[p,scope]+=len(selected)
            for i,q in enumerate(qs):
                key=v+'+'+q
                if i in selected:
                    actual=oracle[key];upper=np.array(bounds[key]['stats'])
                else:
                    actual=upper=parent[key]
                summed[p,scope]+=np.stack([actual,upper])
    rows=[];data={}
    for m in SCOPES:
        data[m]={};deltas=[];upper_values=[]
        for p in PAIRS:
            a,b=map(hota,summed[p,m]);assert a<=b+1e-7
            single=ref[p]['reference']['100_SINGLE']['HOTA']
            deltas.append(b-single);upper_values.append(b)
            data[m][p]=dict(queries=counts[p,m],actual=a,upper=b,gap=b-single)
            if m=='NONE':assert abs(a-measured[p]['metrics']['PARENT']['HOTA'])<1e-7
        rows.append([m,sum(counts[p,m] for p in PAIRS),*deltas,np.mean(deltas),np.mean(upper_values)])
    name='face_entailment_scope_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(scopes=data,rows=rows,parent=file_sha(ROOT/'full_seal.json'),
        oracle=file_sha(ORACLE/'oracle_seal.json')))
    fig,ax=plt.subplots(1,2,figsize=(10.3,4.2))
    pairs=list(PAIRS);x=np.arange(len(pairs));w=.25
    for j,mode in enumerate(('PARENT','STRICT','RECURSIVE')):
        y=[measured[p]['metrics'][mode]['HOTA']-ref[p]['reference']['100_SINGLE']['HOTA'] for p in pairs]
        ax[0].bar(x+(j-1)*w,y,w,label=mode.title(),color=['#888395','#287f8a','#d28a39'][j])
    ax[0].axhline(0,color='#444',lw=.8);ax[0].set_xticks(x,pairs);ax[0].legend(frameon=False,fontsize=8)
    ax[0].set_title('25% budget, official HOTA',loc='left');ax[0].set_ylabel('Difference from full-budget single-crop KD')
    for m,style in [('NONE','o'),('GRAPH','D'),('ALL','_')]:
        ax[1].scatter(x,[data[m][p]['gap'] for p in pairs],marker=style,s=65,label={'NONE':'Fixed parent','GRAPH':'Graph endpoint upper bound','ALL':'All queries upper bound'}[m])
    ax[1].axhline(15,color='#777',ls=':',label='First target (+15)')
    ax[1].set_xticks(x,pairs);ax[1].set_title('Offline ceiling with fixed MOT',loc='left');ax[1].legend(frameon=False,fontsize=8)
    for a in ax:
        a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
    fig.tight_layout();fig.savefig(PUBLIC/(name+'.png'),dpi=160);plt.close(fig)
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 查询关系读出仍能覆盖多少误差',
        '【使用 GT 的事后上界】下面的差值均为各方向数学放宽上界减满预算单框普通蒸馏。每个窗口的闭式读出只允许改变指定表达；保持其它表达与父方法完全一致。',
        '![]('+name+'.png)',table(['可改表达','覆盖序列','C1','C2','C3','C4','C5','C6','六向平均差','平均上界 HOTA'],rows),
        '实际可实现的 IoU 0.5 一对一诊断预测与更宽松的理论上界分列于机器表。上界包含所有符合条件表达的全部候选，任何具体保序算法只能触达其中一部分。新问题改变原学生在未覆盖表达上的决定时，应重新计算界限。[全部数值](face_entailment_scope_20261201.json) · [完整实测](face_entailment_20261201.md) · [事后诊断登记](face_entailment_scope_protocol_20261201.md)'])+'\n')


if __name__=='__main__':run()
