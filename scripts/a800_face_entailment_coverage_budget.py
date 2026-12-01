"""Bound how much query coverage a fixed-graph readout still needs."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.a800_face_entailment_scope import ROOT,ORACLE,PUBLIC,PAIRS,cohort,read,file_sha,atomic_json,matrices,hota,table


def first(values, threshold):
    eligible=np.flatnonzero(np.asarray(values)>=threshold)
    return int(eligible[0]) if len(eligible) else None


def run():
    master=read(ROOT/'full_seal.json')
    donor={r['folder']:r for r in read(ORACLE/'oracle_seal.json')['tasks']}
    totals=defaultdict(lambda:np.zeros((2,2,19)))
    remaining=defaultdict(list);origins=defaultdict(int)
    for c in cohort('full'):
        p,v,t=c['pair'],c['evaluated_video'],c['target']
        d=ROOT/p/v;assert file_sha(d/'sealed.json')==master['units'][str(d)]
        r=read(d/'sealed.json');indices={i for pair in r['edges'] for i in pair}
        names=[a['query_id'] for a in read(Path(c['temporal_queries']))['queries']]
        o=ORACLE/'oracle'/t/v
        assert file_sha(o/'bounds.json')==donor[str(o)]['bound']
        assert file_sha(o/'predictions_seal.json')==donor[str(o)]['pred']
        raw=matrices(Path(r['parent']['folder']));opt=matrices(o);bounds=read(o/'bounds.json')
        for i,q in enumerate(names):
            key=v+'+'+q
            limit=np.array(bounds[key]['stats'])
            if i in indices:
                totals[p]+=np.stack([opt[key],limit]);origins[p]+=1
            else:
                totals[p]+=np.stack([raw[key],raw[key]])
                diff=limit-raw[key]
                assert diff[0].min()>=-1e-6 and diff[1].max()<=1e-6
                remaining[p].append((key,opt[key]-raw[key],diff))
    refs=read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    scope=read(PUBLIC/'face_entailment_scope_20261201.json')['scopes']
    rows=[];data={}
    for p in PAIRS:
        realized,upper=totals[p];queries=remaining[p]
        delta=np.stack([x[2] for x in queries])
        dn=np.sort(delta[:,0,:],axis=0)[::-1]
        dd=np.sort(delta[:,1,:],axis=0)
        relaxation=np.stack([dn,dd],axis=1)
        relaxed=np.array([hota(upper)]+[hota(a) for a in upper+relaxation.cumsum(0)])
        assert (np.diff(relaxed)>=-1e-7).all()
        order=sorted(queries,key=lambda x:(-hota(realized+x[1]),x[0]))
        changes=np.stack([x[1] for x in order])
        actual=np.array([hota(realized)]+[hota(a) for a in realized+changes.cumsum(0)])
        assert np.all(actual<=relaxed+1e-7)
        for i,key in [(0,'GRAPH'),(-1,'ALL')]:
            assert abs(relaxed[i]-scope[key][p]['upper'])<1e-6
            assert abs(actual[i]-scope[key][p]['actual'])<1e-6
        start=refs[p]['reference']['100_SINGLE']['HOTA']
        details={}
        for gain in (15,20,35):
            low=first(relaxed,start+gain);high=first(actual,start+gain)
            details[str(gain)]=dict(necessary=low,constructed=high)
            rows.append([p,gain,origins[p],len(queries),low if low is not None else '超出全开放上界',
                         high if high is not None else '固定顺序未达到',relaxed[-1]-start])
        data[p]=dict(goals=details,upper=relaxed.tolist(),witness=actual.tolist(),graph=origins[p],outside=len(queries))
    name='face_entailment_coverage_budget_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=data,rows=rows,source=file_sha(ROOT/'full_seal.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 第一档和第二档精度目标还需覆盖多少个图外视频–表达',
        '【GT 事后诊断】假设所有图内表达均获理想修复，对图外表达再开放 k 个。必要数给出下界；另一列给出预先固定顺序的可实现 ORACLE 名单首次达到目标的 k。两界之间仍有不确定性。',
        table(['方向','目标增益','已开放图内数','图外总数','至少新增 k','诊断构造首次达标 k','全开放上界增益'],rows),
        '每个 k 的完整曲线与 k=0、全部开放两端的复算在机器文件中。放宽计算可在不同 IoU 阈值为分子和分母分别挑序列。由此得出的必要数可能偏低。可实现列使用官方固定框与身份，仍使用了 GT。该分析没有给生成进程提供具体序列优先级。[逐 k 曲线](face_entailment_coverage_budget_20261201.json) · [口径](face_entailment_coverage_budget_protocol_20261201.md)'])+'\n')


if __name__=='__main__':run()
