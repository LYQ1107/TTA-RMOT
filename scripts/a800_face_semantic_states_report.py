"""Evaluate sealed state forecasts and measure ontology coverage independently of inference."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from flex_uda.active.semantic_states import dictionary,select
from scripts.a800_face_semantic_states import ROOT,GRAPH,MODES,PAIRS,cohort,read,atomic_json,file_sha,subset_metadata,mask_from_seal
from scripts.a800_face_entailment_report import official_part,matrices,labels,hota,full_metrics,table,ci,PUBLIC


def unit(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    rc=read(ROOT/p/v/'sealed.json');assert rc['gt']==0
    md=subset_metadata(t,v);_,truth=labels(md,t,v);ix=rc['parsed']
    base=mask_from_seal(Path(rc['parent']['folder']),md)[ix];y=truth[ix]
    tokens=read(GRAPH/p/v/'sealed.json')['descriptions']
    tags=[frozenset(tokens[i]['predicates']) for i in ix]
    data=Counter(units=1,queries=rc['total'],parsed=len(ix),single_n=rc['single'],union_n=rc['union'],
                 calls=rc['calls'],base_errors=int((y!=base).sum()),cells=y.size,positives=int(y.sum()),wall=rc['seconds'])
    for use_union,m in [(False,'single'),(True,'union')]:
        states=dictionary(tags,use_union);assert len(states)==rc[m]
        # Exact nearest achievable state in Hamming distance for each fixed GT label column.
        optimum=select(states,y.astype(float))
        diff=optimum!=y;data[m+'_oracle_errors']=int(diff.sum())
        data[m+'_exact_people']=int((~diff.any(axis=0)).sum())
    data['people']=y.shape[1]
    hist=rc['hist']
    data['w']=hist[-1]['next'] if hist else .5
    for h in hist:
        data['checks']+=h['n'];data['base_brier']+=h['base'];data['state_brier']+=h['state']
    outputs={}
    for task in [dict(rc['parent'],method='PARENT'),*rc['tasks']]:
        f=Path(task['folder']);bits=mask_from_seal(f,md)[ix]
        outputs[task['method']]=(task,sum(matrices(f).values()),int((bits!=y).sum()))
    return p,v,data,outputs


def run():
    official_part(ROOT/'full_seal.json',ROOT/'official.json')
    with ProcessPoolExecutor(10) as ex:units=list(ex.map(unit,cohort('full')))
    old=read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    rows=[];coverage=[];intervals=[];output={}
    for p in PAIRS:
        sub=[r for r in units if r[0]==p];data=sum([u[2] for u in sub],Counter())
        vals={};per={};errors={}
        for m in ('PARENT',*MODES):
            stats=defaultdict(lambda:np.zeros((2,19)))
            for _,v,_,r in sub:stats[v.rsplit('_c',1)[0]]+=r[m][1]
            per[m]=np.stack([stats[k] for k in sorted(stats)])
            vals[m]=full_metrics([r[3][m][0] for r in sub])
            assert abs(vals[m]['HOTA']-hota(per[m].sum(0)))<1e-7
            errors[m]=sum(u[3][m][2] for u in sub)
        assert errors['PARENT']==data['base_errors'] and errors['UNION']>=data['union_oracle_errors']
        h={m:d['HOTA'] for m,d in vals.items()};ref=old[p]['reference']
        rows.append([p,*[h[m] for m in ('PARENT',*MODES)],h['RECURSIVE']-h['PARENT'],
            h['RECURSIVE']-max(ref[k]['HOTA'] for k in ('25_SINGLE','25_FACE','25_POOLED')),
            h['RECURSIVE']-ref['100_SINGLE']['HOTA'],h['RECURSIVE']-ref['100_FACE']['HOTA']])
        coverage.append([p,data['parsed'],data['queries'],data['single_n']/len(sub),data['union_n']/len(sub),
            data['base_errors'],data['single_oracle_errors'],data['union_oracle_errors'],errors['UNION'],
            data['union_oracle_errors']/data['cells'],data['union_exact_people']/data['people']])
        ci95={}
        if p not in ('C2','C5'):
            n=len(per['PARENT'])
            ix=np.random.RandomState(0).randint(n,size=(2000,n))
            for m in ('ONE','UNION','RECURSIVE'):
                a=np.array([hota(s) for s in per[m][ix].sum(1)])
                b=np.array([hota(s) for s in per['PARENT'][ix].sum(1)])
                ci95[m]=np.quantile(a-b,[.025,.975]).tolist()
        intervals.append([p,*[ci(ci95.get(m)) for m in ('ONE','UNION','RECURSIVE')]])
        output[p]=dict(metrics=vals,stats=data,errors=errors,ci=ci95)
    rows.append(['六向等权',*np.mean([r[1:] for r in rows],axis=0).tolist()])
    name='face_semantic_states_20261201';m=rows[-1]
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,directions=output,seal=file_sha(ROOT/'full_seal.json'),
                                           official=file_sha(ROOT/'official.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 衣着与位置状态的完整跟踪效果',
        f'148 个方向–视频、3,506 条视频–表达、25% 配额。相容并集 HOTA {m[3]:.5f}，递归读出 {m[5]:.5f}。'
        f'递归相对父方法 {m[8]:+.5f}，相对同费、满费单框、满费双视野 {m[9]:+.3f}/{m[10]:+.3f}/{m[11]:+.3f}。',
        table(['方向','父','单状态','相容并集','最多一句','递归','递归排/父人数','父排/递归人数','递归减父','减最强同费','减满费单框','减满费双视野'],rows),
        table(['方向','已解析','查询总数','单状态/视频','并集状态/视频','父误格','理想单状态误格','理想并集误格','实际并集误格','理想并集误格率','可精确表示的身份–帧比'],coverage),
        table(['方向','单状态减父','并集减父','递归减父'],intervals),
        '理想误格只在封存后用官方逐帧一对一候选匹配计算。可能状态的质量上限与学生从图像里选对状态是两件事。跨源复用同一 GT，Sports 按同一原视频聚类，KITTI 只有四个视频。公共付费问答照计，新增教师问答为零。全部为开发集结果。[官方分数与审计](face_semantic_states_20261201.json) · [预登记](face_semantic_states_protocol_20261201.md)'])+'\n')


if __name__=='__main__':run()
