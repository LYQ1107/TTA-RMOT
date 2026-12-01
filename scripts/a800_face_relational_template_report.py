"""Separate GT-free fixed-count selections from offline evaluation of relational templates."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys

import numpy as np
from scripts.a800_face_relational_template import (ROOT, WORD, PUBLIC, NAMES, PAIRS, probe, read,
    file_sha, atomic_json, generation_guard, top, table)

SL=('ALL','INDEPENDENT','SUPPORTED','NO_HISTORY')


@lru_cache(None)
def frame_index():
    return {q['id']:(f,q) for f in probe()['frames'] for q in f['queries']}


@lru_cache(None)
def answers():
    f=WORD/'answer_bank.json'
    assert file_sha(f)==read(WORD/'ledger.json')['answer_bank.json']
    return read(f)


def lock_counts():
    guard=generation_guard()
    master=read(ROOT/'full_seal.json')
    donor=read(WORD/'count_seal.json')
    out={}
    for k,h in master['units'].items():
        path=ROOT/(k+'.json')
        assert file_sha(path)==h
        records=read(path)['dense']
        if not records:
            continue
        d=WORD/'count'/(k+'.json')
        assert file_sha(d)==donor['seals'][k]
        sel={x['key']:x['indices'][0] for x in read(d) if x['view']=='CROP'}
        sets=[]
        for item in records:
            key=item['key']
            f,_=frame_index()[key]
            ids=np.array(f['track_ids'])
            old,bought=np.array(item['flags'],bool).T
            free=~(old|bought)
            scores=np.array(item['score'])
            allsets={}
            for sl,mask in [('ALL',np.ones(len(ids),bool)),('INDEPENDENT',free),
                            ('SUPPORTED',free & item['supported']),('NO_HISTORY',free & ~np.bool_(item['supported']))]:
                ix=np.flatnonzero(mask)
                count=sum(mask[sel[key]].tolist()) if sel[key] else 0
                chosen=[ix[top(s,ids[ix],count)].tolist() for s in scores[ix].T]
                if sl=='ALL':
                    assert chosen==item['rank']
                allsets[sl]=dict(ix=ix.tolist(),k=count,chosen=chosen)
            sets.append(dict(key=key,sub=allsets))
        dest=ROOT/'count'/(k+'.json')
        dest.parent.mkdir(exist_ok=True,parents=True)
        atomic_json(dest,sets)
        out[k]=file_sha(dest)
    assert not guard
    atomic_json(ROOT/'count_seal.json',dict(files=out,parent=file_sha(ROOT/'full_seal.json'),gt=len(guard)))


def video(job):
    from scripts.a800_face_stay_switch_analysis import labels,subset_metadata
    from scripts.analyze_pf_full_offline import auroc
    key,h,ch=job
    p,v=key.split('/')
    target=PAIRS[p][1]
    pred=ROOT/(key+'.json')
    assert file_sha(pred)==h
    out=read(pred)
    md=subset_metadata(target,v)
    obs,y=labels(md,target,v)
    addr={tuple(x):i for i,x in enumerate(obs)}
    qi={r['expression_id']:i for i,r in enumerate(md['episodes'])}
    score=defaultdict(lambda:np.zeros((len(NAMES),9)))
    cov=Counter(all_paid=len(out['paid']))
    for a in out['paid']:
        fresh=not a['seen']
        cov.update(first=int(fresh),supported_first=int(fresh and a['supported']))
        if fresh and a['supported']:
            s=np.array(a['score'])
            truth=y[a['q'],addr[a['f'],a['tr']]]
            m=score['PAID_SUPPORTED']
            m[:,0]+=1
            m[:,1]+=(s-truth)**2
            m[:,2]+=(s-a['answer'])**2
    if ch:
        path=ROOT/'count'/(key+'.json')
        assert file_sha(path)==ch
        subs=read(path)
        for a,b in zip(out['dense'],subs,strict=True):
            k=a['key']
            assert k==b['key']
            f,q=frame_index()[k]
            ids=np.array(f['track_ids'])
            lab=y[qi[q['query']],[addr[f['t'],tr] for tr in ids]]
            teacher=np.array(answers()[k])
            scores=np.asarray(a['score'])
            for sl,subset in b['sub'].items():
                ix=np.array(subset['ix'],int)
                if not ix.size:
                    continue
                z=scores[ix]
                yy=lab[ix]
                m=score[sl]
                m[:,0]+=ix.size
                m[:,1]+=((z-yy[:,None])**2).sum(0)
                m[:,2]+=((z-teacher[ix,None])**2).sum(0)
                m[:,6]+=subset['k']
                m[:,7]+=[sum(lab[s]) for s in subset['chosen']]
                m[:,8]+=1
                if 0<yy.sum()<len(ix):
                    m[:,3]+=1
                    m[:,4]+=[auroc(col,yy) for col in z.T]
                    m[:,5]+=[yy[np.lexsort((ids[ix],-col))[0]] for col in z.T]
    return key,{k:x.tolist() for k,x in score.items()},cov


def evaluate():
    cs=read(ROOT/'count_seal.json')
    assert cs['parent']==file_sha(ROOT/'full_seal.json') and cs['gt']==0
    jobs=[(k,h,cs['files'].get(k)) for k,h in read(ROOT/'full_seal.json')['units'].items()]
    frame_index()
    answers()
    with ProcessPoolExecutor(10) as pool:
        result=list(pool.map(video,jobs))
    metrics=[('GT Brier',1,0),('teacher Brier',2,0),('AUROC',4,3),('R@1',5,3),('fixed TP fraction',7,6)]
    coverage,rows,ci,gate=[],[],[],{}
    zero=np.zeros((len(NAMES),9))
    for p in PAIRS:
        used=[(k.split('/')[1],s,c) for k,s,c in result if k.split('/')[0]==p]
        cost=sum((Counter(c) for _,s,c in used),Counter())
        coverage.append([p,cost['all_paid'],cost['first'],cost['supported_first']])
        for sl in ('PAID_SUPPORTED',*SL):
            groups=defaultdict(list)
            for v,s,c in used:
                if sl in s:
                    groups[v.rsplit('_c',1)[0]].append(np.array(s[sl]))
            if not groups:
                continue
            x=np.stack([sum(g) for g in groups.values()])
            a=x.sum(0)
            draws=np.random.RandomState(0).randint(len(x),size=(2000,len(x)))
            for i,name in enumerate(NAMES):
                n,g,t,m,auc,r1,s,tp,l=a[i]
                rows.append([p,sl,name,int(n),g/n,t/n,int(m),auc/m if m else None,r1/m if m else None,int(s),int(tp),int(l)])
                for other in (['MEAN','OTHER','HALF','SHAM'] if name=='ADAPT' else ['MEAN']):
                    j=NAMES.index(other)
                    for met,num,den in metrics:
                        d=x[:,i,den]
                        if not d.sum():
                            continue
                        delta=x[:,i,num]-x[:,j,num]
                        lo=hi=None
                        if p not in ('C2','C5') and sum(d>0)>1:
                            dd=d[draws].sum(1)
                            lo,hi=np.percentile(delta[draws].sum(1)[dd>0]/dd[dd>0],[2.5,97.5]).tolist()
                        ci.append([p,sl,name,other,met,delta.sum()/d.sum(),lo,hi])
            if sl=='INDEPENDENT':
                base,other=a[NAMES.index('MEAN')],a[NAMES.index('OTHER')]
                gate[p]=bool(other[1]<base[1] and other[3]>0 and other[4]>base[4] and other[7]>base[7])
    ok=sum(gate.values())>=3 and (gate['C3'] or gate['C4'])
    name='face_relational_template_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,ci=ci,coverage=coverage,by_video=result,gate=gate,expand=ok,
                seal=file_sha(ROOT/'count_seal.json')))
    co=lambda rr:[[x if x is not None else '—' for x in row] for row in rr]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 其它查询的响应能否把一次注视推广给未问过的人',
        '真正未问探针上的预登记三项联合检验为 '+str(gate)+'。全量跟踪扩展门槛为 '+str(ok)+'。',
        table(['方向','实际问题','首次问该人该句','首次时同句有其它人作见证'],coverage),
        table(['方向','样本','模型','候选格','GT Brier','教师 Brier','混合列表','AUROC','R@1','固定人数行','真匹配','非空列表'],co(rows)),
        'INDEPENDENT 同时排除本句先前及当前已问的人，SUPPORTED 再要求此前已问过本句的其它人。固定人数取强学生原名单落在同一子集中的人数。仅截距 MEAN 与多维模型使用相同软标签、残差、单位正则。其它句的分类响应在当前画面跨人中心化，剔除本句后归一化，视频内独立。两种真实标签分别为后续付费的软答和封存后单独评价的 GT。探针教师用 CROP，实际付费时保留原完整双视野/单框路由。',
        '全量实际提问时钟逐位沿用已有 14,038 个测量。本次新增教师前向为零。Dance 与 Sports 以原视频聚类 2,000 次，KITTI 只列点估计。所有数据处于开发域。',
        '[预登记](face_relational_template_protocol_20261201.md) · [逐视频统计、区间和成本](face_relational_template_20261201.json)'])+'\n')
    print(gate,ok)


if __name__=='__main__':
    {'seal':lock_counts,'evaluate':evaluate}[sys.argv[1]]()
