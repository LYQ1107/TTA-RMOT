"""Bound full-video score recovery while changing only specified referring predicates."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import re
import sys

import numpy as np
from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts.a800_face_spatial_factor import (ROOT as SPATIAL,parse,cohort,PAIRS,EDGE,subset_metadata,generation_guard,
                                            read,file_sha,atomic_json)
from scripts.a800_face_delayed_oracle import seal_mask,oracle_evaluate
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_identity_edge_bound import episode,contract
from scripts.a800_face_measurement_tables import table,PUBLIC
from scripts.a100_mechanism_offline import gt_root

ROOT=SPATIAL.parent/'face_predicate_ceiling_20261201'
GROUPS=('SIDE','MOTION','ROLE','COLOR','OTHER')


def predicate(sentence):
    if parse(sentence):
        return 'SIDE'
    a=parse_v4_query_semantics([sentence])[0]
    if a['mot'] or a['hdir']:
        return 'MOTION'
    if set(re.findall('[a-z]+',sentence.lower()))&{'libero','goalkeeper','goalie','referee'}:
        return 'ROLE'
    return 'COLOR' if a['all_cols'] or a['bri'] else 'OTHER'


def register():
    guard=generation_guard()
    units={}
    for c in cohort('full'):
        p,v=c['pair'],c['evaluated_video']; key=c['target']+'/'+v
        text=Path(c['temporal_queries'])
        assert file_sha(text)==c['temporal_queries_sha256']
        pred={r['query_id']:predicate(r['query_text']) for r in read(text)['queries']}
        unit=units.setdefault(key,dict(target=c['target'],video=v,pairs=[],queries=pred))
        assert unit['queries']==pred and p not in unit['pairs']
        unit['pairs'].append(p)
    assert len(units)==74 and all(len(u['pairs'])==2 for u in units.values()) and not guard
    ROOT.mkdir(exist_ok=True)
    atomic_json(ROOT/'text_seal.json',dict(units=units,gt=len(guard),groups=GROUPS))


def generate(u):
    t,v=u['target'],u['video']; p=u['pairs'][0]
    md=subset_metadata(t,v)
    _,truth=labels(md,t,v)
    folder=ROOT/'oracle'/t/v
    seal_mask(folder,md,truth.ravel(),target=t,model=PAIRS[p][0],method='GT_MATCH',GT_open_attempts=len(md['episodes']),
              status='SEALED_ORACLE_AFTER_GT',extra=dict(offline_oracle_uses_GT=True,text_sha=file_sha(ROOT/'text_seal.json')))
    b=md['videos'][v]
    raw=np.array([list(map(float,l.split(',')[:6])) for l in b['lines']])
    fs=raw[:,0].astype(int)
    _,ids=np.unique(raw[:,1],return_inverse=True)
    boxes=np.vstack((raw[:,2:6],np.zeros(4)))
    nf=max(max(e['frame_count'] for e in md['episodes']),int(fs.max()))+1
    pad=np.full((nf,np.bincount(fs).max()),len(fs),int)
    for f in np.unique(fs):
        j=np.flatnonzero(fs==f)
        pad[f,:len(j)]=j
    bounds={}
    for e in md['episodes']:
        expr=e['expression_id']
        f=gt_root(t)/'gt_template'/v/expr/'gt.txt'
        arr=np.array([list(map(float,l.split(',')[:8])) for l in f.read_text().splitlines() if l.strip()]).reshape(-1,8)
        all_free=np.ones(len(fs),bool)
        z,g=episode(arr,fs,ids,boxes,pad,all_free,all_free)
        bounds[v+'+'+expr]=dict(stats=z[2].tolist(),gt=g)
    atomic_json(folder/'bounds.json',bounds)
    return dict(pair=p,video=v,method='GT_MATCH',folder=str(folder),pred=file_sha(folder/'predictions_seal.json'),bound=file_sha(folder/'bounds.json'))


def matrices(folder):
    official=read(folder/'official_completion.json')
    assert official['detailed_sha256']==file_sha(folder/'results/pedestrian_detailed.csv')
    out={}
    with (folder/'results/pedestrian_detailed.csv').open() as f:
        for row in csv.DictReader(f):
            if row['seq']=='COMBINED':
                continue
            assoc,tp,fp,fn=np.array([[float(row[f'{key}___{n}']) for n in range(5,100,5)]
                                              for key in ('AssA','HOTA_TP','HOTA_FP','HOTA_FN')])
            out[row['seq']]=np.stack((assoc*tp,tp+fp+fn))
    assert abs(hota(sum(out.values()))-official['HOTA_unrounded'])<1e-7
    return out


def hota(x):
    return float(100*np.sqrt(np.minimum(1,x[0]/np.maximum(1,x[1]))).mean())


def report():
    text=read(ROOT/'text_seal.json')
    s=read(ROOT/'oracle_seal.json')
    byfolder={j['folder']:j for j in s['tasks']}
    assert read(ROOT/'official.json')['parent']==file_sha(ROOT/'oracle_seal.json')
    stats=defaultdict(lambda:np.zeros((3,5,2,19)))
    coverage=defaultdict(Counter)
    for k,u in text['units'].items():
        v=u['video']; folder=ROOT/'oracle'/k; j=byfolder[str(folder)]
        assert file_sha(folder/'bounds.json')==j['bound'] and file_sha(folder/'predictions_seal.json')==j['pred']
        oracle=matrices(folder)
        limits=read(folder/'bounds.json')
        for p in u['pairs']:
            orig=matrices(EDGE/'RSI'/p/v/'LEARNED')
            assert set(orig)==set(oracle)==set(limits)=={v+'+'+q for q in u['queries']}
            for q,pred in u['queries'].items():
                seq=v+'+'+q; ceiling=np.array(limits[seq]['stats'])
                for m in (orig[seq],oracle[seq]):
                    assert np.all(m[0]<=ceiling[0]+1e-6) and np.all(m[1]>=ceiling[1]-1e-6),(seq,p)
                stats[p][:,GROUPS.index(pred)]+=np.stack((orig[seq],oracle[seq],ceiling))
                coverage[p][pred]+=1
    ref=read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    allrows=[];display=[]
    for mask in range(32):
        use=np.array([bool(mask&(1<<j)) for j in range(5)])
        names='+'.join(n for n,on in zip(GROUPS,use) if on) or 'NONE'
        actual=[]; upper=[]; deltas=[]; dual=[]
        for p in PAIRS:
            a=stats[p]
            locked=a[0,~use].sum(0)
            score=hota(locked+a[1,use].sum(0)); bound=hota(locked+a[2,use].sum(0))
            assert score<=bound+1e-8
            if not mask:
                assert abs(score-ref[p]['metrics']['PARENT']['HOTA'])<1e-8
            actual.append(score);upper.append(bound)
            deltas.append(bound-ref[p]['reference']['100_SINGLE']['HOTA'])
            dual.append(bound-ref[p]['reference']['100_FACE']['HOTA'])
        if mask==31:
            for a,b in ((0,5),(1,4),(2,3)):
                assert abs(actual[a]-actual[b])+abs(upper[a]-upper[b])<1e-7
        row=dict(groups=names,actual=actual,upper=upper,upper_minus_single=deltas,upper_minus_dual=dual,
                 mean_actual=float(np.mean(actual)),mean_upper=float(np.mean(upper)),mean_upper_minus_single=float(np.mean(deltas)),
                 mean_upper_minus_dual=float(np.mean(dual)))
        allrows.append(row)
        if use.sum() in (0,1,5):
            display.append([names,*deltas,row['mean_upper_minus_single'],row['mean_actual'],row['mean_upper']])
    assert sum(sum(c.values()) for c in coverage.values())==3506
    name='face_predicate_ceiling_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=allrows,pair_order=list(PAIRS),coverage=coverage,
                sufficient_statistics={p:d.tolist() for p,d in stats.items()},text=file_sha(ROOT/'text_seal.json'),official=file_sha(ROOT/'official.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 只改一类表达，最多能补回多少完整跟踪差距',
        '【ORACLE，仅诊断】148 个方向–视频、3,506 条表达。表中 C1–C6 与宏平均差值均为松弛上界减同方向满预算单框；最后两列为诊断方案的绝对 HOTA。只对开放类改变预测，其余保留父学生的精确官方统计。',
        table(['开放表达','C1','C2','C3','C4','C5','C6','宏平均上界差','宏平均完美匹配输出','宏平均松弛上界'],display),
        f'只开放 COLOR 的六向宏平均上界差为 {allrows[8]["mean_upper_minus_single"]:+.3f}；其余四组全开放、保持 COLOR 固定时也只有 {allrows[23]["mean_upper_minus_single"]:+.3f}。在这 32 种覆盖中，同时允许六向超过 +15 的最少组数为 {min(1+r["groups"].count("+") for r in allrows if min(r["upper_minus_single"])>=15)}。全部表达开放时 Sports 两方向相对满费单框的上界分别为 {allrows[-1]["upper_minus_single"][2]:+.3f}、{allrows[-1]["upper_minus_single"][3]:+.3f}，从而排除固定当前框和 ID 下在这两个方向达到 +20。',
        table(['方向',*GROUPS],[[p,*[coverage[p][g] for g in GROUPS]] for p in PAIRS]),
        '同一个视频的两个源模型共享 GT 匹配输出，全部 74 个物理视频均经官方 TrackEval。对于固定 MOT 框与 ID，0.5 IoU 一对一的成员选择是可实现的离线诊断，19 个阈值分别放宽关联与假阳性约束得到相应上界。不能把这个上界当作教师或可部署方法的精度。按优先级分组，多条件句仅计入先命中的组。[32 个开放组合、满费双视野差值与充分统计]('+name+'.json) · [口径](face_predicate_ceiling_protocol_20261201.md)'])+'\n')


def main(mode):
    if mode=='register':
        register()
    elif mode=='generate':
        contract()
        with ProcessPoolExecutor(12) as pool:
            tasks=list(pool.map(generate,read(ROOT/'text_seal.json')['units'].values()))
        atomic_json(ROOT/'oracle_seal.json',dict(tasks=tasks,text=file_sha(ROOT/'text_seal.json')))
    elif mode=='official':
        seal=read(ROOT/'oracle_seal.json')
        assert seal['text']==file_sha(ROOT/'text_seal.json')
        for t in seal['tasks']:
            assert t['pred']==file_sha(Path(t['folder'])/'predictions_seal.json')
        with ProcessPoolExecutor(14) as pool:
            done=list(pool.map(oracle_evaluate,seal['tasks']))
        atomic_json(ROOT/'official.json',dict(parent=file_sha(ROOT/'oracle_seal.json'),done=done))
    else:
        report()


if __name__=='__main__':
    main(sys.argv[1])
