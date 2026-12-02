"""Probe frozen Qwen on an original conjunction and its exact residual clause."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_reference_line as probe
from scripts import a800_face_kitti_compound_halfspace as compound
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_spatial_factor import PATTERN,parse

NAME='face_kitti_clause_probe_20261203'
OUT=probe.OUT.with_name(NAME)
MODULE='scripts.a800_face_kitti_clause_probe'
gaze,read,sha,write = probe.gaze,probe.read,probe.sha,probe.write
TARGET=probe.TARGET
ASK=('JOINT','RESIDUAL')
ARMS=('JOINT','JOINT_GEOM','RESIDUAL_GEOM','RESIDUAL_WRONG')


def residual(text):
    if not (parsed:=parse(text)) or parsed[1]!='location':
        return None
    side=parsed[0]
    before=predicate(text)
    after=' '.join(PATTERN.sub(' ',text).strip(' .?!,;:').split())
    if before and predicate(after)==before-{'position:'+side}:
        return after
    return None


def choose(video, obs, queries):
    frames=gaze.by_frame(obs)
    eligible=[int(f) for f,cols in frames.items() if len(cols)>=2]
    pools=defaultdict(list)
    texts=[q['query_text'] for q in queries]
    for i,(kind,direction,*_) in compound.clauses(texts).items():
        if phrase:=residual(texts[i]):
            pools[direction].append((queries[i],phrase,kind))
    rows=[]
    for t in [eligible[i] for i in np.rint(np.linspace(0,len(eligible)-1,12)).astype(int)]:
        tracks=sorted(map(int,obs[frames[t],1]))
        for d in (-1,1):
            q,phrase,kind=min(pools[d],key=lambda item:probe.digest(video,t,d,item[0]['query_id']))
            rows.append(dict(frame=t,query=q,residual=phrase,tracks=tracks,side=d,kind=kind))
    assert len({(x['frame'],x['query']['query_id']) for x in rows})==24
    return rows


def variant(arm,row,images,prompt):
    if arm=='RESIDUAL':
        text=row['query']['query_text']
        assert prompt.count(text)==1
        prompt=prompt.replace(text,row['residual'],1)
    return images,prompt


def contract():
    assert residual('white cars on the left')=='white cars'
    assert residual('cars moving on the right')=='cars moving'
    assert residual('cars on the left of people') is None
    assert residual('cars on the right or on the left') is None
    a=['same','pixels']
    b,p=variant('RESIDUAL',dict(query=dict(query_text='white cars on the left'),
                               residual='white cars'),a,'Is the red box one of: white cars on the left?')
    assert b is a and p=='Is the red box one of: white cars?'
    print('PASS verified residual predicates and unchanged paired images',flush=True)


def plan():
    guard=gaze.generation_guard()
    contract()
    source=compound.full.OUT/'plan.json'
    cases={}
    for u in read(source)['cases']:
        c=u['case']
        if c['pair']!='C2':
            continue
        v=c['evaluated_video']
        qfile=Path(c['temporal_queries'])
        assert sha(qfile)==c['temporal_queries_sha256']
        queries=read(qfile)['queries']
        md=gaze.subset_metadata(TARGET,v)
        assert [q['query_id'] for q in queries]==[e['expression_id'] for e in md['episodes']]
        rows=choose(v,np.asarray(md['videos'][v]['observations']),queries)
        cases[v]=dict(lists=rows,queries_sha=sha(qfile))
    assert len(cases)==4 and not guard
    write(OUT/'plan.json',dict(cases=cases,source=sha(source),GT_open_attempts=0))
    print({v:sum(len(row['tracks']) for row in a['lists']) for v,a in cases.items()},flush=True)


def worker(video):
    probe.worker(video,output=OUT,arms=ASK,variant=variant)


def launch():
    probe.launch(output=OUT,module=MODULE)


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    marker=OUT/'before_GT.json'
    receipt=read(marker)
    assert not receipt['GT_open_attempts'] and receipt['plan']==sha(OUT/'plan.json')
    main=read(compound.OUT/'before_GT.json')
    costs,by=[],{}
    ceiling={'C2':0,'C5':0}
    avail=0
    offered=0
    for v,h in receipt['pins'].items():
        where=OUT/v
        sealed=where/'sealed.json'
        assert sha(sealed)==h
        info=read(sealed)
        assert not info['GT_open_attempts'] and sha(where/'scores.json')==info['scores_sha']
        md=gaze.subset_metadata(TARGET,v)
        bank=md['videos'][v]
        obs=np.asarray(bank['observations'])
        side,kinds,_,_=compound.witnesses(v,bank,obs)
        ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        index={(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
        labels=truth(md,TARGET,v)
        masks={}
        for d in ceiling:
            task=next(t for t in main['tasks'] if (t['pair'],t['video'],t['method'])==(d,v,'FACTOR'))
            f=Path(task['folder'])
            assert sha(f/'predictions_seal.json')==main['pins'][str(f)]
            masks[d]=gaze.mask_from_seal(f,md)
        groups=defaultdict(list)
        for row in read(where/'scores.json'):
            assert row['arms']['JOINT']['visual']==row['arms']['RESIDUAL']['visual']
            assert row['arms']['JOINT']['tokens']==row['arms']['RESIDUAL']['tokens']
            assert row['arms']['JOINT']['prompt_sha256']!=row['arms']['RESIDUAL']['prompt_sha256']
            groups[row['frame_id'],row['query_id']].append(row)
        cases=[]
        for (t,q),rows in groups.items():
            tracks=[r['track_id'] for r in rows]
            ix=[index[t,k] for k in tracks]
            kind=compound.clauses([e['query_text'] for e in md['episodes']])[ids[q]][0]
            not_opposite=(side[ix]!=-rows[0]['side']) & (kinds[ix]==kind)
            wrong=(side[ix]!=rows[0]['side']) & (kinds[ix]==kind)
            a,b=(np.array([r['arms'][arm]['prob'] for r in rows]) for arm in ASK)
            y=np.asarray(labels[ids[q],ix],bool)
            counts={d:int(m[ids[q],ix].sum()) for d,m in masks.items()}
            for d,count in counts.items():
                ceiling[d]+=min(count,int(y.sum()))
            avail+=int(y.sum())
            offered+=len(rows)
            cases.append(dict(truth=y,track_ids=tracks,counts=counts,
                              prob=dict(zip(ARMS,(a,a*not_opposite,b*not_opposite,b*wrong),strict=True))))
        by[v]=cases
        for arm,c in info['costs'].items():
            costs.append([v,info['physical_gpu'],arm,c['samples'],c['tokens'],c['forward'],c['wall'],info['wall_seconds']])
    aggregate=probe.metrics([c for cases in by.values() for c in cases],ARMS)
    a,b,w=(aggregate[n] for n in ('RESIDUAL_GEOM','JOINT_GEOM','RESIDUAL_WRONG'))
    passed=a['Brier']<min(b['Brier'],w['Brier']) and all(a['matches'][d]>b['matches'][d] for d in ceiling)
    stats={'全部':aggregate,**{v:probe.metrics(cs,ARMS) for v,cs in by.items()}}
    p=compound.full.run.PUBLIC/NAME
    write(p.with_suffix('.json'),dict(before_GT=sha(marker),passed=passed,metrics=stats,cost=costs,
                                     available=avail,offered=offered,ceiling=ceiling))
    table=probe.table
    p.with_suffix('.md').write_text('\n\n'.join((
        '# 同图像的剩余谓词验证',
        '冻结同一 Qwen3-VL-2B，原双视野像素和因果帧相同。学生与教师均无权重更新。'
        '每个地址只改原句中的方位短语。独立封存后才读 GT，取两个源的合取原生人数做同人数诊断。',
        table(['范围','读出','Brier','混合列表 AUC','TP','FP','FN','固定 C2 命中','固定 C5 命中'],
              [[scope,k,m['Brier'],m['macro_AUC'],m['TP'],m['FP'],m['FN'],m['matches']['C2'],m['matches']['C5']]
               for scope,v in stats.items() for k,m in v.items()]),
        table(['视频','GPU','问法','实际调用','视觉 token','forward 秒','问法墙钟秒','总墙钟秒'],costs),
        f'每种问法 {offered} 次。候选中可与 GT 匹配 {avail} 个。固定原人数的匹配上界为 C2 {ceiling["C2"]}、C5 {ceiling["C5"]}。'
        f'进入真实主动选题的预登记门槛为 {passed}。本报告使用 DEV。',
        f'[原登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(aggregate,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('plan','launch','worker','evaluate'))
    parser.add_argument('video',nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.video)
    else:
        globals()[args.phase]()
