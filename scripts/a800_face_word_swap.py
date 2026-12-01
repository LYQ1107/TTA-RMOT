"""Use subject-level free-word evidence only to nominate a verified, fixed-count exchange."""
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
from scripts.a800_face_word_evidence import (ROOT,PUBLIC,VIEWS,PAIRS,read,file_sha,atomic_json,generation_guard,
    design,answer_service,table,inputs,official_queries)

ARMS=('SOURCE','REL','HALF','RECURSIVE','SHAM')
OUT=ROOT.parent/'face_word_swap_20261201'


def propose(scores,masks,ids):
    proposals=[]
    for q,(s,keep) in enumerate(zip(scores,masks,strict=True)):
        if not keep.any() or keep.all():
            continue
        inside=np.flatnonzero(keep)
        outside=np.flatnonzero(~keep)
        inc=inside[np.lexsort((ids[inside],s[inside]))[0]]
        add=outside[np.lexsort((ids[outside],-s[outside]))[0]]
        proposals.append((s[inc]-s[add],q,add,inc))
    if proposals:
        _,q,add,inc=min(proposals)
        return q,int(add),int(inc)


def unit(key,client,frames,texts,seals):
    p,v=key.split('/')
    target=PAIRS[p][1]
    score=ROOT/'pred'/(key+'.json')
    count=ROOT/'count'/(key+'.json')
    assert file_sha(score)==seals[0][key] and file_sha(count)==seals[1][key]
    preds={(r['view'],r['key']):np.array(r['scores']) for r in read(score) if not r.get('probe')}
    old={(r['view'],r['key']):r['indices'][0] for r in read(count)}
    records=[]
    for view in VIEWS:
        for arm in ARMS:
            memory={}
            for frame,i,f in sorted(frames):
                queries=sorted(f['queries'],key=lambda r:r['query'])
                names=[r['query'] for r in queries]
                ids=np.asarray(f['track_ids'])
                sel=[preds[view,r['id']] for r in queries]
                raw=np.stack([x[:,0] for x in sel])
                rel=np.stack([x[:,3 if arm=='SHAM' else 2] for x in sel])
                mem=np.array([memory.get(q,(.5,1.)) for q in names])
                l=np.clip(mem[:,0]/mem[:,1],0,1)[:,None]
                scores={'SOURCE':raw,'REL':rel,'HALF':(raw+rel)/2,'RECURSIVE':raw+l*(rel-raw),'SHAM':raw+l*(rel-raw)}[arm]
                masks=np.array([np.isin(np.arange(len(ids)),old[view,r['id']]) for r in queries])
                chosen=propose(scores,masks,ids)
                if chosen is None:
                    continue
                q,a,b=chosen
                key_=queries[q]['id']
                ys=[]
                for side,j in enumerate([a,b]):
                    client.send(((p,v,view,arm,side),frame,key_,j))
                    ys.append(client.recv())
                passed=bool(ys[0]>.5 and ys[1]<.5)
                records.append(dict(arm=arm,view=view,frame=frame,key=key_,indices=[a,b],ids=ids[[a,b]].tolist(),
                         prior=l[q,0],bought=ys,exchange=passed))
                if arm in ('RECURSIVE','SHAM'):
                    mapping=read(ROOT/'frames'/str(i)/'seal.json')['mapping']
                    _,sim=design(queries,texts,mapping)
                    for j,y in zip([a,b],ys):
                        d=rel[q,j]-raw[q,j]
                        mem[:,0]+=sim[:,q]*d*(y-raw[q,j])
                        mem[:,1]+=sim[:,q]*d*d
                    memory.update(zip(names,mem.tolist(),strict=True))
    dest=OUT/p/(v+'.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    atomic_json(dest,records)
    return file_sha(dest),len(records)


def generate():
    guard=generation_guard()
    seals=[read(ROOT/'prediction_seal.json')['pred'],read(ROOT/'count_seal.json')['seals']]
    assert seals[0].keys()==seals[1].keys()
    frames=defaultdict(list)
    for i,f in enumerate(read(ROOT/'forecast_input.json')['frames']):
        frames[f['target'],f['video']].append((f['frame'],i,f))
    texts=official_queries()
    ctx=get_context('spawn')
    client,server=ctx.Pipe()
    proc=ctx.Process(target=answer_service,args=(server,))
    proc.start()
    server.close()
    out={}
    total=0
    try:
        for key in seals[0]:
            p,v=key.split('/')
            k=PAIRS[p][1],v
            out[key],n=unit(key,client,frames[k],texts[k],seals)
            total+=n
        client.send(None)
        assert client.recv()==total*2
        proc.join()
        assert proc.exitcode==0 and not guard
    finally:
        client.close()
        if proc.is_alive():
            proc.terminate()
            proc.join()
    atomic_json(OUT/'seal.json',dict(units=out,total_calls=2*total,gt=len(guard),parent=file_sha(ROOT/'count_seal.json')))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    _,bank=inputs()
    seal=read(OUT/'seal.json')
    truth={}
    units={}
    for key,s in seal['units'].items():
        p,v=key.split('/')
        path=OUT/(key+'.json')
        assert file_sha(path)==s
        target=PAIRS[p][1]
        stats=np.zeros((len(VIEWS),len(ARMS),6),int)
        for row in read(path):
            r=bank[row['key']]
            k=target,v,r['query']
            if k not in truth:
                truth[k]=load_eval_gt(gt_root(target),v,r['query'])
            gt=truth[k].get(row['frame'],[])
            boxes=np.array(r['boxes'],float)
            boxes[:,2:]+=boxes[:,:2]
            y=set(matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes)))))
            a,b=row['indices']
            assert np.array(r['track_ids'])[[a,b]].tolist()==row['ids']
            change=int(a in y)-int(b in y)
            accepted=row['exchange']
            stats[VIEWS.index(row['view']),ARMS.index(row['arm'])]+=[1,accepted,accepted and change==1,
                                  accepted and change==-1,accepted and change==0,change]
        assert len(np.unique(stats[:,:,0]))==1
        units[key]=stats.tolist()
    rows=[]
    for p in PAIRS:
        raw=defaultdict(list)
        for key,arr in units.items():
            pair,v=key.split('/')
            if pair==p:
                raw[v.rsplit('_c',1)[0]].append(np.asarray(arr))
        groups=np.stack([sum(values) for values in raw.values()])
        ix=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
        for vi,view in enumerate(VIEWS):
            for j,arm in enumerate(ARMS):
                n,yes,good,bad,tie,all_gain=groups[:,vi,j].sum(0)
                ds=groups[:,vi,j,2]-groups[:,vi,j,3]-groups[:,vi,0,2]+groups[:,vi,0,3]
                den=groups[:,vi,j,0]
                lo=hi=None
                if p not in ('C2','C5') and den.sum():
                    z=den[ix].sum(1)
                    lo,hi=np.percentile(100*ds[ix].sum(1)[z>0]/z[z>0],[2.5,97.5]).tolist()
                rows.append([p,view,arm,int(n),int(2*n),int(yes),int(good),int(bad),int(tie),int(good-bad),
                             int(all_gain),100*ds.sum()/max(1,den.sum()),lo,hi])
    name='face_word_swap_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,units=units,parent=file_sha(OUT/'seal.json'),calls=seal['total_calls'],GT_open_attempts=seal['gt']))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 固定强学生名单后的两人复核',
        '只在同一句的现有名单内外均有人时提名。前向预算严格匹配的两个二值回答先封存，GT 只用于此表。SOURCE 一臂可省去所有描述词前向；其他视觉臂的已测代价见单词诊断。',
        table(['方向','视路','提名','合格帧','整句调用','交换','换对','换错','无变化','净恢复','总是交换净恢复','每百次提名较 SOURCE','2.5%','97.5%'],[[x if x is not None else '—' for x in row] for row in rows]),
        '所有方向每帧至多交换一对，成本按被服务的模型方向和策略分别计算，同一封存教师答案可复用。统计单位只包括探针帧，每帧不向未来传播。这些计数不代表整段跟踪 HOTA。',
        '[预登记](face_word_swap_protocol_20261201.md) · [逐视频及区间]('+name+'.json)'])+'\n')


if __name__=='__main__':
    {'generate':generate,'report':evaluate}[sys.argv[1]]()
