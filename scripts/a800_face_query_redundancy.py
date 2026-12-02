"""Find and verify reusable paid observations for exact query families."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.active.query_entailment import SPORTS,describe
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_kitti_visible_replay as replay
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_scene_alias import context
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_measurement_tables import table

NAME='face_query_redundancy_20261203'
OUT=replay.OUT.with_name(NAME)
gaze,read,sha,write=replay.gaze,replay.read,replay.sha,replay.write
full=replay.full
MODES=('FRAME','WINDOW')
TIMED={'moving','stationary','dancing','goalkeeper','libero'}


def signatures(texts,target):
    scene,_=context(texts)
    tagger=predicate if target=='KITTI-V2' else describe
    tags=[]
    for text in texts:
        group=tagger(text)
        if group and scene and 'player' in group:
            group=(group-SPORTS)|{scene}
        tags.append(group)
    return tags


def track_prefix(obs):
    active={}
    start={}
    for f,k in obs:
        previous,begin=active.get(k,(f-2,f))
        begin=begin if previous==f-1 else f
        start[f,k]=begin
        active[k]=(f,begin)
    return start


def proposals(rows,columns,tracks,starts,tags,types,raw,window):
    eligible={}
    for i,r in enumerate(rows):
        q,t,k,view=r['q'],r['frame_id'],r['track_id'],r['view']
        tag=tags[q]
        if not tag:
            continue
        if window and (tag&TIMED or any(s.startswith(('team:','position:')) for s in tag)):
            continue
        route=classify_semantic_cortical_route(r['query_text'],view)[0]
        eligible[i]=(tag,view,route)
    reserved=defaultdict(set)
    for i,g in eligible.items():
        r=rows[i]
        reserved[r['frame_id'],g].add(r['track_id'])
    seen=defaultdict(set)
    direct=defaultdict(dict)
    out=[]
    for i,g in eligible.items():
        r=rows[i]
        q,t,k=r['q'],r['frame_id'],r['track_id']
        history=direct[g,k]
        refs=[j for other,j in history.items() if other!=q and
              (t==rows[j]['frame_id'] if window==0 else
               max(starts[t,k],t-window)<=rows[j]['frame_id']<t)]
        if not refs:
            history[q]=i
        else:
            ref=max(refs,key=lambda j:(rows[j]['frame_id'],-j))
            category=1 if 'vehicle' in g[0] else 2 if 'person' in g[0] else 0
            spare=tracks[t]-reserved[t,g]-seen[g]
            if category and types is not None:
                spare={k for k in spare if types[columns[t,k]]==category}
            best=min(spare,key=lambda k:(-raw[q,columns[t,k]],k)) if spare else None
            if best is not None:
                reserved[t,g].add(best)
                seen[g].add(best)
            out.append(dict(index=i,anchor=ref,new_track=best,source=float(expit(raw[q,columns[t,k]]))))
        seen[g].add(k)
    return out


def contract():
    data=[(t,k) for t in range(5) for k in range(1,4)]
    f={o:i for i,o in enumerate(data)}
    native=np.zeros((2,len(f)))
    tags=signatures(['white cars','cars in white'],'KITTI-V2')
    assert tags[0]==tags[1] and tags[0]
    rows=[dict(frame_id=t,track_id=1,q=q,view='FRAME_BOX',query_text='white cars')
          for t,q in ((0,0),(0,1),(4,1))]
    by={t:{1,2,3} for t in range(5)}
    kind=np.ones(len(f))
    x=proposals(rows,f,by,track_prefix(data),tags,kind,native,0)
    assert x==[dict(index=1,anchor=0,new_track=2,source=.5)]
    y=proposals(rows,f,by,track_prefix(data),tags,kind,native,5)
    assert y==[dict(index=2,anchor=0,new_track=2,source=.5)]
    print('PASS canonical equality, deterministic spare, and strictly older temporal anchor',flush=True)


def one(job):
    guard=gaze.generation_guard()
    parent,h=job
    p=Path(parent)/'sealed.json'
    assert sha(p)==h
    rec=read(p)
    task=rec['task']
    d,v=task['pair'],task['video']
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    columns={(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
    tracks={t:set(map(int,obs[ix,1])) for t,ix in gaze.by_frame(obs).items()}
    runs=track_prefix(columns)
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    tags=signatures([e['query_text'] for e in md['episodes']],target)
    types=replay.compound.typed_candidates(bank)[0] if target=='KITTI-V2' else None
    p=Path(rec['book'])
    assert sha(p)==rec['answers_sha'] and not rec['GT_open_attempts']
    rows=read(p)
    assert len(rows)==rec['calls'] and all(max(a['causal_frames'])<=a['frame_id'] for a in rows)
    assert [a['frame_id'] for a in rows]==sorted(a['frame_id'] for a in rows)
    events=[dict(a,q=ids[a['query_id']]) for a in rows]
    source=gaze.margin_bank(target,model)
    raw=np.stack([source[e['start']:e['stop']] for e in gaze.metadata(target)['episodes'] if e['video_id']==v])
    assert raw.shape==(len(tags),len(obs))
    candidates={mode:proposals(events,columns,tracks,runs,tags,types,raw,window)
                for mode,window in zip(MODES,(0,.5*FPS[target]),strict=True)}
    assert not guard
    dest=OUT/d/v/'sealed.json'
    write(dest,dict(pair=d,video=v,target=target,calls=len(events),expressions=len(tags),paid_sha=sha(p),
                    candidates=candidates,paid=str(p),GT_open_attempts=0))
    return str(dest),sha(dest),sum(map(len,candidates.values()))


def generate():
    guard=gaze.generation_guard()
    contract()
    master=full.independent.OUT/'before_GT.json'
    parent=read(master)
    assert not parent['GT_open_attempts'] and len(parent['units'])==148
    start=perf_counter()
    with ProcessPoolExecutor(18) as pool:
        results=list(pool.map(one,parent['units'].items()))
    assert not guard and len(results)==148
    assert sum(read(Path(p))['expressions'] for p,_,_ in results)==3506
    write(OUT/'before_GT.json',dict(archive=sha(master),units={p:h for p,h,_ in results},
                                   seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(results),sum(n for _,_,n in results),flush=True)


def assess(group):
    from scripts.a800_face_proxy_risk import truth

    e=group[0]
    v,t=e['video'],e['target']
    if any(any(r['candidates'].values()) for r in group):
        md=gaze.subset_metadata(t,v)
        ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        slots={tuple(a):i for i,a in enumerate(md['videos'][v]['observations'])}
        gt=truth(md,t,v)

    def matched(r,track=None):
        k=r['track_id'] if track is None else track
        return int(gt[ids[r['query_id']],slots[r['frame_id'],k]])

    output=[]
    for item in group:
        data=Path(item['paid'])
        assert sha(data)==item['paid_sha']
        answers=read(data)
        result={}
        for mode,rs in item['candidates'].items():
            z=Counter(paid=item['calls'],aliases=len(rs))
            for r in rs:
                if r['new_track'] is None:
                    continue
                a,b=(answers[r[k]] for k in ('anchor','index'))
                x,q=a['probability'],b['probability']
                g,h=matched(b),matched(b,r['new_track'])
                z.update(usable=1,teacher_brier=(x-q)**2,agreement=int((x>=.5)==(q>=.5)),
                         ref_gt_brier=(x-g)**2,actual_gt_brier=(q-g)**2,source_gt_brier=(r['source']-g)**2,
                         before_gt=g,spare_gt=h,gt_alias_agreement=int(matched(a)==g))
            result[mode]=dict(z)
        output.append([item['pair'],v,result])
    return output


def evaluate():
    p=OUT/'before_GT.json'
    src=read(p)
    assert not src['GT_open_attempts'] and src['archive']==sha(full.independent.OUT/'before_GT.json')
    groups=defaultdict(list)
    for name,h in src['units'].items():
        f=Path(name)
        assert sha(f)==h
        a=read(f)
        assert not a['GT_open_attempts']
        groups[a['target'],a['video']].append(a)
    with ProcessPoolExecutor(16) as pool:
        rows=[x for group in pool.map(assess,groups.values()) for x in group]
    assert len(rows)==148
    totals=defaultdict(lambda:defaultdict(Counter))
    videos=Counter()
    for d,v,r in rows:
        for mode,counts in r.items():
            totals[d][mode].update(counts)
            videos[d,mode]+=int(counts.get('usable',0)>0)
    values=[]
    gates={}
    for d,rs in sorted(totals.items()):
        for mode,x in rs.items():
            n=x['usable']
            def mean(k):
                return x[k]/n if n else '—'
            gain=(x['ref_gt_brier']-x['actual_gt_brier'])/n if n else None
            passes=n>=24 and n/x['paid']>=.05 and videos[d,mode]>=2 and gain<=.01
            gates[d,mode]=passes
            values.append([d,mode,x['paid'],x['aliases'],n,n/x['paid']*100,videos[d,mode],
                           mean('teacher_brier'),mean('agreement'),mean('ref_gt_brier'),mean('actual_gt_brier'),
                           mean('source_gt_brier'),x['before_gt'],x['spare_gt'],mean('gt_alias_agreement'),passes])
    file=full.run.PUBLIC/NAME
    write(file.with_suffix('.json'),dict(seal=sha(p),values=values,per_video=rows,
                                      gates={d+'/'+m:value for (d,m),value in gates.items()},GT_free_generation=True))
    file.with_suffix('.md').write_text('\n\n'.join((
        '# 用已问过的同义候选节省真实预算',
        '完整六方向，148 个方向–视频、3,506 条表达。保持已封存 F25 实际账本作为参照。'
        '逐视频保留严格同义、同路径和未问过的同帧替代名额。新增教师与 GPU 均为 0。',
        table(['域','规则','实际调用','同义答复','可置换','可置换 %','覆盖视频',
               '预测教师 Brier','教师一致率','复用 GT Brier','当前答复 GT Brier','源 GT Brier',
               '原候选匹配','替代候选匹配','两次 GT 一致率','晋级'],values),
        '精度与 GT 在封存后独立计算，只在可置换子集。候选匹配仅是离线诊断，不进入选址。'
        '所有方向同时呈现。调用容量发生在固定历史时钟，视觉 token 将在新问答实测时复核。',
        f'[登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(values,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
