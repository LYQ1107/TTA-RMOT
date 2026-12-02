"""Test explicit visual uncertainty in the same frozen-teacher forward pass."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import softmax

from scripts import a800_face_kitti_clause_witness as witness

NAME = 'face_kitti_visible_support_20261203'
MODULE = 'scripts.a800_face_kitti_visible_support'
OUT = witness.OUT.with_name(NAME)
acq = witness.acq
probe = acq.probe.probe
gaze,read,sha,write = witness.gaze,witness.read,witness.sha,witness.write
TARGET = witness.TARGET
ARMS = ('ORIGINAL','VISIBLE_BINARY','VISIBLE_TERNARY')


def variant(arm,row,images,prompt):
    if arm=='ORIGINAL':
        return images,prompt
    description = row['query']['query_text']
    question = f'Does this target match the description: "{description}"?'
    assert prompt.count(question)==1
    index = prompt.index(question)+len(question)
    policy = ('Say Yes only if every stated condition is visibly supported. '
              'Say No if an observed detail contradicts the description. ')
    if arm=='VISIBLE_TERNARY':
        policy += 'Say Unknown if a decisive detail cannot be verified from the images. Reply with just Yes, No or Unknown.'
    else:
        policy += 'Say No if a decisive detail cannot be verified from the images. Reply with just Yes or No.'
    return images,prompt[:index]+' '+policy


def observe(backend):
    tokenizer=backend.processor.tokenizer
    tokens=[tokenizer.encode(text,add_special_tokens=False) for text in ('Unknown','unknown',' Unknown')]
    unknown=next(x[0] for x in tokens if len(x)==1)
    ids=[backend.yes_id,backend.no_id,unknown]
    assert len(set(ids))==3

    def capture(module,args,kwargs,output):
        scores=output.logits[:,-1,ids].detach().float().cpu().tolist()
        for row,values in zip(backend.capture,scores,strict=True):
            row['extra_evidence']=dict(logits=values,unknown_token=unknown)
    backend.model.register_forward_hook(capture,with_kwargs=True)


def plan():
    guard=gaze.generation_guard()
    base='Image 2 is a close-up. Does this target match the description: "blue pants"? Answer Yes or No.'
    query=dict(query=dict(query_text='blue pants'))
    picture=['same','images']
    a,b=variant('VISIBLE_TERNARY',query,picture,base)
    c,d=variant('VISIBLE_BINARY',query,picture,base)
    assert a is c is picture and 'Unknown' in b and 'Unknown' not in d
    assert b.split('Say Unknown')[0]==d.split('Say No if a decisive')[0]
    parent=witness.OUT/'before_GT.json'
    sealed=read(parent)
    assert not sealed['GT_open_attempts']
    cases={}
    for v,h in sealed['pins'].items():
        src=witness.OUT/v/'sealed.json'
        scores=src.with_name('events.json')
        assert sha(src)==h and sha(scores)==read(src)['events']
        groups={}
        for events in read(scores).values():
            for a in events:
                if not a['scoped']:
                    continue
                t,q,k=a['frame_id'],a['query_id'],a['track_id']
                row=groups.setdefault((t,q),dict(frame=t,query={x:a[x] for x in ('query_id','query_text','view')},
                                                 side=0,tracks=set()))
                assert row['query']['view']==a['view'] and row['query']['query_text']==a['query_text']
                row['tracks'].add(k)
        cases[v]=dict(lists=[dict(r,tracks=sorted(r['tracks'])) for _,r in sorted(groups.items())])
    assert len(cases)==4 and all(c['lists'] for c in cases.values()) and not guard
    write(OUT/'plan.json',dict(cases=cases,upstream=sha(parent),GT_open_attempts=0))
    print('PASS one decision phrase, identical view object and fixed acquisition schedule',flush=True)
    print({v:sum(len(a['tracks']) for a in c['lists']) for v,c in cases.items()},flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    z=read(p)
    plan=read(OUT/'plan.json')
    before=witness.OUT/'before_GT.json'
    match=read(before)
    source=read(acq.full.run.PUBLIC/(acq.NAME+'.json'))['summary']
    assert not z['GT_open_attempts'] and z['plan']==sha(OUT/'plan.json') and plan['upstream']==sha(before)
    groups=defaultdict(lambda:defaultdict(Counter))
    resolves=defaultdict(Counter)
    costs=[]
    numeric_unk=set()
    for v,h in match['pins'].items():
        past=witness.OUT/v/'sealed.json'
        assert sha(past)==h and sha(past.with_name('events.json'))==read(past)['events']
        f=OUT/v/'sealed.json'
        assert sha(f)==z['pins'][v]
        stamp=read(f)
        path=f.with_name('scores.json')
        assert not stamp['GT_open_attempts'] and sha(path)==stamp['scores_sha']
        measured={(a['frame_id'],a['query_id'],a['track_id']):a for a in read(path)}
        for arm,s in stamp['costs'].items():
            costs.append([v,stamp['physical_gpu'],arm,s['samples'],s['tokens'],s['forward'],s['wall']])
        md=gaze.subset_metadata(TARGET,v)
        labels=truth(md,TARGET,v)
        columns={tuple(o):i for i,o in enumerate(md['videos'][v]['observations'])}
        qids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        for d,events in read(past.with_name('events.json')).items():
            for a in events:
                if not a['scoped']:
                    continue
                t,q,k=a['frame_id'],a['query_id'],a['track_id']
                label=bool(labels[qids[q],columns[t,k]])
                x=measured[t,q,k]
                assert a['key']==x['key'] and a['causal_frames']==x['causal_frames']
                assert len({r['tokens'] for r in x['arms'].values()})==1
                assert len({r['visual'] for r in x['arms'].values()})==1
                numeric_unk.update(r['unknown_token'] for r in x['arms'].values())
                tri=softmax(x['arms']['VISIBLE_TERNARY']['logits'])
                decision=int(np.argmax(tri))
                scores=dict(RANK=a['probability'],ORIGINAL=x['arms']['ORIGINAL']['prob'],
                            VISIBLE_BINARY=x['arms']['VISIBLE_BINARY']['prob'],VISIBLE_TERNARY=float(tri[0]))
                for arm,prob in scores.items():
                    yes=prob>=.5
                    groups[d,v][arm].update(N=1,GT=int(label),TP=int(yes and label),FP=int(yes and not label),
                                              loss=(prob-label)**2)
                delta=resolves[d,v]
                delta.update(unknown=int(decision==2),unknown_true=int(decision==2 and label),
                             clear_no=int(decision==1),clear_no_true=int(decision==1 and label),
                             binary_yes_to_unknown=int(decision==2 and scores['VISIBLE_BINARY']>=.5),
                             binary_yes_to_unknown_true=int(decision==2 and scores['VISIBLE_BINARY']>=.5 and label))
    assert len(numeric_unk)==1
    totals=defaultdict(lambda:defaultdict(Counter))
    total_states=defaultdict(Counter)
    for (d,v),group in groups.items():
        for arm,a in group.items():
            totals[d][arm].update(a)
        total_states[d].update(resolves[d,v])
    gates={}
    for d,rs in totals.items():
        old,rank=(source[d][k] for k in ('old_JOINT','RANK_JOINT'))
        assert all(rs['RANK'][k]==rank[k] for k in ('TP','FP','GT'))
        a,b=rs['VISIBLE_TERNARY'],rs['VISIBLE_BINARY']
        gates[d]=dict(retention=a['TP']-old['TP']>=(rank['TP']-old['TP'])/2,
                      fp_budget=a['FP']<=old['FP'],independent=a['FP']<b['FP'] and a['TP']>=b['TP'])
    t=acq.replay.fair.table
    q=acq.full.run.PUBLIC/NAME
    passed=all(all(a.values()) for a in gates.values())
    keys=('unknown','unknown_true','clear_no','clear_no_true','binary_yes_to_unknown','binary_yes_to_unknown_true')
    rows=[[d,v,arm,*[x[k] for k in ('N','GT','TP','FP')],x['loss']/x['N']]
          for (d,v),group in groups.items() for arm,x in group.items()]
    write(q.with_suffix('.json'),dict(seal=sha(p),gates=gates,passed=passed,totals=totals,
                                      uncertainty=total_states,costs=costs,rows=rows,
                                      unknown_token_id=next(iter(numeric_unk))))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 一次冻结教师前向的显式可见性判据',
        '四视频和两方向，所有原复配 RANK 问答。每种输入保留当前原图和已购时钟，像素、视觉 token 一一对应。'
        '用一次原前向上的三个 token 读取三值，封存全部 logits 后独立读 GT。无权重更新、无未来帧。',
        t(['方向','判据','调用','GT','真肯定','误肯定','Brier'],
          [[d,a,x['N'],x['GT'],x['TP'],x['FP'],x['loss']/x['N']] for d,rs in totals.items() for a,x in rs.items()]),
        t(['方向','Unknown','其中真','明确否定','其中真','二值肯定变 Unknown','其中真'],
          [[d,*[x[k] for k in keys]] for d,x in total_states.items()]),
        t(['方向','视频','判据','调用','GT','真肯定','误肯定','Brier'],rows),
        t(['视频','GPU','实际臂','实答次数','视觉 token','forward 秒','前向墙钟秒'],costs),
        f'门槛逐项为 {gates}。整体晋级 {passed}。本轮无跟踪 HOTA 改动，均为 DEV。',
        f'[登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(dict(totals),dict(total_states),gates,passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('plan','worker','launch','evaluate'))
    p.add_argument('video',nargs='?')
    a=p.parse_args()
    if a.phase=='worker':
        probe.worker(a.video,output=OUT,arms=ARMS,variant=variant,observe=observe)
    elif a.phase=='launch':
        probe.launch(output=OUT,module=MODULE)
    else:
        globals()[a.phase]()
