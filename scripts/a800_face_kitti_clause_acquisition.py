"""Move paid clause addresses to compatible candidates at the same causal instant."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_clause_replay as replay

NAME='face_kitti_clause_acquisition_20261203'
OUT=replay.OUT.with_name(NAME)
MODULE='scripts.a800_face_kitti_clause_acquisition'
gaze,read,sha,write=replay.gaze,replay.read,replay.sha,replay.write
probe,compound,full=replay.probe,replay.compound,replay.full
TARGET=probe.TARGET
METHODS=('RANK','UNIFORM')


def replace(asked, compatible, key):
    retained=[k for k in asked if k in compatible]
    spare=sorted(compatible-set(asked),key=key)
    available=iter(spare)
    return [k if k in retained else next(available,k) for k in asked]


def plan():
    guard=gaze.generation_guard()
    assert replace([2,3,0],{0,1,4},lambda k:-k)==[4,1,0]
    assert replace([2,3,0],{0,1},lambda k:k)==[1,3,0]
    upstream=replay.OUT/'plan.json'
    pinned=replay.OUT/'before_GT.json'
    source=read(upstream)
    assert read(pinned)['plan']==sha(upstream) and not source['GT_open_attempts']
    cases={}
    metadata=gaze.metadata(TARGET)
    for v,input_case in source['cases'].items():
        md=gaze.subset_metadata(TARGET,v)
        bank=md['videos'][v]
        obs=np.asarray(bank['observations'])
        frames=gaze.by_frame(obs)
        side,kind,_,_=compound.witnesses(v,bank,obs)
        texts=[e['query_text'] for e in md['episodes']]
        ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        spans={e['expression_id']:(e['start'],e['stop']) for e in metadata['episodes'] if e['video_id']==v}
        route=compound.clauses(texts)
        supported={ (x['frame'],x['query']['query_id']):x for x in input_case['lists']}
        used={}
        merged={}
        for d,(book,h,_) in input_case['ledgers'].items():
            assert sha(Path(book))==h
            margin=gaze.margin_bank(TARGET,gaze.PAIRS[d][0])
            groups=defaultdict(list)
            for a in read(Path(book)):
                address=a['frame_id'],a['query_id']
                if address in supported:
                    groups[address].append(int(a['track_id']))
            lists=[]
            n=0
            for (t,q),asked in sorted(groups.items()):
                template=supported[t,q]
                row={k:template[k] for k in ('frame','query','residual','side')}
                ix=frames[t]
                k,s,*_=route[ids[q]]
                by_track={int(obs[i,1]):int(i) for i in ix}
                compat={i for i,j in by_track.items() if kind[j]==k and side[j]!=-s}
                a,b=spans[q]
                raw=margin[a:b]
                assert len(raw)==len(obs) and len(set(asked))==len(asked)
                rank=replace(asked,compat,lambda i:(side[by_track[i]]==0,-raw[by_track[i]],i))
                control=replace(asked,compat,lambda i:(side[by_track[i]]==0,probe.probe.digest(v,t,q,i)))
                others=set(rank+control)-set(asked)
                assert all(len(set(r))==len(asked) for r in (rank,control))
                assert len(set(rank)-set(asked))==len(set(control)-set(asked))
                assert others<=compat
                if others:
                    entry=merged.setdefault((t,q),dict(row,tracks=set()))
                    entry['tracks'].update(others)
                lists.append(dict(row,old=asked,RANK=rank,UNIFORM=control))
                n+=len(asked)
            assert n==input_case['used'][d]
            used[d]=lists
        cases[v]=dict(lists=[dict(x,tracks=sorted(x['tracks'])) for _,x in sorted(merged.items())],
                      original=input_case['ledgers'],comparison=used)
    assert len(cases)==4 and all(c['lists'] for c in cases.values()) and not guard
    write(OUT/'plan.json',dict(cases=cases,source=sha(upstream),paired_answers=sha(pinned),GT_open_attempts=0))
    print({v:sum(len(x['tracks']) for x in r['lists']) for v,r in cases.items()},flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    z=read(p)
    plan=read(OUT/'plan.json')
    assert not z['GT_open_attempts'] and z['plan']==sha(OUT/'plan.json')
    assert plan['paired_answers']==sha(replay.OUT/'before_GT.json')
    paired=read(replay.OUT/'before_GT.json')
    summary={}
    rows=[]
    costs=[]
    for v,c in plan['cases'].items():
        fresh=OUT/v/'sealed.json'
        old=replay.OUT/v/'sealed.json'
        assert sha(fresh)==z['pins'][v] and sha(old)==paired['pins'][v]
        banks=[]
        for f in (old,fresh):
            seal=read(f)
            path=f.with_name('scores.json')
            assert not seal['GT_open_attempts'] and sha(path)==seal['scores_sha']
            bank={}
            for a in read(path):
                bank[a['frame_id'],a['query_id'],a['track_id']]=a['arms']
            banks.append(bank)
        past,current=banks
        info=read(fresh)
        for arm,r in info['costs'].items():
            costs.append([v,info['physical_gpu'],arm,r['samples'],r['tokens'],r['forward'],r['wall']])
        md=gaze.subset_metadata(TARGET,v)
        obs=md['videos'][v]['observations']
        labels=truth(md,TARGET,v)
        ix={tuple(row):i for i,row in enumerate(obs)}
        ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        for d,lists in c['comparison'].items():
            bk,h,_=c['original'][d]
            assert sha(Path(bk))==h
            archive={(x['frame_id'],x['query_id'],x['track_id']):x['probability'] for x in read(Path(bk))}
            for m in ('old',*METHODS):
                for arm in probe.ASK:
                    values=defaultdict(int)
                    for item in lists:
                        t,q=item['frame'],item['query']['query_id']
                        tokens=sum(past[t,q,k]['JOINT']['tokens'] for k in item['old'])
                        used=0
                        for k in item[m]:
                            key=t,q,k
                            a=(past if k in item['old'] else current)[key][arm]
                            pred=(archive[key] if arm=='JOINT' and k in item['old'] else a['prob'])>=.5
                            real=bool(labels[ids[q],ix[t,k]])
                            used+=a['tokens']
                            values['calls']+=1
                            values['tokens']+=a['tokens']
                            values['changed']+=int(k not in item['old'])
                            values['GT']+=int(real)
                            values['TP']+=int(pred and real)
                            values['FP']+=int(pred and not real)
                        assert used==tokens
                    stats=dict(values)
                    rows.append([d,v,m,arm,stats])
                    total=summary.setdefault(d,{}).setdefault(m+'_'+arm,defaultdict(int))
                    for k,n in stats.items():
                        total[k]+=n
    subset=('calls','tokens','changed','GT','TP','FP')
    gates={}
    for d,r in summary.items():
        a,b=r['RANK_JOINT'],r['old_JOINT']
        gates[d]=a['GT']>b['GT'] and a['TP']>b['TP'] and a['FP']<=b['FP']
    q=full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(seal=sha(p),summary=summary,rows=rows,costs=costs,gates=gates,passed=all(gates.values())))
    t=replay.fair.table
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 固定时钟改问兼容候选的真实问答',
        '两个源均保留逐视频逐帧逐句调用和视觉 token。未改的原址在整句臂复用真实原账本。'
        '新址使用同一原图配方和各自因果尾迹。四张 A800 分视频完成，无新权重更新或生成 GT 读取。',
        t(['方向','策略','调用','视觉 token','变更','已问真匹配','教师真肯定','教师误肯定'],
          [[d,k,*[a[n] for n in subset]] for d,r in summary.items() for k,a in r.items()]),
        t(['方向','视频','选址','问法','调用','视觉 token','变更','已问真匹配','教师真肯定','教师误肯定'],
          [[d,v,m,a,*[s[n] for n in subset]] for d,v,m,a,s in rows]),
        t(['视频','A800','问法','实际 GPU 前向样本','视觉 token','GPU 前向秒','实答秒'],costs),
        f'晋级结果为 C2 {gates["C2"]}、C5 {gates["C5"]}。本轮只评估候选问答，全部为 DEV。',
        f'[原登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(summary,gates,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('plan','launch','worker','evaluate'))
    p.add_argument('video',nargs='?')
    a=p.parse_args()
    if a.phase=='worker':
        probe.probe.worker(a.video,output=OUT,arms=probe.ASK,variant=probe.variant)
    elif a.phase=='launch':
        probe.probe.launch(output=OUT,module=MODULE)
    else:
        globals()[a.phase]()
