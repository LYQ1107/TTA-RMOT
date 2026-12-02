"""Match a formal F25 by both actual visual tokens and calls using trained controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_causal_pareto_kd as kd
from scripts import a800_face_route1_fair_report as fair
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_rank_graph import hota
from scripts.a800_face_paired_live import recording

NAME='face_visual_budget_dominance_20261202'
OUT=kd.OUT.with_name(NAME)
PUBLIC=kd.primary.PUBLIC
gaze,read,write,sha=kd.gaze,kd.read,kd.write,kd.sha
TAGS=(*kd.primary.TAGS,'FULL')
METHODS=('P',*fair.OPPONENTS)


def cheapest(levels,calls,tokens):
    offers=[(c[1],c[0],i,tag) for i,tag in enumerate(TAGS) if
            (c:=levels[tag])[0]>=calls and c[1]>=tokens]
    return min(offers)[-1] if offers else None


def prepare():
    guard=gaze.generation_guard()
    p=independent.OUT/'before_GT.json'
    k=kd.OUT/'before_GT.json'
    left,right=read(p),read(k)
    assert not left['GT_open_attempts'] and not right['GT_open_attempts']
    selected=[]
    for root,pin in left['units'].items():
        folder=Path(root)
        d,v=folder.parts[-2:]
        receipt=folder/'sealed.json'
        assert sha(receipt)==pin
        rec=read(receipt)
        assert not rec['GT_open_attempts']
        book=Path(rec['book'])
        assert sha(book)==rec['answers_sha']
        p_cost=fair.independent_cost(rec,book)
        levels=defaultdict(dict)
        matches={}
        for tag in TAGS:
            folder=kd.OUT/'units'/tag/d/v
            path=folder/'sealed.json'
            assert sha(path)==right['units'][str(folder)]
            row=read(path)
            assert not row['GT_open_attempts']
            for view,stat in row['outputs'].items():
                assert stat['steps']==4800 and stat['features']==9352
                costs=stat['cost']
                levels[view][tag]=(costs['samples'],costs['visual_tokens'])
            matches[tag]={t['method'].removeprefix(tag+'_'):dict(t,method=t['method'].removeprefix(tag+'_'))
                          for t in row['tasks']}
        unit=dict(direction=d,video=v,primary=dict(rec['task'],method='P'),
                  main_calls=p_cost['calls'],main_tokens=p_cost['tokens'],views={})
        for view in kd.VIEWS:
            tag=cheapest(levels[view],p_cost['calls'],p_cost['tokens'])
            methods=[name for name in fair.OPPONENTS if name.startswith(view+'_')]
            unit['views'][view]=dict(tag=tag,options=levels[view],tasks=[matches[tag][m] for m in methods] if tag else [])
        selected.append(unit)
    assert len(selected)==148 and not guard
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/'before_score.json',dict(primary=sha(p),opponents=sha(k),units=selected,GT_open_attempts=0))
    print('SEALED',len(selected),'video-level call and token matches',flush=True)


def evaluate():
    p=OUT/'before_score.json'
    registered=read(p)
    assert not registered['GT_open_attempts'] and len(registered['units'])==148
    assert registered['opponents']==sha(kd.OUT/'before_GT.json')
    assert registered['primary']==sha(independent.OUT/'before_GT.json')
    official=read(kd.OUT/'official.json')
    assert official['seal']==registered['opponents'] and official['official']['total_tasks']==3552
    rows, costs, values=[],[],{}
    effects=defaultdict(list)
    missing=[]
    grouped=defaultdict(list)
    for x in registered['units']:
        grouped[x['direction']].append(x)
    for d,units in sorted(grouped.items()):
        tasks=defaultdict(list)
        for u in units:
            tasks['P'].append(u['primary'])
            for view,s in u['views'].items():
                if s['tag'] is None:
                    missing.append([d,u['video'],view])
                for x in s['tasks']:
                    tasks[x['method']].append(x)
        scores, stats = {},{}
        for method,arm in tasks.items():
            if len(arm)==len(units):
                scores[method],stats[method],error=result(arm)
                assert error<=1e-9
        reference=scores['P']['HOTA']
        for mode in fair.OPPONENTS:
            if mode not in scores:
                rows.append([d,mode,reference,'—','—','不齐'])
                continue
            by=defaultdict(lambda:np.zeros((2,2,19)))
            for v,a in stats['P'].items():
                key=recording(v) if gaze.PAIRS[d][1]=='SportsMOT' else v
                by[key]+=np.stack((a,stats[mode][v]))
            x=np.stack([z for _,z in sorted(by.items())])
            n=len(x)
            orig=hota(x.sum(0))
            np.testing.assert_allclose(orig,[reference,scores[mode]['HOTA']],rtol=0,atol=1e-9)
            boot=hota(x[np.random.RandomState(0).randint(n,size=(2000,n))].sum(axis=1)) if n>4 else np.tile(orig,(2000,1))
            difference=boot[:,0]-boot[:,1]
            interval=np.quantile(difference,[.025,.975]).tolist() if n>4 else None
            effects[mode].append(difference)
            rows.append([d,mode,reference,scores[mode]['HOTA'],float(orig[0]-orig[1]),
                         f'[{interval[0]:+.3f}, {interval[1]:+.3f}]' if interval else '点估计'])
        values[d]=scores
        for view in kd.VIEWS:
            matched=[(u,u['views'][view]) for u in units if u['views'][view]['tag'] is not None]
            tally=Counter(s['tag'] for _,s in matched)
            comparison=np.asarray([[u['main_calls'],s['options'][s['tag']][0],
                                    u['main_tokens'],s['options'][s['tag']][1]] for u,s in matched],np.int64)
            costs.append([d,view,f'{len(matched)}/{len(units)}',
                          *comparison.reshape(-1,4).sum(axis=0).tolist(),dict(sorted(tally.items()))])
    macro={}
    for method,draws in sorted(effects.items()):
        if len(draws)==6:
            val=np.mean([a['P']['HOTA']-a[method]['HOTA'] for a in values.values()])
            macro[method]=dict(point=float(val),ci=np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist())
    write(PUBLIC/(NAME+'.json'),dict(seal=sha(p),directions=values,rows=rows,macro=macro,
           costs=costs,missing=missing,GT_open_attempts=0,teacher_calls=0))
    doc='# 同时匹配问答与视觉 token 的全量比较\n\n'
    doc+='对照使用为每个视频实际费用不少于 FACE 的最接近封存训练档。按费用决定档位，统一保留单框、双视野、软蒸馏与池化。\n\n'
    doc+=table(['方向','对照','FACE HOTA','对照','差','95% 簇区间'],
               [[f'{v:.3f}' if isinstance(v,float) else v for v in row] for row in rows])
    doc+='\n\n'+table(['方向','对照视野','匹配视频','主调用','对照调用','主 token','对照 token','对照档'],costs)
    doc+='\n\n'+table(['对照','六向宏差','95% 条件区间'],
                        [[m,f"{x['point']:+.3f}",f"[{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"] for m,x in macro.items()])
    doc+='\n\nKITTI 为点估计，跨域宏区间固定 KITTI。该结果复用现有开发数据和已经完成的官方统计，无新增训练或预测。'
    doc+=' [规则和局限](face_visual_budget_dominance_20261202_PROTOCOL.md)\n'
    (PUBLIC/(NAME+'.md')).write_text(doc,encoding='utf-8')
    print(macro,missing,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','evaluate'))
    globals()[parser.parse_args().phase]()
