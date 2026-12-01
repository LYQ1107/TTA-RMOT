"""Online fixation with a common value scale for a new question and a revisit."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from flex_uda.active.opportunity_fixation import OpportunityReview, contract
from scripts.a800_face_directed_revisit import Gaze
from scripts.a800_face_displaced_gaze import (ORIGINAL, INPUT, PAIRS, READS, Reader, Teacher,
    ControlledMeasurements, sample, stream, generation_guard, read, file_sha, atomic_json,
    subset_metadata, seal_mask, admit, configure_worker, verify_unit, verify_predictions)
from scripts.a800_face_shared_scene_report import PUBLIC, metrics, task
from scripts.a800_face_measurement_tables import table

OUT=ORIGINAL.parent/'face_opportunity_20261201'
ARMS=('FIXED','RECURSIVE')


class GazeWithCost(Gaze):
    def __init__(self,*args,reader,adaptive):
        super().__init__(*args,reader=reader,arm='PARENT')
        self.review=OpportunityReview(adaptive)
        self.spent=set()
        self.receipts=[]

    def select(self,parent,excluded,fixed,rsi):
        if fixed is None:
            chosen=parent
            original_value=used_value=self.review.price(parent)
        else:
            chosen,original_value,used_value=self.review.compare(parent,excluded)
        self.quote=dict(frame=int(self.now),eligible=fixed is not None,parent=parent,selected=chosen,
            replaces=chosen!=parent,original_value=original_value,used_value=used_value,
            parent_previously_asked=parent in self.spent,selected_previously_asked=chosen in self.spent)
        return chosen

    def local_evidence(self,frame,tracks,q,k,y):
        keys=[(int(a),int(tracks[b])) for a,b in zip(q,k,strict=True)]
        assert keys[-1]==self.quote['selected']
        self.spent.update(keys)
        self.receipts.append(dict(self.quote,answer=float(y[-1])))
        return super().local_evidence(frame,tracks,q,k,y)


class Clock(ControlledMeasurements):
    def ask(self,spec,reqs):
        source,seal=self.upstream['PARENT']
        name=str(reqs[0]['frame_id'])+'.json'
        assert file_sha(source/'batches'/name)==seal['batches'][name]
        old=read(source/'batches'/name)
        assert len(old['reqs'])==len(reqs)
        atomic_json(self.folder/'forecasts'/name,self.gaze[0].quote)
        self.cost['logical']+=len(reqs)
        return self.draw(spec,reqs,old,'online')


def run(c,arm,teacher,guard):
    p,v=c['pair'],c['evaluated_video']
    d=OUT/arm/p/v
    if (d/'sealed.json').is_file():
        verify_unit(d)
        return
    (d/'forecasts').mkdir(parents=True,exist_ok=True)
    upstream={}
    for a in ('PARENT','RSI','FIXED'):
        src=ORIGINAL/a/p/v
        s=read(src/'sealed.json')
        assert not s['GT_open_attempts'] and file_sha(src/'actions.json')==s['actions']
        upstream[a]=src,s
    held=[]
    def build(*args):
        g=GazeWithCost(*args,reader=Reader(c),adaptive=arm=='RECURSIVE')
        held.append(g)
        return g
    client=Clock(c,arm,d,teacher,upstream,held)
    reads={}
    start=time.perf_counter()
    _,paid,stats=stream(c,client,d,ranker_class=build,extra_readouts=reads,
        feature_root=INPUT/'student'/p,external_budget=False)
    elapsed=time.perf_counter()-start
    prior=read(upstream['PARENT'][0]/'actions.json')
    assert [r['frame_id'] for r in paid]==[r['frame_id'] for r in prior]
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in paid)
    assert not guard and len(paid)==client.cost['logical']==stats['actual_calls']
    tasks=[]
    md=subset_metadata(c['target'],v)
    for name in READS:
        dest=d/name
        dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(reads[name]>0).ravel(),target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=0)
        verify_predictions(dest)
        tasks.append(dict(pair=p,video=v,method=name,folder=str(dest)))
    atomic_json(d/'choices.json',held[0].receipts)
    atomic_json(d/'actions.json',paid)
    files=[d/'choices.json',d/'actions.json',*sorted((d/'forecasts').glob('*.json')),*[f for f,_ in teacher.logs]]
    counts=Counter()
    for r in held[0].receipts:
        q=read(d/'forecasts'/(str(r['frame'])+'.json'))
        assert all(q[k]==r[k] for k in ('frame','eligible','replaces','original_value','used_value'))
        counts['eligible']+=int(r['eligible'])
        counts['replaced']+=int(r['replaces'])
        counts['displaced_unasked']+=int(r['replaces'] and not r['parent_previously_asked'])
        counts['actual_yes_displaced']+=int(r['replaces'] and r['answer']>.5)
        counts['actual_no_displaced']+=int(r['replaces'] and r['answer']<=.5)
        if r['replaces']:
            assert r['used_value']>r['original_value'] and r['selected_previously_asked']
    atomic_json(d/'sealed.json',dict(tasks=tasks,files={str(f.relative_to(d)):file_sha(f) for f in files},
        cost=dict(client.cost),counts=dict(counts),GT_open_attempts=0,wall_seconds=elapsed,fit_seconds=stats['adapt_and_emit_sec']))


def evaluate():
    index=read(OUT/'before_eval.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in index['units'].items())
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(index['tasks'],max_workers=8))
    prior=read(PUBLIC/'face_directed_revisit_20261201.json')['results']
    controls=read(PUBLIC/'face_displaced_results_20261201.json')['results']
    rows=[];cost_rows=[];stored={};effect=[]
    for p in PAIRS:
        vids=[c['evaluated_video'] for c in sample() if c['pair']==p]
        arms={}
        for arm in ARMS:
            paths=[OUT/arm/p/v for v in vids]
            scor={r:metrics([task(d,r) for d in paths]) for r in READS}
            total=Counter()
            for d in paths:
                z=read(d/'sealed.json')
                total.update(z['cost']);total.update(z['counts'])
                total.update(wall=z['wall_seconds'],fit=z['fit_seconds'])
            cost_rows.append([p,arm,total['logical'],total['eligible'],total['replaced'],total['displaced_unasked'],
                total['actual_yes_displaced'],total['actual_no_displaced'],total['physical_fresh'],total['physical_restored'],
                total['wall'],total['physical_seconds']])
            arms[arm]=dict(scores=scor,counts=total)
        orig=prior[p]['PARENT']['metrics']['CONFIRMED']['HOTA']
        old=prior[p]['RSI']['metrics']['CONFIRMED']['HOTA']
        fix=arms['FIXED']['scores']['CONFIRMED']['HOTA']
        rs=arms['RECURSIVE']['scores']
        h=rs['CONFIRMED']['HOTA']
        control=controls[p]['controls']
        rows.append([p,orig,old,fix,h,h-orig,h-old,h-fix,h-control['100/SINGLE'],
                     h-max(x for k,x in control.items() if k.startswith('25/'))])
        effect.append([p,rs['VISUAL']['HOTA'],rs['CARRY']['HOTA'],h,rs['CONFIRMED']['DetA'],rs['CONFIRMED']['AssA'],rs['CONFIRMED']['IDF1']])
        stored[p]=dict(arms=arms,controls=control)
    avg=np.mean([r[1:] for r in rows],axis=0).tolist()
    name='face_opportunity_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=stored,means=avg,seal=file_sha(OUT/'before_eval.json'),root=str(OUT)))
    (PUBLIC/(name+'.md')).write_text('# 同一价值尺度上的新问题与回访\n\n'+
        '冻结学生与双视野教师，六个方向各两个开发视频，25% 原预算。各臂只学习自己在当前及既往实际购买的回答。表内 HOTA 为域内官方聚合后取六方向均值。\n\n'+
        table(['方向','原注视','旧递归回访','计成本固定','计成本递归','较原注视','较旧递归','较计成本固定','较满费单框','较最强同费蒸馏'],rows+[['六向均值',*avg]])+
        '\n\n'+table(['方向','递归原视觉','递归沿用旧答','递归两次确认','DetA','AssA','IDF1'],effect)+
        '\n\n'+table(['方向','策略','逻辑调用','有备选批','换题','被替换的首次注视','改问答 Yes','改问答 No','新物理样本','断点复用','混合墙钟秒','新前向秒'],cost_rows)+
        '\n\n完全相同的问题固定真实软回答，改变的物理批次优先使用已封存的同输入批次。墙钟含回放与记录。完整预测封存后才独立打开 GT。已开发视频先导只用于判断机制是否值得扩大。\n\n[预注册公式](face_opportunity_protocol_20261201.md) · [全部指标和成本](face_opportunity_20261201.json) · [原名额的实测机会成本](face_displaced_results_20261201.md)\n')
    print(avg,flush=True)


def launch():
    contract()
    cards,snap=admit()
    assert cards
    jobs=sorted([(c,a) for c in sample() for a in ARMS],key=lambda x:-x[0]['logical_budget'])
    loads=Counter({d:0 for d in cards});schedule={d:[] for d in cards}
    for c,a in jobs:
        gpu=min(cards,key=lambda d:loads[d]);schedule[gpu].append([c,a]);loads[gpu]+=c['logical_budget']
    log=OUT/'logs';log.mkdir(parents=True,exist_ok=True)
    atomic_json(log/'admission.json',dict(snapshot=snap,allocation=schedule,memory_fraction=.16))
    def work(g):
        with (log/(g+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_opportunity','worker','--gpu',g],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(work,[g for g in cards if schedule[g]]))
    index={};tasks=[]
    for c,a in jobs:
        d=OUT/a/c['pair']/c['evaluated_video']
        s=verify_unit(d);tasks.extend(s['tasks']);index[str(d)]=file_sha(d/'sealed.json')
    assert (len(index),len(tasks))==(24,72)
    atomic_json(OUT/'before_eval.json',dict(units=index,tasks=tasks))
    subprocess.run([sys.executable,'-m','scripts.a800_face_opportunity','evaluate'],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['launch','worker','evaluate'])
    parser.add_argument('--gpu')
    args=parser.parse_args()
    if args.mode=='launch':launch()
    elif args.mode=='evaluate':evaluate()
    else:
        configure_worker();guard=generation_guard()
        teacher=Teacher(OUT/'logs'/('worker'+args.gpu+'.sqlite'))
        for c,a in read(OUT/'logs/admission.json')['allocation'][args.gpu]:run(c,a,teacher,guard)
        if teacher.client:teacher.client.close()
