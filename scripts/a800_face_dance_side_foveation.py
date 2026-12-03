"""Spend the same Dance side-branch budget on coverage of unseen continuous identities."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_dance_dual_pareto as curve
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_side_foveation_20261203'
OUT = curve.OUT.with_name(NAME)
ARM = 'SIDE_COVER'
dual, gaze, read, sha, write = curve.dual,curve.gaze,curve.read,curve.sha,curve.write


class Coverage:
    def __init__(self):
        self.cursor = self.credit = self.released = self.used = 0
        self.visible, self.start = {}, {}
        self.original, self.requested = set(), set()
        self.trace = []

    def choose(self, observations, requests, original):
        t = requests[0]['frame_id']
        for row in observations[self.cursor:]:
            f,tr = row['frame_id'],row['track_id']
            assert f <= t
            if self.visible.get(tr) != f-1:
                self.start[tr] = f
            self.visible[tr] = f
        self.cursor = len(observations)
        n = len(original)
        self.credit += n
        self.released += n
        choices = {}
        for i,r in enumerate(requests):
            k = r['track_id']
            assert r['frame_id']==t and self.visible[k]==t
            key=k,self.start[k]
            if i in original:
                self.original.add(key)
            if key not in self.requested:
                choices.setdefault(key,i)
        order = sorted(choices,key=lambda k:(-k[1],k[0]))[:self.credit]
        self.requested.update(order)
        self.credit -= len(order)
        self.used += len(order)
        assert self.used <= self.released
        self.trace.append(dict(frame=t,new=[[k,f] for k,f in order],released=self.released,used=self.used))
        return [choices[k] for k in order]


class CoverageTeacher(dual.DualTeacher):
    def begin(self,arm,episodes):
        self.cover = Coverage()
        super().begin(arm,episodes)

    def side_indices(self,spec,requests):
        original = super().side_indices(spec,requests)
        return self.cover.choose(spec['observations'],requests,original)


def contract():
    clock=Coverage()
    history=[dict(frame_id=1,track_id=5),dict(frame_id=1,track_id=4)]
    assert clock.choose(history,history,[0])==[1]
    history+= [dict(frame_id=2,track_id=4),dict(frame_id=2,track_id=5)]
    assert clock.choose(history,history[-2:],[0])==[1]
    history.append(dict(frame_id=3,track_id=4))
    assert clock.choose(history,history[-1:],[0])==[]
    history.append(dict(frame_id=4,track_id=5))
    assert clock.choose(history,history[-1:],[])==[0]
    assert (clock.released,clock.used)==(3,3) and len(clock.requested)==3
    print('PASS prefix credit and reset after a gap',flush=True)


def coverage():
    guard=gaze.generation_guard()
    contract()
    before = curve.OUT/'before_GT.json'
    runs = curve.collect(before)
    result,groups={},defaultdict(Counter)
    for (tag,d,v,arm),(task,u) in runs.items():
        if tag!='F15' or arm!='RSI_ANY':
            continue
        parent = Path(task['folder']).parent.parent
        obs=gaze.subset_metadata('Dance',v)['videos'][v]['observations']
        proof = parent/'dual_sealed.json'
        assert read(before)['units'][str(proof)]==sha(proof)
        books = {}
        for key in ('dual_actions.json','dual_batches.json'):
            assert sha(parent/key)==u['files'][key]
            books[key]=read(parent/key)
        obs=[dict(frame_id=f,track_id=k) for f,k in obs]
        requests={a['key']:a for a in books['dual_actions.json']}
        stats=Coverage()
        end=0
        for b in books['dual_batches.json']:
            while end<len(obs) and obs[end]['frame_id']<=b['frame']:
                end+=1
            rows=[requests[k] for k in b['keys']]
            originals=[i for i,a in enumerate(b['answers']) if 'side_probability' in a]
            stats.choose(obs[:end],rows,originals)
        assert stats.released==u['cost'].get('side_calls',0)
        r=dict(original_segments=len(stats.original),new_segments=len(stats.requested),
               original_calls=stats.released,new_calls=stats.used)
        groups[d].update(r)
        result[f'{d}/{v}']=dict(counts=r,trace=stats.trace,seal=sha(proof))
    assert len(result)==50 and not guard
    eligible=all(x['new_segments']>=1.1*x['original_segments'] for x in groups.values())
    write(OUT/'plan.json',dict(input=sha(before),cases=result,coverage=groups,eligible=eligible,GT_open_attempts=0))
    print('COVERAGE',dict(groups),'eligible',eligible,flush=True)


def worker(slot):
    guard=gaze.generation_guard()
    dual.parts.configure_worker()
    tasks, source=dual.live.harness()
    a=read(OUT/'admission.json')
    p=OUT/'plan.json'
    assert a['plan']==sha(p) and a['source']==source
    plan=read(p)
    start=perf_counter()
    teacher=CoverageTeacher(OUT/f'worker_{slot}.sqlite')
    units, traces={},{}
    for i in a['shards'][slot]:
        u=tasks[i]
        c=u['case']
        d,v=c['pair'],c['evaluated_video']
        scope=f'{d}/{v}'
        path,pin=dual.run_dual(u,teacher,tag='F15',run_root=OUT,reference=False,methods=('RSI_ANY',))
        file=Path(path).with_name('side_trace.json')
        if not file.exists():
            assert teacher.cover.trace==plan['cases'][scope]['trace']
            assert not guard
            write(file,teacher.cover.trace)
        assert read(file)==plan['cases'][scope]['trace']
        traces[str(file)]=sha(file)
        units[path]=pin
    teacher.hook.remove()
    proof=teacher.client.backend.seal_frozen()
    assert not guard and proof['frozen_parameters_unchanged'] and not teacher.client.stats['cache_hits']
    write(OUT/f'worker_{slot}.json',dict(units=units,traces=traces,proof=proof,
                                        wall=perf_counter()-start,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    plan=OUT/'plan.json'
    z=read(plan)
    if not z['eligible']:
        print('SKIP GPU at registered coverage gate',flush=True)
        return
    prescribed=read(curve.OUT/'admission.json')
    assert z['input']==sha(curve.OUT/'before_GT.json') and not z['GT_open_attempts']
    cards,snapshot=dual.parts.admit()
    pin=OUT/'admission.json'
    if not pin.is_file():
        write(pin,dict(prescribed,plan=sha(plan),new_inventory=snapshot))
    a=read(pin)
    jobs=[(i,g) for i,g in enumerate(a['gpus']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(g in cards for _,g in jobs)
    start=perf_counter()

    def run(job):
        i,g=job
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_dance_side_foveation','worker',str(i)],
                           stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True)

    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    units,workers,traces={},{},{}
    for i in range(len(a['gpus'])):
        f=OUT/f'worker_{i}.json'
        w=read(f)
        assert not w['GT_open_attempts'] and w['proof']['frozen_parameters_unchanged']
        units.update(w['units'])
        traces.update(w['traces'])
        workers[str(f)]=sha(f)
    reference=curve.collect(curve.OUT/'before_GT.json')
    for p,h in units.items():
        file=Path(p)
        m=read(file)
        task=m['tasks'][0]
        assert sha(file)==h and not m['GT_open_attempts']
        d,v=task['pair'],task['video']
        control,original=reference['F15',d,v,'TEXT']
        _,state=reference['F15',d,v,'RSI_ANY']
        assert m['files']['dual_actions.json']==original['files']['actions.json']
        assert (m['calls'],m['cost']['tokens'])==(original['calls'],original['cost']['tokens'])
        assert m['cost'].get('side_calls',0)==z['cases'][f'{d}/{v}']['counts']['new_calls']
        assert m['cost'].get('side_calls',0)<=state['cost'].get('side_calls',0)
        meta=gaze.subset_metadata('Dance',v)
        assert m['direct_digest']==dual.mask_digest(gaze.mask_from_seal(Path(control['folder']),meta))
        assert all(sha(file.parent/p)==h for p,h in m['files'].items())
    assert not guard and len(units)==len(traces)==50
    write(OUT/'before_GT.json',dict(units=units,workers=workers,traces=traces,admission=sha(pin),
                                  plan=sha(plan),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    plan=read(OUT/'plan.json')
    if not plan['eligible']:
        print('No new predictions under the registered coverage gate',flush=True)
        return
    file=OUT/'before_GT.json'
    before=read(file)
    assert not before['GT_open_attempts'] and before['plan']==sha(OUT/'plan.json')
    assert before['admission']==sha(OUT/'admission.json')
    assert all(sha(Path(p))==h for p,h in (before['units']|before['workers']|before['traces']).items())
    latest={}
    for p in before['units']:
        f=Path(p)
        receipt=read(f)
        assert not receipt['GT_open_attempts'] and all(sha(f.parent/k)==h for k,h in receipt['files'].items())
        task=receipt['tasks'][0]
        gaze.verify_predictions(Path(task['folder']))
        latest[task['pair'],task['video']]=dict(task,method=ARM),receipt
    assert len(latest)==50
    runs={}
    for root in (curve.OUT,dual.OUT):
        seal,official=(root/k for k in ('before_GT.json','official_receipts.json'))
        pins=read(official)
        assert pins['source']==sha(seal) and all(sha(Path(p))==h for p,h in pins['receipts'].items())
        runs.update(curve.collect(seal))
    all_tasks=[r for r,_ in latest.values()]
    official=evaluate_many(all_tasks,max_workers=16,use_cache=False)
    pins={}
    for task in all_tasks:
        dest=Path(task['folder'])
        p=dest/'official_completion.json'
        m=read(p)
        assert m['status']=='PASS' and m['prediction_seal_sha256']==sha(dest/'predictions_seal.json')
        assert m['detailed_sha256']==sha(dest/'results/pedestrian_detailed.csv')
        pins[str(p)]=sha(p)
    write(OUT/'official_receipts.json',dict(source=sha(file),receipts=pins))
    groups,comparisons,cost,gates={}, {}, {}, {}
    for d in dual.parent.DIRECTIONS:
        videos=sorted(v for c,v in latest if c==d)
        assert len(videos)==25
        choices={ARM:[latest[d,v] for v in videos]}
        for tag,a in (('F15','RSI_ANY'),('F25','TEXT')):
            choices[f'{tag}_{a}']=[runs[tag,d,v,a] for v in videos]
        by=defaultdict(dict)
        groups[d],cost[d]={},{}
        for a,rows in choices.items():
            groups[d][a],per_video,error=result([r for r,_ in rows])
            assert error==0.
            for v,value in per_video.items():
                by[v][a]=value
            counter=Counter()
            for _,u in rows:
                counter.update(u['cost'])
                counter.update(wall=u['wall'])
            cost[d][a]=dict(counter)
        comparisons[d]={a:dual.parent.archive.intervals(by,ARM,a,False) for a in ('F15_RSI_ANY','F25_TEXT')}
        gates[d]={}
        for a,p in comparisons[d].items():
            x,y=groups[d][ARM],groups[d][a]
            t0,t1=cost[d][ARM],cost[d][a]
            f25=a=='F25_TEXT'
            gates[d][a]=dict(hota=p['delta']>=0 if f25 else p['delta']>0,
                             recall=x['DetRe']>=y['DetRe']-1,
                             visual=t0['tokens']<t1['tokens'] if f25 else t0['tokens']==t1['tokens'],
                             wall=t0['wall']<=t1['wall'])
    p=dual.parts.PUBLIC/NAME
    z=dict(scores=groups,gates=gates,comparisons=comparisons,coverage=plan['coverage'],
           cost=cost,official=official,official_pin=sha(OUT/'official_receipts.json'),GT_open_attempts=0,source=sha(file),
           seconds=before['seconds'],passed=all(all(q['F15_RSI_ANY'].values()) for q in gates.values()))
    write(p.with_suffix('.json'),z)
    heading=('HOTA','DetRe','DetA','AssA','IDF1','TP50','FP50','rows')
    p.with_suffix('.md').write_text('\n\n'.join([
        '# Dance F15 在固定视线下优先读取未观察轨迹',
        f'预注册两向低费晋级为 {z["passed"]}。两方向各 25 视频、425 表达。',
        table(['方向','方法',*heading],[[d,a,*[x[m] for m in heading]] for d,w in groups.items() for a,x in w.items()]),
        table(['方向','对照','HOTA 差','95% 录像区间'],
              [[d,a,v['delta'],ci(v['ci95'])] for d,w in comparisons.items() for a,v in w.items()]),
        table(['方向','原观察段','新观察段','原旁证调用','新旁证调用'],
              [[d,*x.values()] for d,x in plan['coverage'].items()]),
        table(['方向','方法','视觉调用','视觉 token','语言侧旁证','侧语言 token','累计秒'],
              [[d,a,x['calls'],x['tokens'],x.get('side_calls',0),x.get('side_language',0),x['wall']]
               for d,w in cost.items() for a,x in w.items()]),
        table(['方向','对照','HOTA','召回','视觉费用','墙钟'],
              [[d,a,*['通过' if v else '未过' for v in x.values()]] for d,w in gates.items() for a,x in w.items()]),
        f'50 套新预测先封存后从官方 GT 独立评测，精确聚合差 0.0。真实运行和前缀因果重放完整用时 {z["seconds"]:.2f} 秒。'
        '直接问答与 F15 逐录像完全一致，旁证由同一组冻结特征产生，目标 GT 打开 0。',
        f'[协议]({NAME}_PROTOCOL.md)'
    ])+'\n')
    print('RESULT',gates,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('coverage','launch','worker','evaluate'))
    p.add_argument('slot',type=int,nargs='?')
    args=p.parse_args()
    if args.phase=='worker':
        worker(args.slot)
    else:
        globals()[args.phase]()
