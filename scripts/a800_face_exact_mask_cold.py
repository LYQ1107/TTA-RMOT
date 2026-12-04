"""Paired source parity and same-A800 full cold benchmark for exact masks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, time_ns

from scripts import a800_face_raw_reuse as raw
from scripts.a800_face_causal_raw_frontend import SOURCE_PYDEPS, SOURCE_PYTHON

ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('FACE_EXACT_MASK_OUTPUT','/dev/shm/face_exact_mask_cold_20261204'))
PRIOR=OUT.with_name('face_age10_pareto_20261204')/'cold'
COLD=OUT/'cold'
read,write,sha=raw.read,raw.write,raw.sha
cold,gaze=raw.cold,raw.gaze
ARMS=('F15','F25','EARLY','FULL_SINGLE','FULL_FACE')
WATCH=dict(cold.WATCH)
JOBS=(('C1','R1',('BASE','BROADCAST')),('C2','R1',('BASE','BROADCAST')),
      ('C2','R2',('BROADCAST','BASE')),('C3','R1',('BROADCAST','BASE')))


def pin(p):
    return [str(p),sha(p)]


def verified(s):
    p=Path(s[0])
    assert sha(p)==s[1]
    return read(p)


def environment(gpu):
    root=str(Path(raw.__file__).resolve().parents[1])
    path=os.pathsep.join((str(ROOT),root,str(Path(root)/'compat'),SOURCE_PYDEPS,
                         str(Path('/dev/shm/face_query_fanout_20261204/runtime'))))
    return dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONPATH=path,
                PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1')


def admitted():
    snap=cold.snapshot()
    cards=[k for k,x in sorted(snap.items(),key=lambda item:(len(item[1]['jobs']),
                -int(item[1]['memory.free']),int(item[0])))
           if not x['jobs'] and int(x['memory.free'])>=45*1024 and cold.admitted(x)]
    return snap,cards


def source_args(d,dest,variant):
    return [SOURCE_PYTHON,'-u',str(ROOT/'a800_face_mask_source.py'),d,WATCH[d],str(dest),variant]


def source_job(entry):
    d,r,order,gpu=entry
    results={}
    for variant in order:
        p=OUT/'source_pairs'/d/r/variant
        p.mkdir(parents=True,exist_ok=True)
        tick=perf_counter()
        snapshot=cold.snapshot()[gpu]
        assert not snapshot['jobs']
        with (p/'run.log').open('x') as log:
            subprocess.run(source_args(d,p/'data',variant),env=environment(gpu),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        actual=read(p/'data/sealed.json')
        assert not actual['GT_open_attempts'] and not actual['teacher_calls']
        write(p/'wall.json',dict(seconds=perf_counter()-tick,source=pin(p/'data/sealed.json'),before=snapshot))
        results[variant]=pin(p/'wall.json')
        print(d,r,variant,gpu,round(verified(results[variant])['seconds'],3),flush=True)
    a,b=(verified(results[k]) for k in ('BASE','BROADCAST'))
    sa,sb=verified(a['source']),verified(b['source'])
    ref=read(PRIOR/'units'/d/'F25'/'source'/'sealed.json')
    parity={k:sa['hashes'][k]==h==ref['hashes'][k] for k,h in sb['hashes'].items()}
    assert sa['elements']==sb['elements']==ref['elements']
    return dict(direction=d,rep=r,gpu=gpu,parity=parity,pairs=results,
                base=a['seconds'],broadcast=b['seconds'],checkpoint=sa['checkpoint']['checkpoint_sha256'])


def source_pairs():
    from face_mask_broadcast import check
    check()
    guard=gaze.generation_guard()
    resources,cards=admitted()
    assert len(cards)>=len(JOBS)
    args=[(*run,gpu) for run,gpu in zip(JOBS,cards[:len(JOBS)],strict=True)]
    write(OUT/'source_admission.json',dict(jobs=args,resources=resources,protocol=pin(OUT/'PROTOCOL.md')))
    with ThreadPoolExecutor(len(args)) as pool:
        rows=list(pool.map(source_job,args))
    exact=all(all(r['parity'].values()) for r in rows)
    assert not guard
    write(OUT/'source_results.json',dict(rows=rows,exact=exact,GT_open_attempts=0))
    print('SOURCE BYTE PARITY',exact,flush=True)
    assert exact


def age_hook():
    import a800_face_age10_pareto as age
    age.COLD=COLD
    return age


def cold_worker(stage,d,arm):
    age=age_hook()
    if stage=='appearance':
        age.cold_appearance(d,arm)
    else:
        age.run_cold_arm(d,arm,True)


def run_arm(d,arm,gpu):
    dest=COLD/'units'/d/arm
    marker=dest/'wall.json'
    if marker.exists():
        completed=read(marker)
        assert completed['before']['index']==gpu
        for name in ('receipt','source','appearance'):
            verified(completed[name])
        return pin(marker)
    if dest.exists():
        dest.rename(dest.with_name(f'{arm}_incomplete_{time_ns()}'))
    dest.mkdir(parents=True)
    before=cold.snapshot()[gpu]
    assert not before['jobs'] and int(before['memory.free'])>=45*1024
    env=environment(gpu)
    path=Path(__file__).resolve()
    with (dest/'method.log').open('x') as log:
        start=perf_counter()
        method=[sys.executable,'-u',str(path),'arm',d,arm]
        with subprocess.Popen(method,env=env,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT) as child:
            try:
                with (dest/'source.log').open('x') as stream:
                    subprocess.run(source_args(d,dest/'source','BROADCAST'),env=env,check=True,
                                   stdout=stream,stderr=subprocess.STDOUT)
                source_end=perf_counter()
                with (dest/'appearance.log').open('x') as stream:
                    subprocess.run([sys.executable,'-u',str(path),'appearance',d,arm],env=env,check=True,
                                   stdout=stream,stderr=subprocess.STDOUT)
                released=perf_counter()
                child.stdin.write(b'sealed\n')
                child.stdin.flush()
            finally:
                child.stdin.close()
            code=child.wait()
            if code:
                raise subprocess.CalledProcessError(code,method)
    wall=perf_counter()-start
    stamp=dest/'sealed.json'
    result=read(stamp)
    assert not result['GT_open_attempts'] and not result['teacher']['cache_hits']
    preload=read(dest/'preload.json')
    assert not preload['visual_inputs'] and not preload['GT_open_attempts']
    assert preload['weight_sha256']==result['teacher']['teacher_weight_sha256']
    write(dest/'wall.json',dict(wall_seconds=wall,before=before,after=cold.snapshot()[gpu],
               stages=dict(source=source_end-start,appearance=released-source_end,
                           method=perf_counter()-released),receipt=pin(stamp),preload=preload,
               source=pin(dest/'source/sealed.json'),appearance=pin(dest/'appearance.json')))
    print('COLD',d,arm,gpu,round(wall,3),flush=True)
    return pin(dest/'wall.json')


def launch():
    guard=gaze.generation_guard()
    test=read(OUT/'source_results.json')
    assert test['exact'] and not test['GT_open_attempts']
    snap,cards=admitted()
    COLD.mkdir(exist_ok=True,parents=True)
    p=COLD/'admission.json'
    prev=raw.cold.primary.OUT/'plan.json'
    if p.exists():
        chosen=read(p)
        assert chosen['plan']==sha(prev) and chosen['protocol']==pin(OUT/'PROTOCOL.md')
        gpu=chosen['cards']['C2']
        assert gpu in cards
    else:
        assert cards
        gpu=cards[0]
        write(p,dict(cards={'C2':gpu},plan=sha(prev),resources=snap,protocol=pin(OUT/'PROTOCOL.md')))
    receipts={arm:run_arm('C2',arm,gpu) for arm in ARMS}
    tasks=[verified(verified(r)['receipt'])['task'] for r in receipts.values()]
    assert not guard
    write(COLD/'before_GT.json',dict(units=receipts,tasks=tasks,GT_open_attempts=0,
                                    sources=dict(map(pin,(p,OUT/'source_results.json',OUT/'PROTOCOL.md')))))


def compare(current,previous,arm):
    checks={}
    folder=Path(current['task']['folder'])
    old=Path(previous['task']['folder'])
    a,b=[read(p/'predictions_seal.json') for p in (folder,old)]
    fields=lambda x:[(r['expression'],r['prediction_sha256']) for r in x['episodes']]
    checks['predictions']=fields(a)==fields(b)
    checks['answer_hashes']=current['answers_sha']==previous['answers_sha']
    checks['answered_states']=raw.signature(current,arm)==raw.signature(previous,arm)
    checks['rows']=a['prediction_rows']==b['prediction_rows']
    keys=(('samples','visual_tokens','input_tokens','batches','max_batch') if arm.startswith('FULL')
          else ('calls','tokens','batches','max_batch'))
    checks['costs']=all(current['cost'][k]==previous['cost'][k] for k in keys)
    return checks


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    seal=COLD/'before_GT.json'
    signed=read(seal)
    assert not signed['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in signed['sources'].items())
    outcome=evaluate_many(signed['tasks'],max_workers=10,use_cache=False)
    comparison={}
    for arm,receipt in signed['units'].items():
        w=verified(receipt)
        active=verified(w['receipt'])
        ref=PRIOR/'units'/'C2'/arm
        exact=compare(active,read(ref/'sealed.json'),arm)
        actual,_,err=cold.result([active['task']])
        previous,_,old_err=cold.result([read(ref/'sealed.json')['task']])
        assert err==old_err==0.
        f=Path(active['task']['folder'])/'official_completion.json'
        r=read(f)
        assert r['prediction_seal_sha256']==sha(f.parent/'predictions_seal.json')
        assert r['detailed_sha256']==sha(f.parent/'results/pedestrian_detailed.csv')
        comparison[arm]=dict(wall=w,previous_wall=read(ref/'wall.json')['wall_seconds'],exact=exact,
                             metrics=actual,previous_metrics=previous,metrics_exact=actual==previous,
                             official=pin(f),cost=active['cost'],fit=active.get('optimizer'),
                             closure=(active['observed']['adapt_and_emit_sec']+active['readout']['hold_seconds']
                                      if arm in ARMS[:3] else None))
    ratio={a:{b:comparison[b]['wall']['wall_seconds']/comparison[a]['wall']['wall_seconds']
               for b in ARMS[3:]} for a in ARMS[:3]}
    passed=(all(all(v>=2. for v in ab.values()) for ab in ratio.values())
            and all(x['closure']<4. for x in list(comparison.values())[:3])
            and all(all(x['exact'][m] for m in ('predictions','answered_states','rows','costs'))
                    and x['metrics_exact'] for x in comparison.values())
            and all(x['fit']['steps']==4800 and x['fit']['width']==9352 for x in list(comparison.values())[3:]))
    write(OUT/'cold_results.json',dict(rows=comparison,ratio=ratio,passed=passed,evaluation=outcome,
                                      predictions=pin(seal),exact_recompute_error=0.))
    print('OFFICIAL COLD GATE',ratio,passed,flush=True)


if __name__=='__main__':
    q=ArgumentParser(description=__doc__)
    q.add_argument('stage',choices=('source_pairs','launch','evaluate','appearance','arm'))
    q.add_argument('direction',nargs='?')
    q.add_argument('arm',nargs='?')
    a=q.parse_args()
    if a.stage in ('appearance','arm'):
        cold_worker(a.stage,a.direction,a.arm)
    else:
        globals()[a.stage]()
