"""One predeclared physical video per target, with isolated generation and evaluation."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard
from flex_uda.active.audited_counts import CountAuditFixation, QueryMassAudit
from flex_uda.presence.predictions import seal_mask, verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_frame_appearance import OUT as FEATURES
from scripts.a800_face_prefix_pilot import stream
from scripts.a800_face_stream25 import CurrentFrameTeacher, PUBLIC, V6, cases, read
from scripts.a800_face_stream25_counts import KD, RAW, CONTROLS

OUT = V6.parent / 'face_audited_counts_pilot_20261201'
VIDEO = {'Dance':'dancetrack0004', 'KITTI-V2':'0005', 'SportsMOT':'v_00HRwkvvjtQ_c001'}


def contract():
    audit = QueryMassAudit(4)
    p = np.array([[0.,.2,.3],[.9,.7,.6],[0.,0.,0.],[1.,1.,1.]])
    corrected, rate = audit.estimates(p)
    assert np.array_equal(p,corrected) and audit.weight() == .5
    queries = np.array([0,0,1,2,3])
    tracks = np.array([0,1,1,2,0])
    teacher = np.array([1.,.8,0.,.8,.2])
    audit.observe(p, corrected, queries, tracks, teacher)
    corrected, rate = audit.estimates(p)
    np.testing.assert_allclose(rate,corrected.mean(1))
    assert np.array_equal(np.argsort(p,axis=1,kind='stable'),np.argsort(corrected,axis=1,kind='stable'))
    assert audit.samples.tolist() == [2,1,1,1] and audit.weight() == .5
    before = audit.loss.copy()
    audit.observe(p, corrected, queries, tracks, teacher)
    expected = [np.sum((mat[queries,tracks]-teacher)**2) for mat in (p,corrected)]
    np.testing.assert_allclose(audit.loss-before,expected)
    # Feed a full and a truncated sequence through the actual ranker on CPU.
    def replay(frames):
        rng = np.random.RandomState(9)
        ranker = CountAuditFixation(['red','blue'],rng.rand(2,3,256),None,device='cpu')
        log = []
        for t in range(1,frames+1):
            ids = np.arange(8*t,8*t+8)
            scores = ranker.step(t,ids,rng.rand(8,4),rng.rand(8,768),np.ones(8,bool),rng.randn(2,8),
                                 lambda q,k: ((q+k+t)%3)/2)
            log.append((scores.copy(),ranker.count))
        return log,ranker
    full, learner = replay(6)
    shorter, _ = replay(3)
    assert learner.mass.samples.sum() == len(learner.audit_rows) == learner.action_stats['audits']
    assert 0 < len(learner.audit_rows) < learner.count
    for (s,k),(b,j) in zip(full,shorter):
        assert k==j and np.array_equal(s,b)
    print('PASS: mass, ordering, pre-answer proper loss and real-ranker prefix replay')


def generate(pair):
    import torch
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.16)
    guard = generation_guard()
    model,target = PAIRS[pair]
    video = VIDEO[target]
    case, = [c for c in cases() if c['pair']==pair and c['evaluated_video']==video]
    root = OUT/pair/video
    root.mkdir(parents=True,exist_ok=True)
    if (root/'sealed.json').exists():
        saved=read(root/'sealed.json')
        for task in saved['tasks']:
            verify_predictions(Path(task['folder']))
        assert file_sha(root/'audit.json')==saved['audit_sha'] and file_sha(root/'answers.jsonl')==saved['answers_sha']
        return
    assert file_sha(Path(case['temporal_queries']))==case['temporal_queries_sha256']
    fp = FEATURES/target/video
    assert file_sha(fp/'features.npy') == read(fp/'receipt.json')['fresh_sha']
    teacher = CurrentFrameTeacher(root/'teacher.sqlite')
    held = []
    def factory(*args):
        held.append(CountAuditFixation(*args))
        return held[0]
    extra = {}
    start = time.perf_counter()
    scores, answers, stats = stream(case,teacher,root,ranker_class=factory,extra_readouts=extra,
                                    external_budget=False,feature_root=FEATURES)
    elapsed = time.perf_counter()-start
    client = teacher.client
    cost = dict(client.stats)
    assert cost['cache_hits']==0 and cost['new_calls']==stats['actual_calls']==len(answers)
    assert [a['key'] for a in answers] == [k for b in teacher.batches for k in b['keys']]
    client.close()
    archived=read(RAW/pair/video/'sealed.json')
    assert stats['actual_calls']==archived['stats']['actual_calls']==read(KD/'units'/pair/video/'sealed.json')['calls']
    ranker=held[0]
    audit=ranker.audit_rows
    assert len(audit)==ranker.mass.samples.sum()
    extra.pop('diagnostic')
    md=subset_metadata(target,video)
    tasks=[]
    for name,values in dict(AUDIT_RSI=scores,**extra).items():
        assert np.isfinite(values).all()
        path=root/name
        path.mkdir(exist_ok=True)
        seal_mask(path,md,values.ravel()>0,target=target,model=model,method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=video,folder=str(path),method=name))
    atomic_json(root/'audit.json',audit)
    atomic_json(root/'batches.json',teacher.batches)
    (root/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
    assert not guard
    atomic_json(root/'sealed.json',dict(tasks=tasks,stats=stats,wall=elapsed,cost=cost,GT_open_attempts=len(guard),
               audit_calls=len(audit),covered_queries=int((ranker.mass.samples>0).sum()),queries=ranker.nq,
               loss=ranker.mass.loss.tolist(),weight=float(ranker.mass.weight()),weight_sha=EXPECTED_WEIGHT_SHA,
               batches_sha=file_sha(root/'batches.json'),answers_sha=file_sha(root/'answers.jsonl'),audit_sha=file_sha(root/'audit.json')))
    print(pair,stats,elapsed,flush=True)


def seal():
    tasks=[]
    units={}
    for pair,(_,target) in PAIRS.items():
        video=VIDEO[target]
        root=OUT/pair/video
        item=read(root/'sealed.json')
        for f,key in [('audit.json','audit_sha'),('answers.jsonl','answers_sha'),('batches.json','batches_sha')]:
            assert item[key]==file_sha(root/f)
        for t in item['tasks']:
            verify_predictions(Path(t['folder']))
        tasks.extend(item['tasks'])
        units[pair]=file_sha(root/'sealed.json')
    assert len(tasks)==18
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks,units=units))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    master=OUT/'all_sealed_before_GT.json'
    tasks=read(master)['tasks']
    evaluate_many(tasks,max_workers=8)
    report={}
    for pair,(_,target) in PAIRS.items():
        v=VIDEO[target]
        item=read(OUT/pair/v/'sealed.json')
        previous=read(RAW/pair/v/'sealed.json')
        controls=read(KD/'units'/pair/v/'sealed.json')
        allowed={f'FIXED4800_{k}_MATCH25' for k in CONTROLS.values()}
        comparisons=[t for t in previous['tasks'] if t['method']=='DIRECT']
        comparisons += [t for t in controls['tasks'] if t['method'] in allowed]
        assert len(comparisons)==4 and read(master)['units'][pair]==file_sha(OUT/pair/v/'sealed.json')
        metrics=pool(item['tasks']+comparisons)
        report[pair]=dict(video=v,metrics={k.split('/')[1]:r['HOTA'] for k,r in metrics.items()},
            calls=item['stats']['actual_calls'],audit=item['audit_calls'],queries=item['queries'],
            covered=item['covered_queries'],weight=item['weight'],brier=(np.array(item['loss'])/item['audit_calls']).tolist(),
            wall=item['wall'],stats=item['stats'],GT_open_attempts=item['GT_open_attempts'])
    atomic_json(PUBLIC/'face_audited_counts_20261201.json',dict(report=report,seal=str(master),seal_sha=file_sha(master)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['contract','generate','seal','evaluate'])
    p.add_argument('--pair',choices=sorted(PAIRS))
    args=p.parse_args()
    if args.phase=='generate':
        generate(args.pair)
    else:
        globals()[args.phase]()

