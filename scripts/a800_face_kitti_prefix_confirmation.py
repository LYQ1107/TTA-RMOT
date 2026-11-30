"""Run the fixed prefix pilots on the remaining three KITTI validation videos."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard, margin_bank, metadata
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.presence.predictions import seal_mask, verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata, projection
from scripts.a800_face_contrast_pilot import PUBLIC
from scripts.a800_face_costed_pilot import OUT as COSTED
from scripts.a800_face_gaze_replay import CostedWithAbsolute, OUT as REPLAY
from scripts.a800_face_prefix_pilot import OUT as FIRST, OnlineTeacher, V6, stream

PAIR = 'C2'
MODEL, TARGET = PAIRS[PAIR]
VIDEOS = ('0005','0011','0013','0019')
OUT = V6.parent/'face_kitti_prefix_confirmation_20261130'


def read(path):
    return json.loads(path.read_text())


def task(video,name,folder):
    return dict(pair=PAIR,video=video,method=name,folder=str(folder))


def seal(folder, md, mat, name, guard):
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'scores.npy',mat)
    seal_mask(folder,md,mat.ravel()>0,target=TARGET,model=MODEL,method=name,GT_open_attempts=len(guard))


def native_scores(video):
    bank = margin_bank(TARGET,MODEL)
    return np.stack([bank[q['start']:q['stop']] for q in metadata(TARGET)['episodes'] if q['video_id']==video])


def generate(video):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    guard = generation_guard()
    root = OUT/video
    root.mkdir(exist_ok=True,parents=True)
    md = subset_metadata(TARGET,video)
    obs = np.asarray(md['videos'][video]['observations'])
    native = native_scores(video)
    tasks = []
    receipts = {}
    if video=='0005':
        a=FIRST/PAIR/video
        b=COSTED/PAIR/video
        c=REPLAY/'COSTED'/PAIR/video
        folders = dict(NATIVE=a/'NATIVE',DISTRIBUTED=a/'PREFIX',ABSOLUTE=c,
                       NATIVE_RANK=b/'NATIVE_RANK',EVIDENCE_RANK=b/'EVIDENCE_RANK',FIXED_RANK=b/'FIXED_RANK')
        for name,p in folders.items():
            verify_predictions(p)
            tasks.append(task(video,name,p))
        for key,p in [('DISTRIBUTED',a/'complete.json'),('COSTED',b/'receipt.json')]:
            receipts[key]=read(p)
        absolute=np.load(c/'scores.npy')
    else:
        case=next(c for c in read(V6/'registration.json')['cases'] if c['pair']==PAIR and c['evaluated_video']==video)
        seal(root/'NATIVE',md,native,'NATIVE',guard)
        tasks.append(task(video,'NATIVE',root/'NATIVE'))
        cutoff=np.unique(obs[:,0])[len(np.unique(obs[:,0]))//2]
        past=obs[:,0]<=cutoff
        for arm,cls in [('COSTED',CostedWithAbsolute),('DISTRIBUTED',PrefixRanker)]:
            d=root/arm
            d.mkdir(exist_ok=True)
            receipt=d/'receipt.json'
            if receipt.is_file():
                data=read(receipt)
                assert data['answers_sha256']==file_sha(d/'answers.jsonl')
                for t in data['tasks']:
                    verify_predictions(Path(t['folder']))
                receipts[arm]=data
                tasks.extend(data['tasks'])
                continue
            teacher=OnlineTeacher(d/'teacher.sqlite')
            extra={} if arm=='COSTED' else None
            begin=time.perf_counter()
            result,answers,stats=stream(case,teacher,d,ranker_class=cls,extra_readouts=extra)
            elapsed=time.perf_counter()-begin
            teacher_close=teacher.client.close()
            del teacher
            torch.cuda.empty_cache()
            (d/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
            check,_,_=stream(case,None,d,ranker_class=cls,cutoff=cutoff,journal=answers)
            assert np.array_equal(check[:,past],result[:,past]) and np.isnan(check[:,~past]).all()
            if extra is None:
                values={'DISTRIBUTED':result}
            else:
                atomic_json(d/'selection.json',extra.pop('diagnostic'))
                values=extra
                for t in np.unique(obs[:,0]):
                    ids=obs[:,0]==t
                    count=(result[:,ids]>0).sum(1)
                    assert all(np.array_equal(count,(mat[:,ids]>0).sum(1)) for mat in values.values())
            new=[]
            for name,mat in values.items():
                p=d/name
                seal(p,md,mat,name,guard)
                new.append(task(video,name,p))
            data=dict(**stats,stream_wall_sec=elapsed,prefix_scores_checked=int(past.sum()*len(result)),
                      cutoff=int(cutoff),prefix_max_error=0,GT_open_attempts=len(guard),
                      teacher_close=teacher_close,answers_sha256=file_sha(d/'answers.jsonl'),tasks=new)
            atomic_json(receipt,data)
            receipts[arm]=data
            tasks.extend(new)
            print(video,arm,stats['actual_calls'],round(elapsed,3),flush=True)
        absolute=np.load(root/'COSTED/ABSOLUTE/scores.npy')
    assert all(r['GT_open_attempts']==0 for r in receipts.values())
    assert receipts['DISTRIBUTED']['actual_calls']==receipts['COSTED']['actual_calls']
    at_native=projection(absolute,native>0,obs)
    p=root/'ABSOLUTE_AT_NATIVE'
    seal(p,md,at_native.astype('float32'),p.name,guard)
    tasks.append(task(video,p.name,p))
    assert not guard and len(tasks)==7
    atomic_json(root/'all_sealed.json',dict(tasks=tasks,arms=receipts,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    tasks=[t for v in VIDEOS for t in read(OUT/v/'all_sealed.json')['tasks']]
    assert len(tasks)==28
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks,GT_open_attempts=0))
    result=evaluate_many(tasks,max_workers=12)
    sets={'all_four':tasks,'new_three':[t for t in tasks if t['video']!='0005']}
    summary={name:{k.split('/',1)[1]:v['HOTA'] for k,v in pool(subset).items()} for name,subset in sets.items()}
    by_video={}
    for v in VIDEOS:
        data=read(OUT/v/'all_sealed.json')
        by_video[v]=dict(metrics={t['method']:read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded']
                                  for t in data['tasks']},arms={a:{k:r[k] for k in
                                  ('actual_calls','calls_cap','adapt_and_emit_sec','stream_wall_sec','GT_open_attempts')}
                                  for a,r in data['arms'].items()})
    atomic_json(PUBLIC/'face_kitti_prefix_confirmation_20261130.json',dict(aggregation=summary,videos=by_video,
                evaluation=result,global_seal_sha256=file_sha(OUT/'all_sealed_before_GT.json')))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['generate','evaluate'])
    parser.add_argument('--video',choices=VIDEOS)
    args=parser.parse_args()
    if args.phase=='generate':
        assert args.video
        generate(args.video)
    else:
        evaluate()
