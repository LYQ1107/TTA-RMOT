"""Generate bidirectional count controls without GT, then evaluate in a separate process."""
import argparse
from pathlib import Path
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.a100.mechanism import PAIRS,generation_guard
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import projection,subset_metadata
from scripts.a800_face_gaze_replay import OUT as REPLAY
from scripts.a800_face_prefix_pilot import CASES,V6
from scripts.a800_face_kitti_prefix_confirmation import OUT as STUDY,PUBLIC,VIDEOS,read
from scripts.a800_face_kitti_kd_controls import DEST as OLD_KD
from scripts.a800_face_causal_uniform_kd import OUT as CAUSAL_KD

OUT=V6.parent/'face_prefix_count_controls_20261130'


def sources(protocol):
    if protocol=='causal':
        for pair,v in CASES:
            yield pair,v,REPLAY/'COSTED'/pair/v,{k:CAUSAL_KD/pair/v/'25'/view/kind for k,view,kind in
                [('SINGLE','CROP','KD'),('FACE','FACE','KD'),('POOLED','FACE','POOLED')]}
    else:
        for v in VIDEOS:
            student=next(Path(t['folder']) for t in read(STUDY/v/'all_sealed.json')['tasks'] if t['method']=='ABSOLUTE')
            records={t['method']:Path(t['folder']) for t in read(OLD_KD/(v+'_sealed.json'))['tasks']}
            yield 'C2',v,student,{k:records['FIXED4800_'+kind+'_'+view+'_ACTUAL25'] for k,view,kind in
                [('SINGLE','SINGLE','SOFT_KD'),('FACE','FACE','SOFT_KD'),('POOLED','FACE','POOLED')]}


def generate(protocol):
    guard=generation_guard()
    tasks=[]
    for pair,v,student,controls in sources(protocol):
        md=subset_metadata(PAIRS[pair][1],v)
        obs=np.asarray(md['videos'][v]['observations'])
        verify_predictions(student)
        p=np.load(student/'scores.npy',mmap_mode='r')
        tasks.append(dict(pair=pair,video=v,method='STUDENT',folder=str(student)))
        for name,control in controls.items():
            verify_predictions(control)
            o=np.load(control/'scores.npy',mmap_mode='r')
            assert p.shape==o.shape==(len(md['episodes']),len(obs))
            tasks.append(dict(pair=pair,video=v,method=name,folder=str(control)))
            for rank,count,method in [(p,o,'P_AT_'+name),(o,p,name+'_AT_P')]:
                f=OUT/protocol/pair/v/method
                f.mkdir(exist_ok=True,parents=True)
                mask=projection(rank,count>0,obs)
                seal_mask(f,md,mask.ravel(),target=PAIRS[pair][1],model=PAIRS[pair][0],method=method,GT_open_attempts=len(guard))
                tasks.append(dict(pair=pair,video=v,method=method,folder=str(f)))
    assert not guard
    atomic_json(OUT/protocol/'all_sealed_before_GT.json',dict(tasks=tasks,GT_open_attempts=0))


def evaluate(protocol):
    from scripts.a800_face_v6_verify_trackeval import pool
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    if protocol=='causal' and not (CAUSAL_KD/'all_sealed_before_GT.json').is_file():
        raise RuntimeError('Await the complete ordinary KD cohort seal before evaluating its counts')
    tasks=read(OUT/protocol/'all_sealed_before_GT.json')['tasks']
    evaluate_many(tasks,max_workers=10)
    records={k:r['HOTA'] for k,r in pool(tasks).items()}
    differences={}
    for pair in sorted({r['pair'] for r in tasks}):
        h=lambda n:records[pair+'/'+n]
        differences[pair]={k:dict(HOTA=h('STUDENT')-h(k),P_at_O=h('P_AT_'+k)-h(k),
            O_at_P=h('STUDENT')-h(k+'_AT_P')) for k in ('SINGLE','FACE','POOLED')}
    atomic_json(PUBLIC/f'face_{protocol}_prefix_count_controls_20261130.json',dict(pooled=records,differences=differences))
    print(differences)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    p.add_argument('protocol',choices=['historical','causal'])
    a=p.parse_args()
    if a.phase=='generate':
        generate(a.protocol)
    else:
        evaluate(a.protocol)
