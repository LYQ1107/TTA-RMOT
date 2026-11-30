"""Separate the effect of answer letters from the order of competing physical identities."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

from scripts.a800_face_four_state import OUT as ORIGINAL,load_plan,teacher,frame_run,synthetic,configure_worker,generation_guard,read,file_sha,atomic_json
from flex_uda.active.four_state import restore,question
OUT=ORIGINAL.parent/'face_pair_codebook_20261201'


def new_prompt(text):
    old=question(text)
    options='A. Neither candidate\nB. Only candidate 1\nC. Only candidate 2\nD. Both candidates'
    assert options in old
    return old.replace(options,'A. Both candidates\nB. Only candidate 2\nC. Only candidate 1\nD. Neither candidate')


def decode(p):
    return np.asarray(p)[[3,2,1,0]]


def selected(frames):
    by=defaultdict(list)
    for i,f in enumerate(frames):by[f['target'],f['video']].append(i)
    return sorted(i for group in by.values() for i in sorted(group,key=lambda i:frames[i]['frame'])[::4])


def worker(shard,n):
    configure_worker();guard=generation_guard()
    assert read(OUT/'smoke.json')['pred']==list(range(4))
    frames,bank,groups=load_plan()
    loads=np.zeros(n);jobs=[[] for _ in range(n)]
    for i in sorted(selected(frames),key=lambda i:-len(groups[i])):
        j=loads.argmin();jobs[j].append(i);loads[j]+=1+len(groups[i])
    model=teacher('worker_'+str(shard),OUT)
    for i in jobs[shard]:
        frame_run(i,frames[i],bank,groups[i],model,output=OUT,make_question=new_prompt)
    model.close();assert not guard


def seal():
    guard=generation_guard()
    frames,bank,groups=load_plan();source=read(ORIGINAL/'before_GT.json');output=[];files={};cost=defaultdict(Counter)
    for i in selected(frames):
        f=frames[i];a=ORIGINAL/'frames'/f'{i}.json';b=OUT/'frames'/f'{i}.json'
        assert file_sha(a)==source['files'][str(a)]
        base,test=read(a),read(b);assert base['tasks']==test['tasks'] and base['image']==test['image']==f['image_sha']
        files[str(b)]=file_sha(b)
        for path,h in test['batches'].items():
            assert file_sha(Path(path))==h
            orig=ORIGINAL/Path(path).relative_to(OUT)
            origrows=read(orig)['signature'];newrows=read(Path(path))['signature']
            assert len(origrows)==len(newrows) and all(u[:-1]==v[:-1] and u[-1]!=v[-1] for u,v in zip(origrows,newrows))
            files[path]=h
        cost[f['target']].update(frames=1,calls=len(test['answers']),visual=sum(r['visual'] for r in test['answers']),seconds=test['seconds'])
        for item in base['tasks']:
            j,k=item['lookup']
            distributions=[base['answers'][j]['p'],restore(base['answers'][k]['p']).tolist(),
                           decode(test['answers'][j]['p']).tolist(),restore(decode(test['answers'][k]['p'])).tolist()]
            output.append(dict(pair=item['pair'],id=item['id'],sel=item['sel'],old=item['old'],p=distributions))
    f=OUT/'decisions.json';atomic_json(f,output)
    files[str(f)]=file_sha(f);files[str(OUT/'smoke.json')]=file_sha(OUT/'smoke.json')
    assert not guard
    atomic_json(OUT/'before_GT.json',dict(files=files,original=file_sha(ORIGINAL/'before_GT.json'),cost=cost,GT_open_attempts=0))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase');ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int);a=ap.parse_args()
    if a.phase=='smoke':synthetic(OUT,new_prompt,decode)
    elif a.phase=='launch':
        from scripts.a800_face_dual_question_launch import main
        main(OUT,'scripts.a800_face_pair_codebook',max_cards=2)
    elif a.phase=='worker':worker(a.shard,a.workers)
    elif a.phase=='seal':seal()
    elif a.phase=='eval':
        from scripts.a800_face_pair_codebook_report import report
        report()
    else:ap.error('unknown phase')

