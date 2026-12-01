"""Hold the raw teacher's actual output count fixed while changing its ordering."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scripts.a800_face_grounded_reply import OUT as SOURCE, PUBLIC, generation_guard, read, file_sha, atomic_json, official_labels

OUT=SOURCE.parent/'face_grounded_rank_20261201'


def generate():
    guard=generation_guard()
    seal=read(SOURCE/'before_GT.json')
    schedule=SOURCE/'schedule.json'
    assert file_sha(schedule)==seal['files'][str(schedule)]
    rows=[]
    for i,r in enumerate(read(schedule)['rows']):
        ids=r['ids']
        for j,q in enumerate(r['query']):
            p=SOURCE/'answers'/f'{i:03}_{j}.json';assert file_sha(p)==seal['files'][str(p)]
            logits=np.asarray(read(p)['logits'])
            raw,control=(logits[:,0]-logits[:,1]).reshape(2,2).T
            k=int(sum(raw>0))
            new=np.zeros(2,bool);new[np.lexsort((ids,control-raw))[:k]]=True
            assert new.sum()==k
            rows.append(dict(pair=r['pair'],video=r['video'],target=r['target'],frame=r['frame'],q=q,ids=ids,
                             old=(raw>0).tolist(),new=new.tolist(),k=k,source_gap=abs(raw[0]-raw[1])))
    assert not guard and len(rows)==290
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/'decisions.json';atomic_json(p,rows)
    atomic_json(OUT/'before_GT.json',dict(files={str(p):file_sha(p)},GT_open_attempts=0,source=file_sha(SOURCE/'before_GT.json')))


def evaluate():
    p=OUT/'decisions.json';assert file_sha(p)==read(OUT/'before_GT.json')['files'][str(p)]
    d=defaultdict(Counter)
    for r in read(p):
        y=np.array([i[0] for i in official_labels(r['target'],r['video'],[(r['frame'],r['q'],t) for t in r['ids']])])
        orig,new=np.array(r['old']),np.array(r['new'])
        den=r['k']+int(sum(y))
        for name in (r['pair'],'ALL'):
            a=d[name]
            a.update(lists=1,single=int(r['k']==1),changed=int(np.any(orig!=new)),fixed=int(sum((orig!=y)&(new==y))),
                     harmed=int(sum((orig==y)&(new!=y))),native_f1=2*sum(orig*y)/den if den else 1,
                     corrected_f1=2*sum(new*y)/den if den else 1)
    for a in d.values():
        for k in ('native_f1','corrected_f1'):a[k]/=a['lists']
    atomic_json(PUBLIC/'face_grounded_rank_20261201.json',dict(results=d,source=file_sha(OUT/'before_GT.json'),
                root=str(OUT),new_GPU_calls=0,GT_open_attempts=0,definition='F1 within the two observed candidate identities'))
    print(dict(d['ALL']),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('generate','evaluate'))
    {'generate':generate,'evaluate':evaluate}[ap.parse_args().stage]()

