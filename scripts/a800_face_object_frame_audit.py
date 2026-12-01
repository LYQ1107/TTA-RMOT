"""Quantify image-vs-evaluation frame differences in the two preceding offline probes."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scripts.a800_face_object_stream import CROWD, PUBLIC, atomic_json, file_sha, official_labels, read
from scripts.a800_face_ownership_pilot import OUT as OWN


def main():
    ref=read(CROWD/'before_GT.json')
    groups=defaultdict(lambda:np.zeros((2,2),int))
    within=defaultdict(lambda:[[],[]])
    for path,digest in ref['files'].items():
        f=Path(path);p=f.parent.name
        if p not in ('C2','C5'):continue
        assert file_sha(f)==digest
        d=read(f);rows=d['rows']
        lab=official_labels(d['target'],d['video'],[(r['frame'],r['query'],r['track']) for r in rows])
        for r,(official,legacy,offset) in zip(rows,lab):
            assert offset==1
            high=int(r['overlap']>=.25)
            if r['overlap']!=0 and not high:continue
            for name,y in [('official',official),('legacy',legacy)]:
                if not y:
                    positive=int(r['p']>.5)
                    groups[p,name][high]+=[positive,1]
                    within[p,name,d['video'],r['query'],r['track']][high].append(positive)
    crowd={}
    for (p,name),a in groups.items():
        delta=[np.mean(two)-np.mean(one) for (pp,nn,*_), (one,two) in within.items() if pp==p and nn==name and one and two]
        crowd[p+'/'+name]=dict(fpr_high_minus_zero=a[1,0]/a[1,1]-a[0,0]/a[0,1],counts=a.tolist(),
                                paired_groups=len(delta),paired_mean=float(np.mean(delta)) if delta else None)
    f=OWN/'decisions.json'
    assert read(OWN/'before_GT.json')['files'][str(f)]==file_sha(f)
    a=defaultdict(Counter)
    for r in read(f):
        true,legacy,_=official_labels(r['target'],r['video'],[(r['frame'],r['query'],r['track'])])[0]
        for basis,y in [('official',true),('legacy',legacy)]:
            for m,prob in zip(('RAW','CUT','CONTROL'),r['p']):
                b=a[basis+'/'+m];b.update(n=1,pos=y,correct=int((prob>.5)==y),sse=(prob-y)**2,
                              fixed=int((prob>.5)==y and (r['p'][0]>.5)!=y),harmed=int((prob>.5)!=y and (r['p'][0]>.5)==y))
    for b in a.values():
        b['brier']=b['sse']/b['n'];b['accuracy']=b['correct']/b['n']
    atomic_json(PUBLIC/'face_object_frame_audit_20261201.json',dict(crowding=crowd,ownership=a))


if __name__=='__main__':main()

