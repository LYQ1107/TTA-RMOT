"""Replay the presealed prior-disagreement proposals without any label filtering."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts import a800_face_sports_part_contrast as parts
from scripts import a800_face_sports_part_support as audit

NAME='face_sports_prior_disagree_parts_20261203'
OUT=parts.OUT.with_name(NAME)
gaze, read, sha, write=parts.gaze,parts.read,parts.sha,parts.write


def prepare():
    guard=gaze.generation_guard()
    prev=parts.OUT/'plan.json'
    registry=audit.OUT/'before_GT.json'
    frozen=read(registry)
    assert not frozen['GT_open_attempts'] and frozen['source']==sha(prev)
    source,jobs=parts.previous.source()
    by_key={f"{j['case']['pair']}/{j['case']['evaluated_video']}":j for j in jobs}
    asks=read(prev)['units']
    plans={}
    for key,rows in frozen['units'].items():
        d,v=key.split('/')
        md=gaze.subset_metadata(parts.previous.TARGET,v)
        obs=np.asarray(md['videos'][v]['observations'])
        addresses={tuple(map(int,r)):i for i,r in enumerate(obs)}
        marked=Path(by_key[key]['formal']['folder'])
        assert sha(marked/'predictions_seal.json')==by_key[key]['formal_sha']
        base=gaze.mask_from_seal(marked,md)
        items=[]
        for q,k in zip(rows,asks[key],strict=True):
            if 'PRIOR_CONTRAST' not in q['alt']:
                continue
            f,id_=q['frame'],q['query_id']
            pick=q['alt']['PRIOR_CONTRAST']
            assert f==k['frame'] and md['episodes'][id_]['expression_id']==k['query']
            assert sorted(pick) in q['pairs']['PRIOR_CONTRAST']
            assert np.all(obs[pick,0]==f)
            tracks=obs[pick,1].tolist()
            previous=[bool(base[id_,addresses[f-1,t]]) if (f-1,t) in addresses else False for t in tracks]
            assert sum(previous)==1
            items.append(dict(k,tracks=tracks,box_indices=pick,old_pair=previous))
        if items:
            plans[key]=items
    assert not guard
    write(OUT/'plan.json',dict(units=plans,study=sha(prev),source=sha(source),support=sha(registry),
                               GT_open_attempts=0))
    print('PRESEALED nominations', {d:sum(len(z) for k,z in plans.items() if k.startswith(d+'/'))
                                    for d in parts.DIRECTIONS},flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('prepare','launch','worker','report'))
    ap.add_argument('--index',type=int)
    args=ap.parse_args()
    if args.phase=='worker':
        parts.worker(args.index,OUT)
    elif args.phase=='launch':
        parts.contracts()
        parts.pilot.launch(OUT,__spec__.name)
    elif args.phase=='prepare':
        prepare()
    else:
        parts.report(OUT,NAME,followup=True)
