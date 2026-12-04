"""Compare candidate order with the earlier independent, full-length path audit."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
from math import log
from statistics import median

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'face_crop_ablation_scope_20261204'


def read(path):
    return json.loads(path.read_text())


def pin(path):
    return str(path),sha256(path.read_bytes()).hexdigest()


def verify(stamp):
    f=Path(stamp[0])
    assert pin(f)[1]==stamp[1]
    return read(f)


def compare():
    before=PREVIOUS/'path_evidence.json'
    here=ROOT/'evidence.json'
    audit=read(before)
    current=read(here)
    per_direction=defaultdict(Counter)
    units={}
    threshold=log(1.2)
    error=[]
    for key,x in audit['units'].items():
        direct=verify(x)
        old=verify(direct['stage'])
        new=verify(current['units'][key])
        latest=verify(new['rows'])
        earlier=verify(old['rows'])
        rows=[]
        for row in direct['rows']:
            i=row['idx']
            a=latest[i]
            b=earlier[i]
            q=row['q']
            assert (a['t'],a['tracks'],a['pixel'])==(row['frame'],row['tracks'],row['pixel'])
            shape1=len(a['q'])+1
            shape0=len(b['q'])+1
            v=a['logits'][1+a['q'].index(q)]
            neutral=a['logits'][0]
            score=[v[0]-other-(neutral[0]-ref) for other,ref in zip(v[1:],neutral[1:],strict=True)]
            direct_score=row['early']
            summary=Counter()
            error.extend(abs(p-q) for p,q in zip(score,direct_score))
            for l,r in combinations(range(4),2):
                ref=direct_score[l]-direct_score[r]
                candidate=score[l]-score[r]
                if ref==0.:
                    summary['reference_ties']+=1
                    continue
                agreement=1. if ref*candidate>0 else .5 if candidate==0. else 0.
                strong=abs(ref)>=threshold
                summary.update(pairs=1,agree=agreement,wide=int(strong),agree_wide=agreement if strong else 0.)
            per_direction[key.split('/')[0]].update(summary)
            rows.append(dict(frame=row['frame'],q=q,original=direct_score,cached=score,
                             old_prompts=shape0,new_prompts=shape1,order=summary))
        units[key]=rows
    assert sum(len(x) for x in units.values())==44
    aggregate=Counter()
    for row in per_direction.values():
        aggregate.update(row)
    out=dict(earlier_source=pin(before),source=pin(here),threshold=threshold,rows=units,per_direction=per_direction,
             total=aggregate,median_absolute_log_odds_error=median(error),max_absolute_log_odds_error=max(error))
    (ROOT/'order_parity.json').write_text(json.dumps(out,indent=2)+'\n')
    print(dict(aggregate),out['median_absolute_log_odds_error'],out['max_absolute_log_odds_error'])


if __name__=='__main__':
    compare()
