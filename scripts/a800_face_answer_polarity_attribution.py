"""Post-seal comparison of answer rank with the original decision count held fixed."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_answer_polarity as run
from scripts.a800_face_proxy_risk import truth

bank, live, scene = run.bank, run.live, run.scene


def study(item):
    path,h=item
    root=Path(path)
    assert live.sha(root/'sealed.json')==h
    r=bank.read(root/'sealed.json')
    assert live.sha(root/'actions.json')==r['actions'] and not r['GT_open_attempts']
    d,v=root.parts[-2:]
    t=scene.PAIRS[d][1]
    md=live.subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'])
    ids={tuple(x):i for i,x in enumerate(obs)}
    y=truth(md,t,v)
    a=bank.read(root/'actions.json')
    index=np.array([(x['action']['q'],ids[x['frame'],x['action']['track']]) for x in r['rows']],int).reshape(-1,2)
    label=y[index[:,0],index[:,1]]
    n,k=len(label),sum(p['edit'] for p in a['ORIGINAL'])
    positive=int(label.sum())
    pairs=positive*(n-positive)
    q=Counter()
    results={}
    for j,r0 in enumerate(r['rows']):
        signs=tuple('YES' if r0['answers'][x]>=0 else 'NO' for x in ('MATCH','MISMATCH'))
        q['_'.join(signs)+('_TP' if label[j] else '_FP')]+=1
    for m in run.ARMS:
        vals=np.asarray([x['answer'] for x in a[m]])
        chosen=np.argsort(-vals, kind='stable')[:k]
        ranks=rankdata(vals)
        wins=float(ranks[label].sum()-positive*(positive+1)/2)
        assert 0<=wins<=pairs
        results[m]=dict(wins=wins,pairs=pairs,slots=n,available_positives=positive,
                       undefined=int(n>0 and not pairs),prediction_count=k,correct_selected=int(label[chosen].sum()))
    return d, results, q


def main():
    p=run.OUT/'before_GT.json'
    s=bank.read(p)
    assert bank.read(run.OUT/'official.json')['seal']==live.sha(p)
    assert not s['GT_open_attempts']
    directions=defaultdict(lambda:defaultdict(Counter))
    same=defaultdict(Counter)
    with ProcessPoolExecutor(12) as pool:
        for d,result,q in pool.map(study,s['units'].items()):
            for m,r in result.items():
                directions[d][m].update(r)
            same[d].update(q)
    for d,r in directions.items():
        assert set(x['prediction_count'] for x in r.values())=={r['ORIGINAL']['prediction_count']}
    bank.atomic_json(scene.PUBLIC/(run.NAME+'_attribution.json'),
                     dict(predictions=live.sha(p), oracle_only=True, sign_by_GT=same, ranking=directions))


if __name__=='__main__':
    main()
