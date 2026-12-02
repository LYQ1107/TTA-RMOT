"""Measure whether sealed identity bridges actually join the same annotated object."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal
from scripts import a800_face_track_handoff as review


def inspect_group(job):
    target, v, rows = job
    bank, live = review.bank, review.live
    md = live.subset_metadata(target,v)
    data = md['videos'][v]
    by_direction = {}
    occupied = set()
    for d,root,stamp in rows:
        event_file = root/'events.json'
        assert live.sha(event_file)==stamp['events_sha']
        edges = bank.read(event_file)['edges']
        by_direction[d] = (edges,stamp)
        occupied.update(z[i] for z in edges for i in ('old','new'))
    result = defaultdict(lambda:defaultdict(Counter))
    if not occupied:
        return {}
    raw = [x.split(',') for x in data['lines']]
    frames = np.array([int(float(x[0])) for x in raw])
    boxes = np.array([x[2:6] for x in raw],float)
    boxes[:,2:] += boxes[:,:2]
    wanted = {frames[i] for i in occupied}
    union = defaultdict(dict)
    base = gt_root(target)
    for e in md['episodes']:
        for frame, g in load_eval_gt(base,v,e['expression_id']).items():
            if frame in wanted:
                union[frame].update(g)
    identity = np.full(len(raw),-1,int)
    for t in wanted:
        ix = np.flatnonzero(frames==t)
        g = list(union[t].items())
        match = matched_pairs(overlaps(boxes[ix],[b for _,b in g]),list(range(len(ix))))
        for i,j in match.items():
            identity[ix[i]] = g[j][0]
    target_rows = truth(md,target,v)
    obs = np.array(data['observations'])
    for d,(edges,stamp) in by_direction.items():
        if not edges:
            continue
        ref = Path(stamp['parent']['folder'])
        assert live.sha(ref/'predictions_seal.json')==stamp['parent_sha']
        parent = mask_from_seal(ref,md)
        tasks = {t['method']:t for t in stamp['tasks']}
        for m in review.MODES:
            methods = result[d]
            active = [e for e in edges if e['mode']==m]
            pred = mask_from_seal(Path(tasks[m]['folder']),md)
            n = 0
            for e in active:
                old,new = identity[[e['old'],e['new']]]
                kind = 'unmatched_endpoint' if min(old,new)<0 else 'same_GT_ID' if old==new else 'different_GT_ID'
                table = methods[m+'/'+kind]
                table.update(edges=1,edges_with_offers=int(e['offered']>0))
                if not e['offered']:
                    continue
                j = np.flatnonzero(obs[:,1]==obs[e['new'],1])
                a,b,y = pred[:,j],parent[:,j],target_rows[:,j]
                edit = a!=b
                table.update(add_true=int((edit&a&y).sum()),add_false=int((edit&a&~y).sum()),
                             lost_true=int((edit&b&y).sum()),removed_false=int((edit&b&~y).sum()))
                n += int(edit.sum())
            assert n == np.count_nonzero(pred!=parent)
    return {d:dict(values) for d,values in result.items()}


def main():
    bank,live = review.bank,review.live
    source = review.OUT/'before_GT.json'
    manifest = bank.read(source)
    assert not manifest['gt'] and len(manifest['units'])==148 and len(manifest['tasks'])==740
    rows = defaultdict(list)
    for name,h in manifest['units'].items():
        root = Path(name)
        receipt = root/'sealed.json'
        assert live.sha(receipt)==h
        d,v = root.parts[-2:]
        rows[bank.PAIRS[d][1],v].append((d,root,bank.read(receipt)))
    with ProcessPoolExecutor(12) as pool:
        jobs = [(t,v,x) for (t,v),x in rows.items()]
        totals = defaultdict(lambda:defaultdict(Counter))
        for dset in pool.map(inspect_group,jobs):
            for d,metrics in dset.items():
                for m,count in metrics.items():
                    totals[d][m].update(count)
    bank.atomic_json(bank.PUBLIC/(review.NAME+'_identity.json'),dict(
        unique_videos=len(rows),inputs=live.sha(source),source='official fixed-candidate IoU>=.5; union of referring labels by original object ID',
        evaluation_only=True,directions=totals))
    for d,v in sorted(totals.items()):
        print(d,{k:a for k,a in v.items() if k.startswith('ONLINE/')},flush=True)


if __name__ == '__main__':
    main()
