"""Official offline projection of fixed paired-review changes onto evidence scope."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_paired_live as live
from scripts.a800_face_paired_spill import bought
from scripts.a800_face_roster_choice import mask_from_seal


NAME = 'face_paired_projection_20261202'
OUT = live.OUT.parent / NAME
bank = live.bank
ARMS = ('SCENE_EXACT','SCENE_PAIR','SCENE_CROSS')


def scope(candidates, query_ids, journal):
    columns = {(f,t):i for i,(f,t) in enumerate(candidates)}
    query = {q:i for i,q in enumerate(query_ids)}
    tracks = defaultdict(list)
    for i,(_,track) in enumerate(candidates):
        tracks[track].append(i)
    tracks = {t:np.asarray(i) for t,i in tracks.items()}
    exact = np.zeros((len(query),len(candidates)),bool)
    same_pair = np.zeros_like(exact)
    for frame,expression,track in journal:
        q = query[expression]
        exact[q,columns[frame,track]] = True
        active = tracks[track]
        same_pair[q,active[candidates[active,0] >= frame]] = True
    assert not (exact & ~same_pair).any()
    return exact,same_pair


def inputs():
    anchor = live.OUT / 'before_GT.json'
    seal = bank.read(anchor)
    plan = live.OUT / 'plan.json'
    assert not seal['gt'] and live.sha(plan) == seal['plan']
    return anchor,seal,bank.read(plan)['units']


def generate():
    opened = bank.generation_guard()
    anchor,pin,plan = inputs()
    OUT.mkdir(parents=True,exist_ok=True)
    jobs = []
    stamps = {}
    details = {}
    for item in plan:
        case = item['case']
        direction,target,video = (case[k] for k in ('pair','target','evaluated_video'))
        md = live.subset_metadata(target,video)
        candidates = np.asarray(md['videos'][video]['observations'])
        query_ids = [q['expression_id'] for q in md['episodes']]
        masks,journal = {},[]
        for method in ('DONOR','TWO_SCENE'):
            source = live.OUT / method / direction / video
            receipt = source / 'sealed.json'
            assert live.sha(receipt) == pin['units'][str(source)]
            z = bank.read(receipt)
            assert live.sha(source / 'renders.json') == z['files']['renders.json']
            assert live.sha(source / 'predictions' / 'predictions_seal.json') == z['prediction_sha']
            journal.extend(bought(source / 'renders.json'))
            masks[method] = mask_from_seal(source / 'predictions',md)
        journal = sorted(set(journal))
        exact,pair = scope(candidates,query_ids,journal)
        no_evidence_yet = candidates[:,0] < journal[0][0]
        donor,scene = masks['DONOR'],masks['TWO_SCENE']
        changed = donor ^ scene
        assert not changed[:,no_evidence_yet].any()
        cut = (int(candidates[:,0].min())+int(candidates[:,0].max()))//2
        prefix = candidates[:,0] <= cut
        for a,b in zip((exact,pair),scope(candidates[prefix],query_ids,[r for r in journal if r[0]<=cut]),strict=True):
            np.testing.assert_array_equal(a[:,prefix],b)
        variants = (changed & exact,changed & pair,changed & ~pair)
        assert np.array_equal(variants[1] | variants[2],changed)
        details[f'{direction}/{video}'] = dict(changed=int(changed.sum()), journal_union=len(journal),
            projected={name:int(m.sum()) for name,m in zip(ARMS,variants,strict=True)})
        for method, delta in zip(ARMS,variants,strict=True):
            root = OUT / method / direction / video
            root.mkdir(parents=True,exist_ok=True)
            dest = root / 'predictions'
            seal = dest / 'predictions_seal.json'
            if not seal.exists():
                live.seal_mask(dest,md,(donor ^ delta).ravel(),target=target,model=bank.PAIRS[direction][0],
                               method=method,GT_open_attempts=len(opened))
            sealed = live.verify_predictions(dest)
            assert sealed['prediction_rows'] == int((donor ^ delta).sum())
            job = dict(pair=direction,video=video,method=method,folder=str(dest))
            jobs.append(job)
            stamp = root / 'sealed.json'
            bank.atomic_json(stamp,dict(gt=0,prediction_sha=live.sha(seal),source=live.sha(anchor),task=job))
            stamps[str(root)] = live.sha(stamp)
    assert len(jobs) == len(ARMS)*len(plan) and not opened
    bank.atomic_json(OUT / 'before_GT.json',dict(gt=0,source=live.sha(anchor),tasks=jobs,units=stamps,details=details))
    print(len(jobs),'projected predictions sealed prior to independent GT',flush=True)


def evaluate():
    seal_file = OUT / 'before_GT.json'
    seal = bank.read(seal_file)
    anchor,original,_ = inputs()
    assert not seal['gt'] and seal['source'] == live.sha(anchor)
    receipt = OUT / 'official.json'
    live.official_part(seal_file,receipt)
    records = defaultdict(lambda:defaultdict(dict))
    for t in original['tasks']:
        if t['method'] in ('DONOR','TWO_SCENE'):
            records[t['pair']][t['method']][t['video']] = t
    for t in seal['tasks']:
        records[t['pair']][t['method']][t['video']] = t
    directions, comparisons = {}, defaultdict(list)
    for d, methods in sorted(records.items()):
        regimes = ('DONOR','TWO_SCENE',*ARMS)
        videos = sorted(methods['DONOR'])
        cells = [[live.official([methods[m][v]]) for m in regimes] for v in videos]
        stacked = np.asarray(cells)
        size = len(videos)
        rng = np.random.RandomState(0)
        resampled = live.hota(stacked[rng.randint(size,size=(2000,size))].sum(1))
        total = live.hota(stacked.sum(0))
        result = {m:live.metrics([methods[m][v] for v in videos]) for m in regimes}
        np.testing.assert_allclose([result[m]['HOTA'] for m in regimes],total,atol=1e-10,rtol=0)
        effects = {}
        for i,m in enumerate(regimes[1:],1):
            draws = resampled[:,i]-resampled[:,0]
            effects[m] = dict(delta=float(total[i]-total[0]),
                              ci95=np.quantile(draws,[.025,.975]).tolist() if size>4 else None)
            comparisons[m].append(draws)
        directions[d] = dict(metrics=result,effects=effects)
    aggregate = {m:dict(delta=float(np.mean([d['effects'][m]['delta'] for d in directions.values()])),
                       ci95=np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist())
                 for m,draws in comparisons.items()}
    bank.atomic_json(bank.PUBLIC / f'{NAME}.json',dict(aggregate=aggregate,results=directions,
          source=seal['source'],seal=live.sha(seal_file),official=live.sha(receipt),GT_open_attempts=0))
    print(aggregate,flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('step',choices=('generate','evaluate'))
    globals()[p.parse_args().step]()
