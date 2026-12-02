"""Identify wrong-at-shot and later-disagreement rows after official prediction seals."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_scope_memory as scope
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal

scene = scope.scene
bank = scope.bank


def unit(job):
    path, digest, source = job
    root = Path(path)
    direction, video = root.parts[-2:]
    original = scene.OUT / 'units' / direction / video
    assert scene.live.sha(original / 'sealed.json') == source[str(original)]
    op = bank.read(original / 'sealed.json')
    assert op['choices'] == scene.live.sha(original / 'choices.json')
    assert scene.live.sha(root / 'sealed.json') == digest
    current = bank.read(root / 'sealed.json')
    assert current['source'] == source[str(original)]
    target = scene.PAIRS[direction][1]
    meta = scene.live.subset_metadata(target, video)
    obs = np.asarray(meta['videos'][video]['observations'])
    cols = {tuple(row): i for i,row in enumerate(obs)}
    y = truth(meta, target, video)
    ttl = round(2.4 * scene.FPS[target])
    parent = mask_from_seal(Path(current['tasks'][0]['folder']), meta)
    anchors = defaultdict(list)
    for row in bank.read(original/'choices.json')['FULL']:
        if row['edit']:
            a = row['action']
            f,q,tr = row['frame'],a['q'],a['track']
            anchors[q,tr].append((f, bool(y[q,cols[f,tr]])))
    outcomes = defaultdict(Counter)
    for row in current['tasks'][1:]:
        name = row['method']
        predicted = mask_from_seal(Path(row['folder']), meta)
        for q,idx in zip(*np.nonzero(predicted & ~parent),strict=True):
            f,tr = obs[idx]
            f0,correct = next((g,z) for g,z in reversed(anchors[q,tr]) if g <= f)
            key = ('shot_matched' if correct else 'shot_unmatched') + ('_row_matched' if y[q,idx] else '_row_unmatched')
            outcomes[name]['all_' + key] += 1
            if f-f0 >= ttl:
                outcomes[name]['late_' + key] += 1
    return direction,outcomes


def main():
    p = scope.OUT/'before_GT.json'
    s = bank.read(p)
    q = scene.OUT/'before_GT.json'
    assert not s['GT_open_attempts'] and s['source'] == scene.live.sha(q)
    assert bank.read(scope.OUT/'official.json')['seal'] == scene.live.sha(p)
    source = bank.read(q)['units']
    tasks = [(root,digest,source) for root,digest in s['units'].items()]
    rows = defaultdict(lambda: defaultdict(Counter))
    with ProcessPoolExecutor(12) as pool:
        for d,r in pool.map(unit,tasks):
            for name,c in r.items():
                rows[d][name].update(c)
    metrics = bank.read(scene.PUBLIC / (scope.NAME + '.json'))
    assert metrics['prediction_sha'] == scene.live.sha(p)
    for d,r in metrics['directions'].items():
        for name,c in r['stats'].items():
            a = rows[d][name]
            assert sum(a.get('all_shot_' + q + '_row_matched',0) for q in ('matched','unmatched')) == c['true_rows']
            assert sum(a.get('all_shot_' + q + '_row_unmatched',0) for q in ('matched','unmatched')) == c['false_rows']
            assert sum(v for k,v in a.items() if k.startswith('late_')) == c['late']
    bank.atomic_json(scene.PUBLIC/(scope.NAME + '_attribution.json'),dict(oracle_only=True, seal=scene.live.sha(p), directions=rows))


if __name__ == '__main__':
    main()
