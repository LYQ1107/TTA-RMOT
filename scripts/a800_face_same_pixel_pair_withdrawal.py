"""Separate withdrawal of the original answer from addition of a new answer."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_same_pixel_pair_query as run

OUT = run.OUT / 'withdrawal'
METHODS = ('BASE', 'TARGET', 'DROP', 'BASE_FIXED', 'TARGET_FIXED', 'DROP_FIXED')
SOURCE = run.OUT / 'tracking' / 'before_GT.json'


def item(ref):
    guard = run.gaze.generation_guard()
    u = run.verify(ref)
    key = u['key']
    old = u['audit']
    existing = OUT/'units'/key/'sealed.json'
    if existing.is_file():
        stamp = run.pin(existing)
        assert run.verify(stamp)['audit']['source'] == list(ref) and not guard
        return stamp
    tasks = {k:u['tasks'][k] for k in ('BASE','TARGET','BASE_FIXED','TARGET_FIXED')}
    withdrawn = old['positions']
    if withdrawn:
        case = run.jobs()[0][key][0]['case']
        video, target = case['evaluated_video'], case['target']
        md = run.gaze.subset_metadata(target, video)
        obs = np.asarray(md['videos'][video]['observations'])
        source = run.verify(old['tape'])
        original = run.verify((source['book'], source['answers_sha']))
        events = run.verify(old['events'])
        assert len(events) == withdrawn
        reduced = [row for frame,group in run.live.tape_runner.batches(original).items()
                   for j,row in enumerate(group) if str(frame) not in events or j != events[str(frame)]['slot']]
        assert len(original)-len(reduced) == withdrawn
        prior = run.verify(old['source'])
        geometry = run.source_geometry(prior, old['tape'], run.jobs()[0][key][2])
        kinds = np.ones(len(obs), int)
        run.Ranker.schur_device = 'cpu'
        run.live.Readout = run.Ranker
        raw = OUT / 'runs' / key

        def fit(book, name, through=None):
            return run.live.run_tape(case,book,md,obs,geometry,kinds,raw/name,through=through)

        base, order, _, _ = fit(original, 'base')
        read_mask = run.official.fair.source_mask
        np.testing.assert_array_equal(base, read_mask(tasks['BASE'],u['pins']['BASE'],md))
        fixed_baseline = run.pair.project(order,base,obs)
        np.testing.assert_array_equal(fixed_baseline, read_mask(tasks['BASE_FIXED'],u['pins']['BASE_FIXED'],md))
        drop, order, _, _ = fit(reduced, 'drop')
        fixed = run.pair.project(order,base,obs)
        cut = int((obs[:,0].min()+obs[:,0].max())//2)
        prefix, order_pre, _, _ = fit(reduced, 'prefix', through=cut)
        np.testing.assert_array_equal(prefix, drop[:,obs[:,0]<=cut])
        keep = obs[:,0]<=cut
        np.testing.assert_array_equal(order_pre[:,keep], order[:,keep])
        assert np.isnan(order_pre[:,~keep]).all()
        doc = dict(unit=dict(case=dict(pair=case['pair'],evaluated_video=video)),baseline_sha=u['pins']['BASE'])
        for name,baseline,bits,earlier in (('DROP','BASE',drop,base),
                                         ('DROP_FIXED','BASE_FIXED',fixed,fixed_baseline)):
            control = tasks[baseline]
            tasks[name] = control if np.array_equal(bits,earlier) else run.official.compact.save_mask(
                OUT/'predictions'/key/name,md,bits.ravel(),doc,name,control)
    else:
        tasks.update(DROP=tasks['BASE'], DROP_FIXED=tasks['BASE_FIXED'])
    assert not guard
    return run.official.seal(OUT/'units'/key,dict(key=key,tasks=tasks,audit=dict(
         source=ref,positions=withdrawn,calls=old['calls'],queries=old['queries'])))


def generate():
    start = perf_counter()
    data = run.read(SOURCE)
    assert len(data['units']) == 148 and not data['GT_open_attempts']
    selected = [ref for ref in data['units'].items() if run.verify(ref)['key'][:2] in ('C3','C4')]
    assert len(selected) == 90
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(item,selected))
    records = [run.verify(ref)['audit'] for ref in units.items()]
    totals = dict(videos=len(units),positions=sum(x['positions'] for x in records),
                  queries=sum(x['queries'] for x in records))
    assert totals['positions'] == 87
    run.write(OUT/'before_GT.json',dict(units=units,totals=totals,GT_open_attempts=0,
       seconds=perf_counter()-start,sources=dict(map(run.pin,(SOURCE,Path(__file__),
                                                     run.OUT/'WITHDRAWAL_PROTOCOL.md')))))
    print('SEALED WITHDRAWAL',totals,flush=True)


def evaluate():
    edges = [('DROP','BASE'),('TARGET','DROP'),('DROP_FIXED','BASE_FIXED'),('TARGET_FIXED','DROP_FIXED')]
    result = run.official.evaluate(OUT,methods=METHODS,expected_units=90,comparisons=edges,
                                   aggregate_existing=(OUT/'official_receipts.json').exists())
    run.write(OUT/'RESULT.json',result)
    print({d:{m:v['HOTA'] for m,v in x.items()} for d,x in result['metrics']['native'].items()},flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('generate','evaluate'))
    globals()[p.parse_args().action]()
