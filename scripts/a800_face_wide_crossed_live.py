"""Run the two hybrid address policies and compare all four sealed policies."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_wide_crossed_addresses as plans
from scripts import a800_face_wide_randomized_live as run

NAME='face_wide_crossed_live_20261204'
MODULE='scripts.a800_face_wide_crossed_live'
PREVIOUS=run.OUT
OUT=PREVIOUS.with_name(NAME)
PROTOCOL=run.PUBLIC/(NAME+'_PROTOCOL.md')
HYBRIDS=('RANDOM_TRACK','RANDOM_QUERY')
POLICIES=('RANDOM','RANDOM_QUERY','RANDOM_TRACK','ACTIVE')
COUNTS=('NATIVE','ACTIVE','RANDOM')
read,write,sha,pinned,verified=run.read,run.write,run.sha,run.pinned,run.verified


def registration():
    guard=run.gaze.generation_guard()
    run.random_plan.contract()
    run.live.tree.contract()
    run.controls.contract()
    old_registry=PREVIOUS/'registration.json'
    old_pred=PREVIOUS/'before_GT.json'
    old_official=PREVIOUS/'official_receipts.json'
    refs=read(old_pred)
    official=read(old_official)
    assert len(refs['units'])==148 and not refs['GT_open_attempts']
    assert refs['sources'][str(old_registry)]==sha(old_registry)
    assert official['predictions']==sha(old_pred) and not official['exact_recompute_error']
    address_path=plans.OUT/'sealed.json'
    rendered_path=plans.OUT/'rendered.json'
    address=read(address_path)
    rendered=read(rendered_path)
    assert address['registration']==sha(old_registry) and rendered['source']==sha(address_path)
    assert not address['GT_open_attempts'] and not rendered['GT_open_attempts']
    mixed={verified(pin)['key']:pin for pin in address['units'].items()}
    costs=defaultdict(dict)
    for arm,pin in rendered['results']:
        val=verified(pin)
        stats=val['stats']
        meter=verified(val['source'])
        assert not val['GT_open_attempts'] and val['key']==meter['key']
        assert stats['roots']==stats['exact_slots'] and stats['original_visual']==stats['random_visual']
        assert stats['questions']==stats['random_questions']
        assert meter['slots']==verified(mixed[val['key']])['variants'][arm]
        costs[val['key']][arm]=pin
    units={}
    for key,entry in read(old_registry)['units'].items():
        file=PREVIOUS/'predictions'/key/'sealed.json'
        prior=verified((str(file),refs['units'][str(file)]))
        assert prior['key']==key and not prior['GT_open_attempts']
        assert set(costs[key])==set(HYBRIDS)
        units[key]=dict(entry,mixed=mixed[key],mixed_cost=costs[key],previous=pinned(file))
    assert len(units)==len(mixed)==148 and set(run.PILOT)<=set(units) and not guard
    assert sum(u['pin']['queries'] for u in units.values())==3506
    book=dict(units=units,protocol=sha(PROTOCOL),GT_open_attempts=0,
              sources=dict(map(pinned,(address_path,rendered_path,old_registry,old_pred,old_official))))
    f=OUT/'registration.json'
    if f.exists():
        assert book==read(f)
    else:
        write(f,book)
    print('CROSSED LIVE REGISTRATION SEALED',len(units),flush=True)


def addresses(unit):
    plan,source,_=run.addresses(unit)
    sealed=verified(unit['mixed'])
    return plan,source,{a:sealed['variants'][a] for a in HYBRIDS}


def costs(unit):
    out={}
    for a in HYBRIDS:
        p=verified(unit['mixed_cost'][a])['stats']
        out[a]=(p['roots'],p['random_visual'],p['random_questions'],p['random_tree_text'])
    return out


def scout(gpu,wave):
    run.scout(gpu,wave,collector=partial(run.observe_unit,address_loader=addresses,cost_loader=costs))


def observe():
    guard=run.gaze.generation_guard()
    start=perf_counter()
    registry=OUT/'registration.json'
    book=read(registry)
    assert book['protocol']==sha(PROTOCOL) and not book['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in book['sources'].items())
    keys=list(book['units'])
    for tag,items in (('pilot',run.PILOT),('all',keys)):
        pending=[k for k in items if not run.observation_paths(k)[0].exists()]
        if pending:
            run.admit(pending,tag,'scout')
        seal=run.summarize_observations(items,HYBRIDS)
        seal.update(registration=sha(registry),wall=perf_counter()-start)
        for a in HYBRIDS:
            if tag=='all':
                assert [sum(r[a][x] for r in seal['cost'].values()) for x in ('calls','tokens','answers')]==[
                    14038,2422554,146857]
        assert not guard
        write(OUT/f'evidence_{tag}.json',seal)
        print('CROSSED MEASUREMENT',tag,len(items),seal['passed'],flush=True)
        assert seal['passed'],seal['parity']


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('registration','observe','scout'))
    cli.add_argument('extra',nargs='*')
    args=cli.parse_args()
    run.OUT,run.MODULE=OUT,MODULE
    globals()[args.phase](*args.extra)
