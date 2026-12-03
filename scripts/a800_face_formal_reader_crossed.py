"""Run the four already paid policies through exactly the adopted domain readouts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts import a800_face_kitti_identity_boundary as identity
from scripts import a800_face_sports_uniform_partition as sports
from scripts import a800_face_wide_coupled_full as previous
from scripts.a800_face_measurement_tables import table

NAME = 'face_formal_reader_crossed_20261204'
run, crossed, pilot = previous.run, previous.crossed, previous.pilot
OUT = previous.OUT.with_name(NAME)
PROTOCOL = run.PUBLIC / (NAME + '_PROTOCOL.md')
read, write, sha, pinned, verified = previous.read, previous.write, previous.sha, previous.pinned, previous.verified
evidence_order = identity.previous
compound = evidence_order.compound
typed = compound.half
recall = typed.parent.recall
signed = recall.signed
fold = recall.p.original.fold
POLICIES = crossed.POLICIES
OTHERS = tuple(a for a in POLICIES if a != 'ACTIVE')
METHODS = (*[f'{a}_{r}' for a in POLICIES for r in ('ROOT','HOLD')],
           *[name for a in OTHERS for name in (f'{a}_AT_ACTIVE',f'ACTIVE_AT_{a}')])


def history(book, ids):
    result = defaultdict(list)
    for row in book:
        result[ids[row['query_id']],row['track_id']].append((row['frame_id'],row['probability']))
    return result


class KITTIReader:
    def __init__(self, case, md, obs, margin):
        self.case = case
        self.md = md
        self.obs = obs
        self.margin = margin
        v = case['evaluated_video']
        bank = md['videos'][v]
        texts = [row['query_text'] for row in md['episodes']]
        self.ids = {row['expression_id']:q for q,row in enumerate(md['episodes'])}
        queries = verified((case['temporal_queries'],case['temporal_queries_sha256']))['queries']
        assert list(self.ids) == [row['query_id'] for row in queries]
        self.views = {row['query_id']:row['view'] for row in queries}
        keys = [fold.joint.query_group(t)[0] for t in texts]
        vocab = {key:i for i,key in enumerate(sorted(set(keys)))}
        self.groups = [vocab[key] for key in keys]
        self.side,self.types,self.moving,self.motion_sha = compound.witnesses(v,bank,obs)
        self.simple = typed.scope(texts)
        self.clauses = compound.clauses(texts)
        self.opposing = signed.pairs(texts)
        self.direction = list(map(typed.parent.cue,texts))

    def decode(self, root, book, dest, cutoff=None):
        chosen = np.ones(len(self.obs),bool) if cutoff is None else self.obs[:,0]<=cutoff
        obs, margin, side, kind, moving = (self.obs[chosen],self.margin[:,chosen],self.side[chosen],
                                            self.types[chosen],self.moving[chosen])
        journal = [row for row in book if cutoff is None or row['frame_id'] <= cutoff]
        paid = history(journal,self.ids)
        known = fold.direct_cells(obs,len(self.ids),paid)
        hold = compound.fair.paid_mask(journal,obs,self.ids)
        assert root.shape == margin.shape
        direct = fold.joint.primary.masks(self.case,self.md,journal,{'LEARNED':margin},
                                           SimpleNamespace(calls=paid),cutoff=cutoff)
        # The physical view and old scores stay in the receipts. The replay API uses
        # the expression's nominal prompt view solely to index the paid answer.
        nominal = [dict(r,view=self.views[r['query_id']],observed_view=r['view']) for r in journal]
        dest.mkdir(parents=True,exist_ok=True)
        outputs, learner = fold.decode(self.case,dest,self.ids,nominal,self.groups,cutoff=cutoff)
        peer = fold.joint.primary.masks(self.case,self.md,nominal,{'LEARNED':outputs['FOLD']},learner,cutoff=cutoff)
        added = root | (direct & peer & ~known)
        side_index = np.where(side==0,-1,(side>0).astype(int))
        # The original SIDE stage uses just the position families.
        sided = signed.remove_conflicts(added,known,self.opposing['position'],side_index)
        rejected = added & ~sided
        union = sided | ((direct ^ peer) & ~known & ~rejected)
        oriented = typed.parent.project(sided,union&~sided,side_index,self.direction)
        geom = typed.choose(oriented,obs,side,kind,self.simple,hold,{})[0]['GEOMETRY']
        factor = compound.decode(geom,hold,side,kind,moving,self.clauses)[0]['FACTOR']
        facts = evidence_order.facts([q['query_text'] for q in self.md['episodes']],geom,side,kind,moving)
        signs = direct.astype(np.int8) + 2*peer.astype(np.int8)
        final = identity.exchange(factor,margin,facts,signs,hold,obs)[0]['HOLD2']
        return final,dict(P_DIRECT=direct,FOLD=peer,ADD=added,SIDE=sided,UNION=union,
                          ORIGINAL_SIDE=oriented,GEOMETRY=geom,FACTOR=factor,HOLD2=final)


class SportsReader:
    def __init__(self, case, md, obs, margin):
        self.obs, self.margin = obs, margin
        self.ids = {row['expression_id']:q for q,row in enumerate(md['episodes'])}
        texts = [row['query_text'] for row in md['episodes']]
        self.rules = sports.parsed(texts)
        self.reader = sports.chroma.Reader(case)
        self.times = self.reader.times[self.reader.index]
        assert np.array_equal(obs,self.reader.obs) and np.all(self.times<=obs[:,0])

    def decode(self, root, book, dest, cutoff=None):
        keep = np.ones(len(self.obs),bool) if cutoff is None else self.obs[:,0]<=cutoff
        obs = self.obs[keep]
        rows = [r for r in book if cutoff is None or r['frame_id']<=cutoff]
        locked = fold.direct_cells(obs,len(self.ids),history(rows,self.ids))
        out,_ = sports.replay(obs,root,locked,self.margin[:,keep],self.reader.hist,self.reader.index[keep],
                              self.times[keep],{},self.rules,scene_only=True)
        return out,{'SCENE_SET':out}


def domain_reader(case, md, obs, margin):
    if case['target'] == 'Dance':
        return None
    factory = KITTIReader if case['target'] == 'KITTI-V2' else SportsReader
    return factory(case,md,obs,margin)


def decode(reader, root, book, dest, cutoff=None):
    if reader is None:
        return root,{'F25':root}
    return reader.decode(root,book,dest,cutoff=cutoff)


def inputs(item):
    key,unit = item
    plan,source,slots = crossed.addresses(unit)
    _,_,_,target,md,obs,base,margin = run.archive.bank(source['unit'])
    case = unit['pin']['case']
    return key,unit,plan,source,slots,target,md,obs,base,margin,case


def register():
    guard = run.gaze.generation_guard()
    p = previous.OUT/'plan.json'
    baseline = previous.OUT/'before_GT.json'
    ref = read(baseline)
    assert len(ref['units'])==148 and not ref['GT_open_attempts']
    plan = verified(pinned(p))
    index = verified(plan['registration'])
    assert len(index['units'])==148 and not guard
    write(OUT/'plan.json',dict(protocol=sha(PROTOCOL),previous_plan=pinned(p),roots=pinned(baseline),
                               keys=list(index['units']),GT_open_attempts=0))


def historical_references(key):
    d,v = key.split('/')
    signed_root = signed.OUT/'units'/d/v
    recalled = typed.parent.OUT/'ORIGINAL'/d/v
    candidates = {
        'P_DIRECT':fold.joint.OUT.with_name('face_kitti_joint_direct_20261202')/'units'/d/v/'P_DIRECT',
        'FOLD':fold.OUT/'units'/d/v/'P'/'FOLD',
        'SIDE':signed_root/'SIDE',
        'UNION':recall.OUT/'units'/d/v/'UNION',
        'ORIGINAL_SIDE':recalled/'SIDE',
        'GEOMETRY':typed.OUT/d/v/'GEOMETRY',
        'FACTOR':compound.OUT/d/v/'FACTOR',
        'HOLD2':identity.OUT/d/v/'HOLD2',
    }
    origin = read(signed_root/'sealed.json')
    assert not origin['GT_open_attempts']
    candidates['ADD'] = Path(origin['parent']['folder'])
    return candidates


def certify_one(item):
    import torch
    torch.set_num_threads(1)
    guard = run.gaze.generation_guard()
    key,unit,_,source,_,target,md,obs,formal,margin,case = inputs(item)
    start = perf_counter()
    _,book,root = pilot.reference(key,unit,md)
    allrows = [(r['frame_id'],next(i for i,q in enumerate(md['episodes']) if q['expression_id']==r['query_id']),
                r['track_id'],r['view'],r['probability']) for r in book]
    assert all(list(a)==b for a,b in zip(allrows,source['paid'],strict=True))
    reader = domain_reader(case,md,obs,margin)
    built,stages = decode(reader,root,book,OUT/'reproduction'/key)
    differences = {}
    for name,directory in (historical_references(key) if target=='KITTI-V2' else {}).items():
        original = run.gaze.mask_from_seal(directory,md)
        differences[name] = int((stages[name]!=original).sum())
    assert not guard
    result = dict(key=key,formal_flips=int((built!=formal).sum()),stages=differences,
                  rows=int(formal.sum()),teacher=len(book),formal_path=source['unit']['task']['folder'],
                  seconds=perf_counter()-start,GT_open_attempts=0)
    path = OUT/'reproduction'/key/'unit.json'
    write(path,result)
    print(key,'formal flips',result['formal_flips'],differences,flush=True)
    return pinned(path)


def certify(pilot_only=False):
    guard = run.gaze.generation_guard()
    plan_path=OUT/'plan.json'
    checkpoint = read(plan_path)
    plan = verified(checkpoint['previous_plan'])
    items = verified(plan['registration'])['units']
    assert not checkpoint['GT_open_attempts'] and checkpoint['protocol']==sha(PROTOCOL)
    if pilot_only:
        items = {k:items[k] for k in run.PILOT}
    start = perf_counter()
    jobs = sorted(items.items(),key=lambda x:-x[1]['pin']['calls'])
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(certify_one,jobs))
    allrows = [verified(x) for x in units.items()]
    assert len(units)==(3 if pilot_only else 148) and not guard
    passed = all(not r['formal_flips'] and not any(r['stages'].values()) for r in allrows)
    write(OUT/('pilot.json' if pilot_only else 'reproduction.json'),
          dict(plan=sha(plan_path),units=units,passed=passed,elapsed=perf_counter()-start,GT_open_attempts=0))
    assert passed,'Historical reproduction failed. Inspect the per-stage differences.'


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('register','pilot','certify'))
    phase = cli.parse_args().phase
    if phase=='register':
        register()
    else:
        certify(pilot_only=phase=='pilot')
