"""Audit the joint, non-transferable visual budget of a sealed condition replay."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path('/dev/shm')
OUT=ROOT/'face_joint_credit_20261204'
CON=ROOT/'face_conjunction_budget_20261204'
FOCUS=ROOT/'face_visual_dependence_20261204'
CROP=ROOT/'face_priced_temporal_coverage_20261204_slots'
DIRS=('C1','C2','C3','C4','C5','C6')
GT_ATTEMPTS=[]


def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,Path)):
        f=Path(str(args[0]))
        if f.name in {'gt.txt','labels.json'} or 'gt_template' in f.parts:
            GT_ATTEMPTS.append(str(f))
            raise PermissionError('Budget verification accepts sealed receipts only')


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path):
    return [str(path),sha(path)]


def verify(stamp):
    path,digest=stamp
    raw=Path(path).read_bytes()
    assert sha256(raw).hexdigest()==digest,path
    return json.loads(raw)


def balances(release, *bills):
    balance=0
    least=0
    first=None
    negatives=0
    series=[]
    for t in sorted(set(release).union(*(set(x) for x in bills))):
        paid=sum(x.get(t,0) for x in bills)
        balance+=release.get(t,0)-paid
        if balance<0:
            first=t if first is None else first
            negatives+=1
        least=min(least,balance)
        series.append([t,release.get(t,0),paid,balance])
    return dict(final=balance,minimum=least,first_negative=first,negative_frames=negatives,series=series)


def contract():
    x={1:120,5:100}
    a={1:80,6:100}
    b={3:100}
    assert balances(x,a)['minimum']==balances(x,b)['minimum']==0
    both=balances(x,a,b)
    assert both['final']==-60 and both['first_negative']==3 and both['minimum']==-60
    assert balances({4:100},{4:100})['first_negative'] is None
    assert balances({4:100},{3:100})['first_negative']==3
    # The replay re-encodes a potentially shared view if it keeps old root probabilities.
    assert balances({0:64},{0:64},{0:64})['final']==-64
    print('PASS prefix financing, same-frame release, independent budgets and duplicate charge')


def study():
    sys.addaudithook(audit)
    sources=dict(plan=pin(CON/'plan.json'),tracking=pin(CON/'tracking'/'before_GT.json'),
         report=pin(CON/'RESULT.json'),repeat=pin(CON/'answers.json'),
         paired_focus=pin(FOCUS/'plan.json'),focus_paid=pin(FOCUS/'confirm'/'evidence.json'),
         priced_crops=pin(CROP/'plan.json'))
    m={k:verify(v) for k,v in sources.items()}
    for k in ('plan','tracking','repeat','paired_focus','focus_paid','priced_crops'):
        assert not m[k]['GT_open_attempts']
    assert abs(m['report']['means']['MIXED_RSI']-48.173563384988476)<1e-10
    for path,digest in m['report']['sources'].items():
        assert sha(path)==digest,path
    assert m['tracking']['totals']=={'videos':148,'queries':3506}
    assert set(m['plan']['units'])==set(m['paired_focus']['units'])==set(m['focus_paid']['units'])==set(m['priced_crops']['units'])
    tracking={verify([p,h])['key']:[p,h] for p,h in m['tracking']['units'].items()}
    by_dir={d:Counter() for d in DIRS}
    units={}
    for key,stamp in sorted(m['plan']['units'].items()):
        d,v=key.split('/')
        road=d in ('C2','C5')
        root=verify(stamp)
        r=verify(tracking[key])
        assert not root['GT_open_attempts'] and not r['GT_open_attempts'] and r['audit']['source']==stamp
        parent=verify(root['parent'])
        paid=verify(parent['evidence'])
        assert not parent['GT_open_attempts'] and not paid['GT_open_attempts']
        visits=verify(paid['data'])

        focus_stamp=m['paired_focus']['units'][key]
        focus_plan=verify(focus_stamp)
        focus=verify(m['focus_paid']['units'][key])
        assert focus['plan']==focus_stamp and focus_plan['parent']==m['priced_crops']['units'][key]
        observed=verify(focus['data'])
        assert {(x['t'],x['k'],tuple(x['queries'])) for x in observed}=={
            (int(t),r['track'],tuple(q for q,_ in r['questions'])) for t,rows in focus_plan['schedule'].items() for r in rows}
        focus_bill=Counter()
        for row in observed:
            focus_bill[row['t']]+=256
        fees=focus['cost']
        assert fees.get('FOCUS_visual',0)==sum(focus_bill.values())
        assert fees.get('FOCUS_forward',0)==len(observed)==focus_plan['stats'].get('sites',0)

        funding=verify(m['priced_crops']['units'][key])
        assert focus_plan['evidence']==funding['donor']
        donor=verify(funding['donor'])
        released={int(t):n for t,n in funding['release'].items()}
        root_rows=verify(donor['data'])
        assert released=={r['frame']:r['native_visual']-r['visual']+100*len(r['first']) for r in root_rows}
        assert sum(released.values())==funding['cost']['release']==focus_plan['stats'].get('tokens_released',0)
        only_focus=balances(released,focus_bill)
        assert only_focus['minimum']>=0
        assert only_focus['final']==focus_plan['stats'].get('tokens_unspent',0)

        repeated=m['repeat']['units'].get(key)
        rep_bill=Counter()
        rep_count=Counter()
        if repeated is not None:
            s=verify(repeated)
            assert not s['GT_open_attempts'] and s['plan']==stamp and r['audit']['answers']==repeated
            ret=verify(s['data'])
            original={x['t']:x for x in visits}
            for x in ret:
                t=x['t']
                assert len(x['atom'])+len(x['whole'])==len(root['schedule'][str(t)]['atom'])+len(root['schedule'][str(t)]['whole'])
                y=original[t]
                known=y['crop_sha'] if road else y['arms']['RANDOM']['image_sha']
                assert x['crop_sha']==known
                rep_bill[t]+=100 if road else 64
                rep_count.update(questions=len(x['root'])+len(x['atom'])+len(x['whole']),
                    root=len(x['root']),extra=len(x['atom'])+len(x['whole']),forwards=1)
            assert sum(rep_bill.values())==s['cost']['visual'] and len(ret)==s['cost']['forwards']
            assert rep_count['questions']==s['cost']['questions']
        else:
            assert r['audit']['answers'] is None and not root['schedule']

        counts=Counter(episodes=root['queries'],released=sum(released.values()),
            focus_visual=sum(focus_bill.values()),focus_answers=fees.get('FOCUS_answers',0),
            focus_calls=fees.get('FOCUS_forward',0),
            repeat_visual=sum(rep_bill.values()),repeat_calls=rep_count['forwards'],
            repeat_questions=rep_count['questions'],repeat_root=rep_count['root'],repeat_extra=rep_count['extra'])
        proof=dict(focus=only_focus)
        if road:
            purchase=verify(paid['plan'])
            assert purchase['card']['funding']==m['priced_crops']['units'][key]
            expected=funding['schedule']
            assert {(r['t'],r['k']) for r in visits}=={(int(t),a['COVERAGE']['track']) for t,a in expected.items()}
            assert len(visits)==paid['cost']['forwards']==funding['cost']['crops']
            bills=Counter({a['t']:100 for a in visits})
            assert sum(bills.values())==paid['cost']['visual']
            crop_only=balances(released,bills)
            assert crop_only['minimum']>=0 and crop_only['final']==funding['cost']['unspent']
            mixed=balances(released,focus_bill,bills)
            used=balances(released,focus_bill,bills,rep_bill)
            same_addresses={(x['t'],x['k']) for x in visits}&{(x['t'],x['k']) for x in observed}
            counts.update(original_crop_visual=paid['cost']['visual'],original_crop_calls=paid['cost']['forwards'],
                 original_crop_answers=paid['cost']['questions'],shared_addresses=len(same_addresses),
                 optimistic_deficit=max(0,-mixed['final']),actual_deficit=max(0,-used['final']),
                 optimistic_prefix_deficit=max(0,-mixed['minimum']),actual_prefix_deficit=max(0,-used['minimum']),
                 venues_overdrawn=int(mixed['minimum']<0),end_overdrawn=int(mixed['final']<0))
            proof.update(crop=crop_only,joint_fuse_lower_bound=mixed,joint_actual_repeated=used)
        else:
            f=paid['counts']
            n=sum(len(r['arms']['RANDOM']['extra']) for r in visits)
            counts.update(rerender_original_visual=f['ORIGINAL_visual'],
                low_root_visual=f['LOW_visual'],random_visual=f['RANDOM_visual'],
                random_landings=f['new_sites'],random_extra_answers=n,
                root_resolution_credit=f['ORIGINAL_visual']-f['LOW_visual'],
                root_multiplexed_fwd=f['RANDOM_forwards'])
            assert f['RANDOM_visual']-f['LOW_visual']==64*f['new_sites'] and n==f['new_questions']
        by_dir[d].update(counts)
        units[key]=dict(counts=dict(counts),proof=proof,source=stamp,root_replay=parent['evidence'],
            focus=focus_stamp,focus_paid=m['focus_paid']['units'][key],repeat=repeated)

    audited=sum(by_dir.values(),Counter())
    assert audited['episodes']==3506 and len(units)==148
    assert audited['repeat_visual']==m['repeat']['total']['visual']
    assert audited['focus_visual']==m['focus_paid']['cost']['FOCUS_visual']
    assert not GT_ATTEMPTS
    report=dict(by_direction={d:dict(b) for d,b in by_dir.items()},total=dict(audited),units=units,
                sources=sources,protocol=pin(OUT/'PROTOCOL.md'),GT_open_attempts=0,
                new_teacher_calls=0,new_GPU_calls=0)
    (OUT/'RESULT.json').write_text(json.dumps(report,indent=2)+'\n')
    print({d:dict(by_dir[d]) for d in ('C2','C5')},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('contract','study'))
    globals()[p.parse_args().stage]()
