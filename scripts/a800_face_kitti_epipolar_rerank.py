"""Hold the uncertain roster's cardinality while intervening on motion ranks."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_causal_pareto_counts as swap
from scripts import a800_face_kitti_epipolar_motion as epi
from scripts.a800_face_causal_fair_kitti_slices import slice_labels
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.analyze_pf_video_uncertainty import HOTA, unpack
import csv

NAME='face_kitti_epipolar_rerank_20261202'
OUT=epi.OUT.with_name(NAME)
PUBLIC=epi.prior.PUBLIC
gaze,read,write,sha=swap.gaze,swap.read,swap.write,swap.sha
ARMS=(*epi.METRICS,'EPI_ONLY')


def edits(obs,bits,order,signals,types,queries,paid):
    by=gaze.by_frame(obs)
    used=defaultdict(set)
    selected={k:bits.copy() for k in ARMS}
    for f,ix in by.items():
        for q,tr in paid.get(f,()):
            used[q].add(tr)
        for q,(tag,category) in queries.items():
            valid=(types[ix]==category)&np.isfinite(signals[:,ix]).all(axis=0)&~np.isin(obs[ix,1],list(used[q]))
            remove=ix[valid]
            n=int(bits[q,remove].sum())
            if not 0<n<len(remove):
                continue
            signed=(1 if tag=='moving' else -1)*signals[:,remove]
            prior=rankdata(order[q,remove])
            features=rankdata(signed,axis=1)
            votes=np.vstack((features+prior,features[-1]))
            for (name,out),scores in zip(selected.items(),votes,strict=True):
                rank=np.lexsort((remove,-prior,-scores))
                out[q,remove]=False
                out[q,remove[rank[:n]]]=True
    return selected


def contract():
    obs=np.array([[0,4],[0,6],[1,4],[1,6]])
    bits=np.array([[True,False,True,False]])
    order=bits.astype(float)
    m=np.array([[0.,1.,0.,1.]]*3)
    a=np.array(['car']*4)
    queries={0:('moving','car')}
    x=edits(obs,bits,order,m,a,queries,{1:[(0,4)]})
    np.testing.assert_array_equal(x['EPI_ONLY'],[[False,True,True,False]])
    np.testing.assert_array_equal(x['EPIPOLAR'],bits)
    print('PASS fixed roster count, original-rank ties and protected direct evidence',flush=True)


def one(args):
    unit,pin,signal,signal_pin,original_queries=args
    guard=gaze.generation_guard()
    d,v=(unit['case'][k] for k in ('pair','evaluated_video'))
    path=Path(signal)
    meta=read(path)
    features=path.with_name('evidence.npz')
    assert sha(path)==signal_pin and sha(features)==meta['fingerprint'] and not meta['GT_open_attempts']
    original=Path(original_queries)
    requested=Path(unit['case']['temporal_queries'])
    assert sha(original)==meta['query_sha'] and sha(requested)==unit['case']['temporal_queries_sha256']
    source_queries=read(original)['queries']
    assert source_queries==read(requested)['queries']
    assert [list(epi.prior.query_group(q['query_text'])) for q in source_queries]==meta['queries']
    o=swap.INDEPENDENT/'units'/d/v
    parent=o/'sealed.json'
    assert sha(parent)==pin
    p=read(parent)
    book=Path(p['book'])
    assert not p['GT_open_attempts'] and sha(book)==p['answers_sha']
    root=OUT/'units'/d/v
    prior_receipt=root/'sealed.json'
    if prior_receipt.exists():
        known=read(prior_receipt)
        assert not known['GT_open_attempts'] and known['source']==dict(p['task'],method='P')
        assert known['calls']==p['calls'] and len(known['tasks'])==len(ARMS)
        for t in known['tasks']:
            gaze.verify_predictions(Path(t['folder']))
        assert not guard
        return str(root),sha(prior_receipt)
    swap.OUT=OUT/'scratch'
    md,obs,order,pred,source,calls=swap.reference_order(unit,'F25',pin,independent=True)
    with np.load(features) as z:
        np.testing.assert_array_equal(obs,z['obs'])
        feat,types=z['signals'],z['types']
    yn={j:r for j,r in enumerate(meta['queries']) if r[0] in ('moving','still')}
    query={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    paid=defaultdict(list)
    for a in read(book):
        paid[a['frame_id']].append((query[a['query_id']],a['track_id']))
    variants=edits(obs,pred,order,feat,types,yn,paid)
    take=obs[:,0]<=meta['prefix_end']
    prefix=edits(obs[take],pred[:,take],order[:,take],feat[:,take],types[take],yn,paid)
    tasks=[]
    changes={}
    for name,out in variants.items():
        np.testing.assert_array_equal(out[:,take],prefix[name])
        for ids in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(out[:,ids].sum(axis=1),pred[:,ids].sum(axis=1))
        dest=root/name
        gaze.seal_mask(dest,md,out.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                       method=name,GT_open_attempts=len(guard))
        gaze.verify_predictions(dest)
        tasks.append(dict(pair=d,video=v,method=name,folder=str(dest)))
        changes[name]=int((out&~pred).sum())
    assert not guard
    path=root/'sealed.json'
    write(path,dict(tasks=tasks,source=dict(source,method='P'),changes=changes,GT_open_attempts=0,calls=calls))
    return str(root),sha(path)


def generate():
    guard=gaze.generation_guard()
    main=swap.INDEPENDENT/'before_GT.json'
    p=read(main)
    signals=epi.OUT/'before_GT.json'
    e=read(signals)
    assert not p['GT_open_attempts'] and not e['GT_open_attempts']
    vmap={Path(k).parent.name:(k,h) for k,h in e['units'].items()}
    old_queries={c['evaluated_video']:c['temporal_queries'] for c in epi.prior.cohort('full') if c['pair']=='C2'}
    assert set(vmap)==set(old_queries)
    work=[]
    for unit in read(swap.main.OUT/'plan.json')['units']:
        d,v=(unit['case'][k] for k in ('pair','evaluated_video'))
        if d in ('C2','C5'):
            root=swap.INDEPENDENT/'units'/d/v
            work.append((unit,p['units'][str(root)],*vmap[v],old_queries[v]))
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(one,work))
    tasks=[t for r in units for t in read(Path(r)/'sealed.json')['tasks']]
    assert len(units)==8 and len(tasks)==32 and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,primary=sha(main),evidence=sha(signals),GT_open_attempts=0))


def evaluate():
    p=OUT/'before_GT.json'
    r=read(p)
    assert not r['GT_open_attempts']
    assert r['primary']==sha(swap.INDEPENDENT/'before_GT.json') and r['evidence']==sha(epi.OUT/'before_GT.json')
    official=gaze.official_part(p,OUT/'official.json')['official']
    metrics=HOTA({'PRINT_CONFIG':False})
    rows=[]
    grouping=read(swap.main.OUT/'plan.json')['units']
    scores={}
    gates=[]
    for d in ('C2','C5'):
        lab=slice_labels(grouping,d)
        arms=defaultdict(list)
        for key,pin in r['units'].items():
            root=Path(key)
            if root.parts[-2]!=d:
                continue
            receipt=root/'sealed.json'
            assert sha(receipt)==pin
            unit=read(receipt)
            for t in [unit['source'],*unit['tasks']]:
                arms[t['method']].append(t)
        spectra={}
        for arm,tasks in arms.items():
            chunks=defaultdict(dict)
            total,_,err=result(tasks)
            assert err<=1e-9
            spectra[arm]={'ALL':total['HOTA']}
            for t in tasks:
                folder=Path(t['folder'])
                c=read(folder/'official_completion.json')
                detail=folder/'results'/'pedestrian_detailed.csv'
                assert sha(detail)==c['detailed_sha256']
                with detail.open() as f:
                    for row in csv.DictReader(f):
                        q=row['seq']
                        if q=='COMBINED':
                            continue
                        for label in ('moving','still'):
                            if label in lab[q]:
                                chunks[label][q]=unpack(row,metrics)
            for label in ('moving','still'):
                assert len(chunks[label])==95
                spectra[arm][label]=float(metrics.combine_sequences(chunks[label])['HOTA'].mean()*100)
        scores[d]=spectra
        for label in ('ALL','moving','still'):
            values={arm:x[label] for arm,x in spectra.items()}
            benefit=values['EPIPOLAR']-values['P']
            gates.append(benefit>=0 and values['EPIPOLAR']>max(values[a] for a in ('RAW_FLOW','HOMOGRAPHY')))
            rows.append([d,label,values['P'],*(values[k] for k in ARMS),benefit])
    passed=all(gates)
    write(PUBLIC/(NAME+'.json'),dict(seal=sha(p),official=official,scores=scores,gate=passed,GT_open_attempts=0))
    doc='# KITTI 全视频固定人数动静排序\n\n'
    doc+=table(['方向','切面','原 F25',*ARMS,'EPIPOLAR−原'],
               [[*a[:2],*(f'{x:.5f}' for x in a[2:])] for a in rows])
    doc+=f'\n\n联合门槛{"通过" if passed else "未通过"}。全部保持当前原名单人数、框和 ID，'
    doc+='被问过的成员不参与替换。零新教师／GPU。 [事前登记](face_kitti_epipolar_rerank_20261202_PROTOCOL.md)\n'
    (PUBLIC/(NAME+'.md')).write_text(doc,encoding='utf-8')
    print(rows,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
