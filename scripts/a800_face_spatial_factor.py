"""Transfer measured horizontal position across subjects for explicit spatial expressions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image
from scipy.special import expit
from flex_uda.active.identity_edge import student_probability
from flex_uda.active.opposed_exchange import Trust
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a800_face_dispute_clock import (ROOT as PREVIOUS,EDGE,cohort,PAIRS,metadata,margin_bank,
                                         read,file_sha,atomic_json,subset_metadata,mask_from_seal,generation_guard)
from scripts.a800_face_shared_scene_report import task

ROOT=PREVIOUS.parent/'face_spatial_factor_20261201'
MODES=('ODDS','SHAM','FACTOR','HALF','ADAPT','ADAPT_AT_PARENT','PARENT_AT_ADAPT')
PATTERN=re.compile(r'\b(?:on|to|at)\s+(?:the\s+)?(?P<loc>left|right)(?:[- ]hand)?(?:[- ]side)?\b|\b(?P<team>left|right)[- ]side\s+team\b',re.I)


def parse(text):
    matches=list(PATTERN.finditer(text))
    if len(matches)!=1:
        return None
    m=matches[0]
    if re.match(r'\s+of\b',text[m.end():],re.I):
        return None
    kind='team' if m['team'] else 'location'
    name=(m['loc'] or m['team']).lower()
    neutral=' '.join(PATTERN.sub(' SIDE_TEAM ' if m['team'] else ' SIDE ',text.lower()).strip(' .?!,;:').split())
    return name,kind,neutral


def odds(b,z):
    return b*z/(b*z+(1-b)*(1-z))


def adjusted(b,z,opposites):
    direct=odds(b,z)
    factor=direct.copy()
    for j,partners in opposites.items():
        factor[j]=np.minimum(1,b[j]+b[partners].mean(0))*z[j]
    return direct,factor


def countmatch(bits,scores,ids,donor):
    rank=np.lexsort((np.broadcast_to(ids,bits.shape),-scores,~bits),axis=1)
    out=np.zeros_like(bits)
    np.put_along_axis(out,rank,np.arange(len(ids))[None,:]<donor.sum(1,keepdims=True),axis=1)
    return out


def contract():
    assert parse('cars on the left-hand side.')[2]==parse('cars to the right!')[2]
    assert parse('players on the left of number three') is None and parse('cars were left behind') is None
    assert parse('left-side team player')[1]=='team'
    a=np.array([[.6,.3],[.5,.5]])
    z=np.array([[.2,.7],[.8,.3]])
    direct,f=adjusted(a,z,{0:[1],1:[0]})
    np.testing.assert_allclose(f[0]+f[1],np.minimum(1,a.sum(0)))
    np.testing.assert_allclose(odds(a,.5),a)
    bits=np.array([[True,False],[False,True]])
    assert np.array_equal(countmatch(bits,np.full_like(a,.5),[5,3],bits),bits)
    np.testing.assert_allclose(direct[0],odds(a,z)[0])


def run(c):
    start=time.perf_counter()
    guard=generation_guard()
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    src=EDGE/'RSI'/p/v
    parent=task(src,'LEARNED')
    md=subset_metadata(t,v)
    text_path=Path(c['temporal_queries'])
    assert file_sha(text_path)==c['temporal_queries_sha256']
    qs=read(text_path)['queries']
    assert [q['query_id'] for q in qs]==[e['expression_id'] for e in md['episodes']]
    parsed=[parse(q['query_text']) for q in qs]
    eligible=np.flatnonzero([a is not None for a in parsed])
    check=read(src/'sealed.json')
    folder=ROOT/p/v
    folder.mkdir(parents=True,exist_ok=True)
    dsrc=Path(parent['folder'])
    pref=file_sha(dsrc/'predictions_seal.json')
    tasks=[]
    log=[]
    paired={}
    if not len(eligible):
        verify_predictions(dsrc)
        tasks=[dict(parent,method=m) for m in MODES]
    else:
        bank=md['videos'][v]
        obs=np.asarray(bank['observations'])
        bxs=np.array([l.split(',')[2:6] for l in bank['lines']],float)
        base=mask_from_seal(dsrc,md)
        full=metadata(t)
        starts=np.array([e['start'] for e in full['episodes'] if e['video_id']==v])[eligible]
        rawbank=margin_bank(t,PAIRS[p][0])
        local=[parsed[q] for q in eligible]
        right=np.array([a[0]=='right' for a in local])[:,None]
        for j,(side,kind,neutral) in enumerate(local):
            matches=[i for i,(s,k,n) in enumerate(local) if s!=side and n==neutral]
            if matches:
                paired[j]=matches
        byqid={qs[q]['query_id']:j for j,q in enumerate(eligible)}
        journal=src/'actions.json'
        assert file_sha(journal)==check['files']['actions.json']
        paid=defaultdict(list)
        for a in read(journal):
            assert max(a['causal_frames'])<=a['frame_id']
            if a['query_id'] in byqid:
                paid[a['frame_id']].append(a)
        trust=Trust()
        pred={m:np.empty((len(eligible),len(obs)),bool) for m in MODES}
        order=np.argsort(obs[:,0],kind='stable')
        blocks=np.split(order,np.flatnonzero(np.diff(obs[order,0]))+1)
        prev={}
        last=None
        for ix in blocks:
            f=int(obs[ix[0],0])
            ids=obs[ix,1]
            loc={tr:j for j,tr in enumerate(ids)}
            path=Path(bank['image_root'])/(f'{f:06d}'+('.jpg' if t=='SportsMOT' else '.png'))
            with Image.open(path) as im:
                width=im.width
            x=np.clip((bxs[ix,0]+bxs[ix,2]/2)/width,.05,.95)
            z=np.where(right,x[None,:],1-x[None,:])
            native=expit(rawbank[starts[:,None]+ix].astype(float))
            original=base[np.ix_(eligible,ix)]
            b=student_probability(original,native)
            direct,factor=adjusted(b,z,paired)
            adapt=b+trust.weight*(factor-b)
            for m,new in zip(MODES[:5],[direct,odds(b,1-z),factor,(b+factor)/2,adapt]):
                pred[m][:,ix]=np.where(new==.5,original,new>.5)
            changed=pred['ADAPT'][:,ix]
            pred['ADAPT_AT_PARENT'][:,ix]=countmatch(changed,adapt,ids,original)
            pred['PARENT_AT_ADAPT'][:,ix]=countmatch(original,b,ids,changed)
            if f in paid:
                prior=native>.5
                if last is not None and last+1==f:
                    for j,tr in enumerate(ids):
                        if tr in prev:
                            prior[:,j]=base[eligible,prev[tr]]
                prior_prob=student_probability(prior,native)
                _,alternate=adjusted(prior_prob,z,paired)
                js=np.array([byqid[a['query_id']] for a in paid[f]])
                ks=np.array([loc[a['track_id']] for a in paid[f]])
                y=np.array([a['probability'] for a in paid[f]])
                old=trust.weight
                trust.update(prior_prob[js,ks],alternate[js,ks],y)
                log.append(dict(frame=f,questions=len(y),enter=old,next=trust.weight,
                                base_loss=float(((prior_prob[js,ks]-y)**2).sum()),factor_loss=float(((alternate[js,ks]-y)**2).sum())))
            prev=dict(zip(ids,ix))
            last=f
        for m in MODES:
            mask=base.copy()
            mask[eligible]=pred[m]
            dest=folder/m
            seal_mask(dest,md,mask.ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
            verify_predictions(dest)
            tasks.append(dict(folder=str(dest),method=m,pair=p,video=v))
    assert not guard
    atomic_json(folder/'sealed.json',dict(tasks=tasks,gt=len(guard),calls=check['calls'],parent=pref,
              eligible={qs[q]['query_id']:parsed[q] for q in eligible},opposites=len(paired),calibration=log,
              wall=time.perf_counter()-start,alias=not len(eligible)))
    return str(folder),file_sha(folder/'sealed.json'),tasks


def launch(scope):
    contract()
    with ProcessPoolExecutor(10) as pool:
        u=list(pool.map(run,cohort(scope)))
    atomic_json(ROOT/(scope+'_seal.json'),dict(units={k:h for k,h,_ in u},tasks=[t for _,_,ts in u for t in ts]))


if __name__=='__main__':
    launch(sys.argv[1])
