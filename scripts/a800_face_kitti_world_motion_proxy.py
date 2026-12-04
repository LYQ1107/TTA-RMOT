"""Compare archived image motion measurements to measured physical world speed offline."""
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import a800_face_kitti_world_motion_audit as audit
from scripts import a800_face_kitti_epipolar_motion as epi
from scripts import a800_face_kitti_foreground_flow as flow

OUT=audit.OUT
read,write,sha,pin=audit.read,audit.write,audit.sha,audit.pin


def bank(data,receipt,key,digest,gt):
    seal=read(receipt)
    master=read(receipt.parents[1 if gt!='file' else 2]/'before_GT.json')
    addresses=master[digest]
    assert not seal['gt' if gt=='sha' else 'GT_open_attempts']
    assert sha(receipt)==addresses[str(receipt)]
    assert sha(data)==seal[gt]
    with np.load(data) as rows:
        return rows['obs'],rows[key],pin(receipt)


def signals(video,obs):
    a=audit.road.OUT/video
    b=epi.OUT/video
    c=flow.FIRST_ATTEMPT/'measurements'/video
    ao,x,p=bank(a/'evidence.npz',a/'seal.json','scores','pins','sha')
    bo,y,q=bank(b/'evidence.npz',b/'sealed.json','signals','units','fingerprint')
    co,z,r=bank(c/'flows.npz',c/'seal.json','speed','sensors','file')
    for o in (ao,bo,co):
        np.testing.assert_array_equal(obs,o)
    return {'未补偿中心位移':x[1],'全图补偿残差':x[2],'道路中心补偿':x[4],
            '道路框底补偿':x[5],'极线残差':y[2],'框内像素流':z[1]},[p,q,r]


def score(x,y,valid):
    use=np.isfinite(x)&np.isfinite(y)&valid
    hard=use&((y<=.25)|(y>=1.5))
    fast=y[hard]>=1.5
    n=len(fast)
    return dict(support=int(use.sum()),fast=int(fast.sum()),still=int(n-fast.sum()),
                auc=audit.auc(fast,x[hard]) if fast.any() and not fast.all() else None,
                spearman=(float(spearmanr(x[use],y[use]).statistic) if use.sum()>2
                          and np.ptp(x[use])>0 and np.ptp(y[use])>0 else None))


def video(v):
    local=audit.gaze.subset_metadata(audit.TARGET,v)
    labels,_=audit.labels(v)
    bank=local['videos'][v]
    obs=np.asarray(bank['observations'])
    boxes=np.asarray([s.split(',')[2:6] for s in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    world=np.full(len(obs),np.nan)
    for t,ix in audit.gaze.by_frame(obs).items():
        candidates=labels[t]
        if not candidates:
            continue
        ids=sorted(candidates)
        a,b=audit.match(boxes[ix],np.array([candidates[id]['box'] for id in ids]))
        for i,idx in zip(np.asarray(ix)[a],b,strict=True):
            id=ids[idx]
            if candidates[id]['type']==1 and (out:=audit.speed(labels,t,id,10)) is not None:
                world[i]=out[0]
    x,pins=signals(v,obs)
    common=np.isfinite(np.stack(list(x.values()))).all(0)
    return dict(v=v,world=int(np.isfinite(world).sum()),signals=pins,
                own={s:score(z,world,np.ones(len(obs),bool)) for s,z in x.items()},
                common={s:score(z,world,common) for s,z in x.items()})


def evaluate():
    r=read(OUT/'RESULT.json')
    assert r['scope']=='ORACLE_OFFLINE_ONLY' and not r['teacher'] and not r['gpu']
    for name,meta in r['assets'].items():
        assert sha(OUT/'assets'/name)==meta['sha256']
    units={v:video(v) for v in r['videos']}
    write(OUT/'PROXY.json',dict(units=units,motion=pin(OUT/'RESULT.json'),
          protocol=pin(OUT/'PROXY_PROTOCOL.md'),scope='ORACLE_OFFLINE_ONLY',gpu=0,teacher=0))
    print({v:{s:(x['support'],x['auc']) for s,x in y['own'].items()} for v,y in units.items()},flush=True)


if __name__=='__main__':
    evaluate()
