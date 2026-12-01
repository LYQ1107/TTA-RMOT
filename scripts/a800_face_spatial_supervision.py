"""Replay pre-answer forecasts and audit their actual supervision after sealing."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.special import expit

from scripts.a800_face_spatial_factor import (ROOT as SPATIAL,EDGE,PAIRS,cohort,read,file_sha,atomic_json,metadata,
    subset_metadata,margin_bank,mask_from_seal,adjusted,student_probability,Trust,generation_guard)
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_measurement_tables import table,PUBLIC

ROOT=SPATIAL.parent/'face_spatial_supervision_20261201'


def generate(c):
    guard=generation_guard()
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    parent=EDGE/'RSI'/p/v
    src=SPATIAL/p/v/'sealed.json'
    original=read(src)
    assert file_sha(src)==read(SPATIAL/'full_seal.json')['units'][str(src.parent)]
    rows=[]
    if original['eligible']:
        md=subset_metadata(t,v)
        bank=md['videos'][v]
        obs=np.array(bank['observations'])
        assert file_sha(parent/'LEARNED'/'predictions_seal.json')==original['parent']
        base=mask_from_seal(parent/'LEARNED',md)
        qids=[e['expression_id'] for e in md['episodes']]
        eligible=[q for q in qids if q in original['eligible']]
        qinds=[qids.index(q) for q in eligible]
        local=[original['eligible'][q] for q in eligible]
        paired={j:[i for i,(s,_,n) in enumerate(local) if s!=side and n==neutral]
                for j,(side,_,neutral) in enumerate(local)}
        paired={j:jj for j,jj in paired.items() if jj}
        starts=np.array([e['start'] for e in metadata(t)['episodes'] if e['video_id']==v])[qinds]
        margins=margin_bank(t,PAIRS[p][0])
        keys={tuple(o):i for i,o in enumerate(obs)}
        byframe=defaultdict(list)
        assert file_sha(parent/'actions.json')==read(parent/'sealed.json')['files']['actions.json']
        for a in read(parent/'actions.json'):
            if a['query_id'] in eligible:
                assert max(a['causal_frames'])<=a['frame_id']
                byframe[a['frame_id']].append(a)
        trust=Trust()
        assert len(byframe)==len(original['calibration'])
        for record in original['calibration']:
            f=record['frame']
            aa=byframe[f]
            obs_ix=np.array([keys[f,a['track_id']] for a in aa])
            js=np.array([eligible.index(a['query_id']) for a in aa])
            native=expit(margins[starts[:,None]+obs_ix].astype(float))
            mask=native>.5
            for j,a in enumerate(aa):
                prev=keys.get((f-1,a['track_id']))
                if prev is not None:
                    mask[:,j]=base[qinds,prev]
            b=student_probability(mask,native)
            boxes=np.array([bank['lines'][i].split(',')[2:6] for i in obs_ix],float)
            path=Path(bank['image_root'])/(f'{f:06d}'+('.jpg' if t=='SportsMOT' else '.png'))
            with Image.open(path) as im:
                x=np.clip((boxes[:,0]+boxes[:,2]/2)/im.width,.05,.95)
            z=np.where(np.array([side=='right' for side,_,_ in local])[:,None],x,1-x)
            _,factor=adjusted(b,z,paired)
            col=np.arange(len(aa))
            b,factor=b[js,col],factor[js,col]
            y=np.array([a['probability'] for a in aa])
            w=trust.weight
            mixed=b+w*(factor-b)
            trust.update(b,factor,y)
            np.testing.assert_allclose([w,trust.weight,((b-y)**2).sum(),((factor-y)**2).sum()],
                    [record['enter'],record['next'],record['base_loss'],record['factor_loss']],rtol=1e-12,atol=1e-12)
            for a,ix,j,b0,f0,h0,y0 in zip(aa,obs_ix,js,b,factor,mixed,y,strict=True):
                rows.append([f,a['track_id'],qinds[j],int(ix),b0,f0,h0,y0])
    assert not guard
    path=ROOT/p/(v+'.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,dict(forecasts=rows,source=file_sha(src),GT_open_attempts=len(guard)))
    return str(path),file_sha(path)


def evaluate(job):
    path,h=job
    path=Path(path)
    assert file_sha(path)==h
    p,v=path.parent.name,path.stem
    rec=read(path)
    assert rec['GT_open_attempts']==0
    data=np.array(rec['forecasts'])
    z=np.zeros(13)
    if len(data):
        t=PAIRS[p][1]
        obs,truth=labels(subset_metadata(t,v),t,v)
        q,col=data[:,2:4].astype(int).T
        np.testing.assert_array_equal(obs[col],data[:,:2])
        b,f,m,teacher=data[:,4:].T
        gt=truth[q,col]
        flip=(b>.5)!=(f>.5)
        tie=(b==.5)|(f==.5)
        flip &= ~tie
        supports_teacher=(teacher>.5)==(f>.5)
        supports_gt=gt==(f>.5)
        z[:]=[len(gt),*((((x-gt)**2).sum()) for x in (b,f,m)),*((((x-teacher)**2).sum()) for x in (b,f,m)),
              flip.sum(),(flip&supports_teacher&supports_gt).sum(),(flip&supports_teacher&~supports_gt).sum(),
              (flip&~supports_teacher&supports_gt).sum(),(flip&~supports_teacher&~supports_gt).sum(),tie.sum()]
    return p,v,z


def main(scope):
    if scope=='generate':
        with ProcessPoolExecutor(10) as ex:
            hashes=dict(ex.map(generate,cohort('full')))
        assert len(hashes)==148
        atomic_json(ROOT/'seal.json',dict(units=hashes))
        return
    jobs=read(ROOT/'seal.json')['units'].items()
    with ProcessPoolExecutor(10) as ex:
        units=list(ex.map(evaluate,jobs))
    rows=[];cis={}
    for p in PAIRS:
        groups=defaultdict(lambda:np.zeros(13))
        for direction,v,z in units:
            if direction==p:
                groups[v.rsplit('_c',1)[0]]+=z
        a=np.stack(list(groups.values()))
        z=a.sum(0); n=int(z[0])
        rows.append([p,n,*([x/n for x in z[1:7]] if n else [None]*6),*map(int,z[7:])])
        if n and p in ('C3','C4'):
            ix=np.random.RandomState(0).randint(len(a),size=(2000,len(a)))
            s=a[ix].sum(1); ok=s[:,0]>0
            cis[p]=np.percentile((s[ok,1]-s[ok,2])/s[ok,0],[2.5,97.5]).tolist()
    assert sum(r[1] for r in rows)==2674
    name='face_spatial_supervision_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,ci_gt_brier_gain=cis,seal=file_sha(ROOT/'seal.json'),
            units={p+'/'+v:z.tolist() for p,v,z in units}))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 相同付费位置上，真实匹配与教师怎样评价空间修正',
         table(['方向','提问','父 GT Brier','几何 GT Brier','在线 GT Brier','父教师 Brier','几何教师 Brier','在线教师 Brier','翻转','双方支持几何','仅教师支持几何','仅 GT 支持几何','双方支持父','阈值并列'],[[x if x is not None else '—' for x in r] for r in rows]),
         '提问前预报、整帧平方和以及进入/更新后的权重逐项复现前一轮收据。Brier 越低越好。四格计数仅含两种预报在 0.5 两侧且均未打平的情况。位置是实际主动采样的子集，不能外推为完整候选准确率。未产生新教师调用。[逐视频统计与体育聚类区间]('+name+'.json)'])+'\n')


if __name__=='__main__':
    main(sys.argv[1])
