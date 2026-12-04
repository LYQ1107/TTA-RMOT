"""Offline-only physical motion and language agreement on the four KITTI DEV videos."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

from flex_uda.a100.runtime import ROOT, relocate
from scripts import a800_face_road_motion as road
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_raw_reuse import gaze, read, write, sha

OUT=Path('/dev/shm/face_kitti_world_motion_audit_20261204')
REFERENCE=OUT.with_name('face_conjunction_budget_20261204')/'tracking'/'before_GT.json'
TEMPLATE=Path('/data3/user/TTA-RMOT-assets/flexhook/refer-kitti-v2/gt_template')
ASSET_HOST='https://s3.eu-central-1.amazonaws.com/avg-kitti/'
TARGET='KITTI-V2'
LAGS=(5,10,20)
TYPE={'Car':1,'Van':1,'Truck':1,'Tram':1,'Pedestrian':2,'Person_sitting':2}


def pin(f):
    return str(f),sha(f)


def zip_text(asset,path):
    with ZipFile(OUT/'assets'/asset) as archive:
        return archive.read(path).decode()


def read_pose(video):
    oxts=np.loadtxt(zip_text('data_tracking_oxts.zip',f'training/oxts/{video}.txt').splitlines())
    calib={}
    for line in zip_text('data_tracking_calib.zip',f'training/calib/{video}.txt').splitlines():
        name,*params=line.split()
        calib[name.rstrip(':')]=np.array(params,float)
    lat,lon=np.deg2rad(oxts[:,:2]).T
    earth=6378137.*np.cos(lat[0])
    x=earth*lon
    y=earth*np.log(np.tan(np.pi/4+lat/2))
    location=np.column_stack((x,y,oxts[:,2]))
    location-=location[0]
    pose=np.broadcast_to(np.eye(4),(len(oxts),4,4)).copy()
    pose[:,:3,:3]=Rotation.from_euler('xyz',oxts[:,3:6]).as_matrix()
    pose[:,:3,3]=location
    imu,velo,rect=np.eye(4),np.eye(4),np.eye(4)
    imu[:3]=calib['Tr_imu_velo'].reshape(3,4)
    velo[:3]=calib['Tr_velo_cam'].reshape(3,4)
    rect[:3,:3]=calib['R_rect'].reshape(3,3)
    return pose@np.linalg.inv(rect@velo@imu)


def labels(video):
    pose=read_pose(video)
    rows=defaultdict(dict)
    for line in zip_text('data_tracking_label_2.zip',f'training/label_02/{video}.txt').splitlines():
        t,k,kind,*fields=line.split()
        if int(k)<0 or kind not in TYPE:
            continue
        values=np.asarray(fields,float)
        box=np.r_[values[3:7]]
        point=values[10:13]
        t,k=int(t),int(k)
        if point[2]<=0:
            continue
        assert k not in rows[t]
        rows[t][k]=dict(type=TYPE[kind],box=box,camera=point,world=(pose[t]@np.r_[point,1.])[:3])
    return rows,len(pose)


def box_iou(a,b):
    lower=np.maximum(a[:,None,:2],b[None,:,:2])
    upper=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(0.,upper-lower).prod(-1)
    union=(a[:,2:]-a[:,:2]).prod(-1)[:,None]+(b[:,2:]-b[:,:2]).prod(-1)-inter
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)


def match(boxes,truth_boxes):
    overlap=box_iou(boxes,truth_boxes)
    score=np.where(overlap>=.5,overlap+min(overlap.shape)+1,0.)
    ri,rj=linear_sum_assignment(score,maximize=True)
    keep=overlap[ri,rj]>=.5
    return ri[keep],rj[keep]


def speed(data,t,id,lag):
    p=data[t].get(id)
    q=data.get(t-lag,{}).get(id)
    if p is None or q is None or p['type']!=q['type']:
        return None
    world=np.linalg.norm((p['world']-q['world'])[:2])*10/lag
    camera=np.linalg.norm((p['camera']-q['camera'])[[0,2]])*10/lag
    return world,camera


def table_speeds(valid):
    array=np.asarray(list(valid.values()),float)
    if not len(array):
        return dict(n=0)
    return dict(n=len(array),slow=int((array<=.25).sum()),mid=int(((array>.25)&(array<1.5)).sum()),
                fast=int((array>=1.5).sum()),quantiles=np.quantile(array,[.1,.25,.5,.75,.9]).tolist())


def auc(y,z):
    n=int(y.sum())
    return float((rankdata(z)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def check():
    # A camera translating 10 m/s past a stationary scene makes the object
    # move at 10 m/s in camera coordinates and 0 m/s in world coordinates.
    rows={0:{5:dict(type=1,world=np.array([20.,0,0]),camera=np.array([0.,0,20.]))},
          5:{5:dict(type=1,world=np.array([20.,0,0]),camera=np.array([0.,0,15.]))}}
    assert speed(rows,5,5,5)==(0.,10.)
    a=np.array([[0,0,15,15],[30,10,45,25]])
    x,y=match(a,a[::-1])
    np.testing.assert_array_equal(x,[0,1])
    np.testing.assert_array_equal(y,[1,0])


def alignment(md,track,video):
    accepted=defaultdict(set)
    scores={}
    targets=defaultdict(Counter)
    for q,e in enumerate(md['episodes']):
        f=TEMPLATE/video/e['expression_id']/'gt.txt'
        for line in f.read_text().splitlines():
            t,id,*fields=line.split(',')
            t,id=int(float(t))-1,int(float(id))
            x,y,w,h=map(float,fields[:4])
            row=t,id,x,y,w,h
            if row not in scores:
                options=track.get(t,{})
                if options:
                    ids=sorted(options)
                    b=box_iou(np.array([[x,y,x+w,y+h]]),np.array([options[k]['box'] for k in ids]))[0]
                    best=int(np.argmax(b))
                    scores[row]=ids[best],float(b[best])
                else:
                    scores[row]=None,0.
                rid,iou=scores[row]
                if iou>=.5:
                    targets[id][rid]+=1
            rid,iou=scores[row]
            if iou>=.5:
                accepted[q,t].add(rid)
    n=len(scores)
    a=[(v[1],v[0]==row[1]) for row,v in scores.items()]
    receipt=dict(unique_template_rows=n,match50=sum(iou>=.5 for iou,_ in a),
                 match75=sum(iou>=.75 for iou,_ in a),match95=sum(iou>=.95 for iou,_ in a),
                 same_id_match50=sum(iou>=.5 and same for iou,same in a),
                 stable_match50=sum(max(h.values()) for h in targets.values()),
                 template_ids_with_alignment=len(targets))
    return receipt,accepted


def motion_result(lag,threshold,groups,obs,keys,affinity,raw,ground,queries,margins,accepted):
    all_values=np.full((len(obs),2),np.nan)
    kinds=np.zeros(len(obs),int)
    for i,id in keys.items():
        if affinity[i]<threshold:
            continue
        t=int(obs[i,0])
        kinds[i]=raw[t][id]['type']
        if (s:=speed(raw,t,id,lag)) is not None:
            all_values[i]=s
    estimates=defaultdict(list)
    pos=defaultdict(dict)
    counts=defaultdict(Counter)
    for q,(intent,c) in enumerate(queries):
        if c not in (1,2) or intent not in ('moving','still'):
            continue
        key=f'{intent}/{c}'
        sign=1 if intent=='moving' else -1
        gt=ground[q]
        agreeing=np.flatnonzero(gt&(kinds==c))
        agree=np.zeros(len(obs),bool)
        for i in agreeing:
            agree[i]=keys[i] in accepted[q,int(obs[i,0])]
        good=np.isfinite(all_values).all(1)&(kinds==c)&(~gt|agree)
        counts[key].update(queries=1,gt_rows=int(gt.sum()),matched_raw_gt_rows=int(agree.sum()),
                           supported_gt_rows=int((gt&good).sum()))
        for i in np.flatnonzero(gt&good):
            pos[key][int(obs[i,0]),keys[i]]=float(all_values[i,0])
        for cols in groups.values():
            row=np.asarray(cols)[good[cols]]
            y=gt[row]
            if not y.any() or y.all():
                continue
            estimates[key].append([auc(y,sign*all_values[row,0]),auc(y,sign*all_values[row,1]),
                                    *[auc(y,m[q,row]) for m in margins.values()]])
    aucs={key:dict(lists=len(a),mean=dict(zip(('world','camera',*margins),np.mean(a,axis=0).tolist(),strict=True)))
          for key,a in estimates.items()}
    return dict(candidates_with_speed=int(np.isfinite(all_values[:,0]).sum()),counts=counts,
                physical={k:table_speeds(x) for k,x in pos.items()},auc=aucs)

def load_margin_bank():
    manifest=ROOT/'results/multidomain_generality/margin_paths.json'
    items={}
    for r in read(manifest)['files']:
        if r['target']!=TARGET or r['model'] not in ('Dance-best','LaMOT-best') or r['coverage']!='complete':
            continue
        f=Path(relocate(r['path']))
        assert sha(f)==r['sha256']
        items[r['model']]=dict(path=str(f),sha256=r['sha256'])
    assert len(items)==2
    return items


def evaluate():
    start=perf_counter()
    check()
    assert len(read(REFERENCE)['units'])==148 and not read(REFERENCE)['GT_open_attempts']
    inventory={}
    for f in (OUT/'assets').glob('*.zip'):
        inventory[f.name]=dict(source=ASSET_HOST+f.name,bytes=f.stat().st_size,sha256=sha(f),
                               time=datetime.fromtimestamp(f.stat().st_mtime,timezone.utc).isoformat())
    margin_manifest=load_margin_bank()
    md=gaze.metadata(TARGET)
    report={}
    for v in sorted(md['videos']):
        local=gaze.subset_metadata(TARGET,v)
        raw,oxts_frames=labels(v)
        bank=local['videos'][v]
        obs=np.asarray(bank['observations'])
        assert int(obs[-1,0])<oxts_frames
        queries=[road.query_group(e['query_text']) for e in local['episodes']]
        al,accepted=alignment(local,raw,v)
        ground=truth(local,TARGET,v)
        coords=np.asarray([x.split(',')[2:6] for x in bank['lines']],float)
        coords[:,2:]+=coords[:,:2]
        groups=gaze.by_frame(obs)
        keys={}
        affinity=np.zeros(len(obs))
        for t,j in groups.items():
            candidates=raw[t]
            if candidates:
                ij=sorted(candidates)
                boxes=np.array([candidates[id]['box'] for id in ij])
                a,b=match(coords[j],boxes)
                selected=np.asarray(j)[a]
                affinity[selected]=box_iou(coords[j],boxes)[a,b]
                for i,index in zip(selected,b,strict=True):
                    keys[int(i)]=int(ij[index])
        reference=[e for e in md['episodes'] if e['video_id']==v]
        margins={}
        for model,r in margin_manifest.items():
            a=np.load(r['path'],mmap_mode='r')
            margins[model]=np.stack([a[e['start']:e['stop']] for e in reference])
        rows={str(lag):{str(t):motion_result(lag,t,groups,obs,keys,affinity,raw,ground,
                                           queries,margins,accepted) for t in (.5,.75)}
              for lag in LAGS}
        report[v]=dict(alignment=al,candidates=len(obs),candidates_match3d=len(keys),oxts_frames=oxts_frames,results=rows)
        print(v,'align',al,'labels',len(keys),'of',len(obs),flush=True)
    write(OUT/'RESULT.json',dict(videos=report,assets=inventory,source_margins=margin_manifest,
           predictions=pin(REFERENCE),protocol=pin(OUT/'PROTOCOL.md'),amendment=pin(OUT/'ALIGNMENT.md'),scope='ORACLE_OFFLINE_ONLY',
           gpu=0,teacher=0,seconds=perf_counter()-start))


if __name__=='__main__':
    evaluate()
