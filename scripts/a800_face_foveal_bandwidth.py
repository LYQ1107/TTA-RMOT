"""Independent high/low-resolution tests of the last visual field in a paid gaze."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import groupby
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.query_allocation import uniform
from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealTeacher, EXPECTED_WEIGHT_SHA
from scripts.a800_face_query_allocation import EDGE,INPUT,PAIRS,cases,read,file_sha,atomic_json,generation_guard,subset_metadata,admit,configure_worker
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table

OUT = INPUT.parent/'face_foveal_bandwidth_20261201'
REPO = Path(__file__).resolve().parents[1]
MODES = ('RAW','LOW','DETAIL','CONTRAST','HALF','FEEDBACK')


def fields(images):
    coarse = images[-1].resize((4,4),Image.Resampling.BOX).resize(images[-1].size,Image.Resampling.BILINEAR)
    return [*images[:-1],coarse]


def contract():
    im = Image.fromarray(np.arange(128*128*3,dtype=np.uint8).reshape(128,128,3))
    changed = fields([im,im])
    assert changed[0] is im and changed[-1].size==im.size and changed[-1].tobytes()!=im.tobytes()
    for x in (0.,1.,-5.):
        assert expit(2*x-x)==expit(x) and expit(x-x)==.5


def verify(d):
    r = read(d/'sealed.json')
    assert r['gt']==0 and r['weight']==EXPECTED_WEIGHT_SHA
    for path,sha in r['files'].items():
        assert file_sha(d/path)==sha
    return r


def unit(c,teacher,guard):
    p,v,tgt = c['pair'],c['evaluated_video'],c['target']
    dest = OUT/p/v
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'sealed.json').exists():
        verify(dest)
        return
    src = EDGE/'RSI'/p/v
    seal = read(src/'sealed.json')
    assert seal['GT_open_attempts']==0 and file_sha(src/'actions.json')==seal['files']['actions.json']
    actions = read(src/'actions.json')
    md = subset_metadata(tgt,v)
    bank = md['videos'][v]
    observations = np.asarray(bank['observations'],int)
    nums = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    frames = defaultdict(set)
    for frame,tr in observations:
        frames[int(frame)].add(int(tr))
    answered = set()
    pending = {}
    numerator,denominator = .5,1.
    rows,feedback,files = [],[],[]
    last = None
    for f,g in groupby(actions,key=lambda r:r['frame_id']):
        batch = list(g)
        if last is not None:
            for key in list(pending):
                if any(key[1] not in frames[t] for t in range(last+1,f+1)):
                    pending.pop(key)
        last = f
        matches = [r for r in batch if (r['query_id'],r['track_id']) in pending]
        chosen = next((r for r in batch if (r['query_id'],r['track_id']) not in answered and
                       uniform(f"{p}/{v}/{f}/{r['query_id']}/{r['track_id']}/frequency")<.25),None)
        if chosen and len(rows)<8:
            q,tr = chosen['query_id'],chosen['track_id']
            key = (q,tr)
            answered.add(key)
            path = dest/(str(f)+'.json')
            w = float(np.clip(numerator/denominator,0,1))
            if path.exists():
                entry = read(path)
                assert (entry['key'],entry['weight_before'])==(chosen['key'],w)
            else:
                history = [dict(frame_id=int(obs[0]),track_id=int(obs[1]),bbox_xywh=list(map(float,line.split(',')[2:6])))
                           for obs,line in zip(observations,bank['lines']) if obs[0]<=f]
                spec = dict(target=tgt,video_id=v,image_root=bank['image_root'],observations=history,image_offset=0,
                            extension='.jpg' if tgt=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[tgt])
                teacher.set_videos([spec])
                cache_key,images,prompt,info = teacher.prepare(chosen)
                assert cache_key==chosen['key'] and max(info['clip']['causal_frames'])<=f
                low = fields(images)
                physical = teacher.backend.forward([images,low],[prompt,prompt])
                assert all(a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for a in physical)
                assert physical[0]['visual_tokens']==physical[1]['visual_tokens']
                margins = [float(a['yes_logit']-a['no_logit']) for a in physical]
                real,blur = margins
                vals = expit([real,blur,real-blur,2*real-blur])
                raw,_,_,alt = vals
                scores = dict(zip(MODES,[*map(float,vals),float((raw+alt)/2),float(raw+w*(alt-raw))],strict=True))
                entry = dict(frame=f,q=nums[q],expression=q,track=tr,key=cache_key,weight_before=w,scores=scores,
                             history=info['clip']['causal_frames'],route=info['clip']['route'],prior_paid=chosen['probability'],
                             logits=[[float(a['yes_logit']),float(a['no_logit'])] for a in physical],tokens=physical[0]['visual_tokens'],
                             forward_s=physical[0]['batch_forward_seconds'],peak=physical[0]['allocated_peak_bytes'],
                             pixels=[[hashlib.sha256(im.tobytes()).hexdigest() for im in group] for group in (images,low)])
                assert entry['pixels'][0][:-1]==entry['pixels'][1][:-1]
                atomic_json(path,entry)
            rows.append(entry)
            files.append(path)
            pending[key] = entry
        for ans in matches:
            old = pending.pop((ans['query_id'],ans['track_id']))
            assert old['frame']<f
            raw,contrast = [old['scores'][name] for name in ('RAW','CONTRAST')]
            delta = contrast-raw
            numerator += delta*(ans['probability']-raw)
            denominator += delta*delta
            feedback.append(dict(at=f,source_frame=old['frame'],q=old['q'],track=old['track'],answer=ans['probability']))
    assert not guard
    atomic_json(dest/'feedback.json',feedback)
    atomic_json(dest/'sealed.json',dict(weight=EXPECTED_WEIGHT_SHA,gt=len(guard),source=file_sha(src/'sealed.json'),paid=len(actions),
                n=len(rows),last_probe=max((r['frame'] for r in rows),default=None),last_paid=last,feedback=len(feedback),
                files={path.name:file_sha(path) for path in [*files,dest/'feedback.json']}))


def collect(mode):
    contract()
    data = cases()
    if mode=='smoke':
        data = [next(c for c in data if c['pair']==p) for p in ('C1','C2','C3')]
    cards,snapshot = admit()
    assert cards
    cards = cards[:2 if mode=='smoke' else 4]
    log = OUT/'logs'
    log.mkdir(parents=True,exist_ok=True)
    manifest = log/(mode+'.json')
    plan = {g:data[j::len(cards)] for j,g in enumerate(cards)}
    atomic_json(manifest,dict(snapshot=snapshot,plan=plan,cap=.16))
    def work(g):
        with (log/(mode+'_'+g+'.log')).open('a') as fp:
            subprocess.run([sys.executable,'-m','scripts.a800_face_foveal_bandwidth','worker',g,str(manifest)],
                stdout=fp,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(work,[g for g in cards if plan[g]]))
    units = {}
    for c in data:
        d = OUT/c['pair']/c['evaluated_video']
        verify(d)
        units[str(d)] = file_sha(d/'sealed.json')
    atomic_json(OUT/(mode+'_before_GT.json'),dict(units=units))


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='worker':
        configure_worker()
        guard = generation_guard()
        g = sys.argv[2]
        t = PeripheralFovealTeacher(REPO,[],OUT/'logs'/('worker'+g+'.sqlite'),pf_mode='FACE_V6')
        for c in read(Path(sys.argv[3]))['plan'][g]:
            unit(c,t,guard)
        t.close()
    elif mode=='contract':
        contract()
    else:
        collect(mode)
