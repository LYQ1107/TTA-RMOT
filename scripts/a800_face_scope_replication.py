"""Replicate the scope-ranking diagnostic on independent videos at equal teacher cost."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image

from scripts.a800_face_conditional_transfer import cases as full_cases, margin_bank, metadata, PAIRS as DIRECTIONS, V6
from scripts.a800_face_group_glance_scope import (board, rank_summary, PAIRS, PUBLIC, REPO,
    configure_worker, generation_guard, atomic_json, read, file_sha, PeripheralFovealTeacher, EXPECTED_WEIGHT_SHA)
from scripts.a800_face_group_glance import measure
from scripts.a800_face_stay_switch_trial import sample
from scripts.a800_face_identity_witness import source

OUT=V6.parent/'face_scope_replication_20261201'
MODES=tuple(PAIRS)+tuple('FULL_'+s for s in 'ABC')+tuple('SINGLE_'+s for s in 'ABC')


def cohort():
    parent=lambda v:v.rsplit('_c',1)[0]
    prior={parent(x['evaluated_video']) for x in sample()}
    result=[]
    for pair,cap in [('C1',4),('C2',2),('C4',6)]:
        ds=defaultdict(list)
        for c in full_cases():
            v=c['evaluated_video']
            if c['pair']==pair and parent(v) not in prior:ds[parent(v)].append(c)
        keys=sorted(ds)
        assert len(keys)>=cap
        for j in np.linspace(0,len(keys)-1,cap).round().astype(int):
            result.append(min(ds[keys[j]],key=lambda c:c['evaluated_video']))
    assert len(result)==12
    return result


def inputs():
    items=[]
    for c in cohort():
        p,v,target=c['pair'],c['evaluated_video'],c['target']
        md=metadata(target);bank=md['videos'][v]
        obs=np.array(bank['observations'])
        ep={e['expression_id']:e for e in md['episodes'] if e['video_id']==v}
        margins=margin_bank(target,DIRECTIONS[p][0])
        src=source(c)
        seal=read(src/'sealed.json')
        assert not seal['GT_open_attempts'] and file_sha(src/'answers.jsonl')==seal['answers_sha']
        slots={}
        for row in (src/'answers.jsonl').read_text().splitlines():
            a=json.loads(row);slots.setdefault(a['frame_id'],a)
        used=set()
        for t,a in sorted(slots.items()):
            q=a['query_id']; ix=np.flatnonzero(obs[:,0]==t)
            if len(ix)<3 or q in used:continue
            order=ix[np.lexsort((obs[ix,1],-margins[ep[q]['start']+ix]))]
            ix=order[[0,len(order)//2,-1]]
            img=Path(bank['image_root'])/(f'{t:06d}.jpg' if target=='SportsMOT' else f'{t:06d}.png')
            items.append(dict(pair=p,video=v,target=target,frame=t,q=q,text=a['query_text'],ids=obs[ix,1].tolist(),
                boxes=[[float(num) for num in bank['lines'][i].split(',')[2:6]] for i in ix],
                image=str(img),image_sha=file_sha(img),margins=margins[ep[q]['start']+ix].tolist()))
            used.add(q)
            if len(used)==8:break
    return items


def generate():
    configure_worker()
    attempts=generation_guard()
    OUT.mkdir(exist_ok=True,parents=True)
    items=inputs()
    atomic_json(OUT/'inputs.json',items)
    teacher=PeripheralFovealTeacher(REPO,[],OUT/'teacher.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    hashes={}
    for mode in MODES:
        answers=[]
        for start in range(0,len(items),4):
            images=[];texts=[]
            for a in items[start:start+4]:
                assert file_sha(Path(a['image']))==a['image_sha']
                pair=mode in PAIRS
                labels=mode if pair else ('ABC' if mode.startswith('FULL') else mode[-1])
                with Image.open(a['image']) as f:images.append(board(f.convert('RGB'),a['boxes'],labels))
                texts.append(f'Top is the whole current scene. Two subjects are marked, and their close-ups are below. Description: "{a["text"]}". Does at least one of the two marked subjects with a close-up match the description? Answer Yes or No.' if pair else f'Top is the whole current scene. Close-ups of marked subjects are below. Description: "{a["text"]}". Does marked subject {mode[-1]} match the description? Judge that subject independently of the others. Answer Yes or No.' )
            results=teacher.backend.forward([[im] for im in images],texts)
            for j,(im,text,r) in enumerate(zip(images,texts,results)):
                assert r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
                answers.append(dict(y=r['yes_probability'],logits=[r['yes_logit'],r['no_logit']],token=r['visual_tokens'],
                    seconds=r['batch_forward_seconds'] if j==0 else 0.,prompt=text,render_sha=hashlib.sha256(im.tobytes()).hexdigest()))
        outfile=OUT/(mode+'.json');atomic_json(outfile,answers);hashes[outfile.name]=file_sha(outfile)
    teacher.close()
    hashes['inputs.json']=file_sha(OUT/'inputs.json')
    assert not attempts
    atomic_json(OUT/'sealed.json',dict(files=hashes,weight=EXPECTED_WEIGHT_SHA,GT_open_attempts=len(attempts),
        cache_hits=0,calls=len(items)*len(MODES)))
    print('sealed',len(items),flush=True)


def evaluate():
    from scripts.a800_face_stay_switch_analysis import labels, subset_metadata
    seal=read(OUT/'sealed.json')
    assert not seal['GT_open_attempts'] and all(file_sha(OUT/k)==v for k,v in seal['files'].items())
    items=read(OUT/'inputs.json');ans={m:read(OUT/(m+'.json')) for m in MODES}
    banks={};by=defaultdict(list)
    for i,x in enumerate(items):
        p,v=x['pair'],x['video']
        if v not in banks:
            md=subset_metadata(x['target'],v);obs,gt=labels(md,x['target'],v)
            banks[v]=({tuple(o):j for j,o in enumerate(obs)},gt,{e['expression_id']:j for j,e in enumerate(md['episodes'])})
        addr,g,qi=banks[v];hit=np.array([g[qi[x['q']],addr[x['frame'],tr]] for tr in x['ids']])
        scores={mode:np.array([ans[mode+'_'+s][i]['y'] for s in 'ABC']) for mode in ('FULL','SINGLE')}
        scores['EXCLUDE']=-np.array([ans[s][i]['y'] for s in ('BC','AC','AB')])
        scores['SOURCE']=np.array(x['margins'])
        ratings={n:rank_summary(hit,s) for n,s in scores.items()} if 0<hit.sum()<3 else {}
        by[p].append(dict(video=v,frame=x['frame'],q=x['q'],hit=hit.tolist(),scores={n:s.tolist() for n,s in scores.items()},ratings=ratings))
    summary={}
    for p,rows in by.items():
        result=dict(n=len(rows),videos=sorted({r['video'] for r in rows}),count=np.bincount([sum(r['hit']) for r in rows],minlength=4).tolist())
        result['ranking']={}
        for count in (1,2):
            mixed=[r for r in rows if sum(r['hit'])==count]
            if not mixed:continue
            vids=sorted({r['video'] for r in mixed})
            metrics={n:{k:float(np.mean([r['ratings'][n][k] for r in mixed])) for k in ('auc','top_fraction')} for n in mixed[0]['ratings']}
            rank=dict(groups=len(mixed),videos=vids,metrics=metrics)
            if p=='C4' and len(vids)>1:
                ix=np.array([vids.index(r['video']) for r in mixed])
                w=np.eye(len(vids))[np.random.RandomState(0).randint(len(vids),size=(2000,len(vids)))].sum(1)[:,ix]
                diff=np.array([r['ratings']['EXCLUDE']['auc']-r['ratings']['FULL']['auc'] for r in mixed])
                rank['exclude_minus_full_CI']=np.percentile((w@diff)/w.sum(1),[2.5,97.5]).tolist()
            result['ranking'][count]=rank
        result['individual']={k:measure([s for r in rows for s in r['scores'][k]],[h for r in rows for h in r['hit']]) for k in ('FULL','SINGLE')}
        summary[p]=result
    dest=PUBLIC/'face_scope_replication_20261201.json'
    atomic_json(dest,dict(summary=summary,details=by,root=str(OUT),seal=file_sha(OUT/'sealed.json'),calls=seal['calls'],
        GT_open_attempts=0,cost={k:sum(x['seconds'] for x in a) for k,a in ans.items()},
        visual_tokens={k:sum(x['token'] for x in a) for k,a in ans.items()}))
    print(dest)


if __name__=='__main__':{'generate':generate,'evaluate':evaluate}[sys.argv[1]]()

