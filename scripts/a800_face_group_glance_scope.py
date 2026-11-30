"""Hold the scene and expression fixed while changing the eligible pair."""
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts.a800_face_group_glance import (OUT as BASE, PUBLIC, REPO, COLORS, FONT, render, measure,
    PeripheralFovealTeacher, EXPECTED_WEIGHT_SHA, configure_worker, generation_guard, file_sha, read, atomic_json)

OUT=BASE.parent/'face_group_glance_scope_20261201'
PAIRS=('AB','AC','BC')


def board(im,boxes,letters):
    result=render(im,boxes,False)
    top=im.copy()
    d=ImageDraw.Draw(top)
    for i,(x,y,w,h) in enumerate(boxes):
        if 'ABC'[i] in letters:
            d.rectangle((x,y,x+w,y+h),outline=COLORS[i],width=max(3,im.width//170))
            d.text((x,y),'ABC'[i],font=FONT,fill='white',stroke_width=2,stroke_fill='black')
        else:
            result.paste('#202020',(224*i,224,224*(i+1),448))
    small=ImageOps.contain(top,(672,224))
    result.paste(small,((672-small.width)//2,(224-small.height)//2))
    return result


def generate():
    configure_worker()
    guard=generation_guard()
    base=read(BASE/'sealed.json')
    assert file_sha(BASE/'inputs.json')==base['files']['inputs.json'] and not base['gt']
    items=read(BASE/'inputs.json')
    OUT.mkdir(exist_ok=True,parents=True)
    teacher=PeripheralFovealTeacher(REPO,[],OUT/'teacher.sqlite',pf_mode='FACE_V6')
    results={}
    for pair in PAIRS:
        outputs=[]
        for i in range(0,len(items),4):
            images=[]
            prompts=[]
            for a in items[i:i+4]:
                assert file_sha(Path(a['image']))==a['image_sha']
                with Image.open(a['image']) as handle:
                    im=handle.convert('RGB')
                images.append(board(im,a['boxes'],pair))
                prompts.append(f'Top is the whole current scene. Two subjects are marked, and their close-ups are below. Description: "{a["text"]}". Does at least one of the two marked subjects with a close-up match the description? Answer Yes or No.')
            pred=teacher.backend.forward([[im] for im in images],prompts)
            for j,(r,im) in enumerate(zip(pred,images)):
                assert r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
                outputs.append(dict(y=r['yes_probability'],yes=r['yes_logit'],no=r['no_logit'],
                    visual_tokens=r['visual_tokens'],seconds=r['batch_forward_seconds'] if j==0 else 0.,
                    sha=hashlib.sha256(im.tobytes()).hexdigest(),prompt=prompts[j]))
        results[pair]=outputs
    teacher.close()
    assert not guard
    atomic_json(OUT/'answers.json',results)
    atomic_json(OUT/'sealed.json',dict(input_sha=file_sha(BASE/'inputs.json'),answers_sha=file_sha(OUT/'answers.json'),
        teacher=EXPECTED_WEIGHT_SHA,cache_hits=0,GT_open_attempts=len(guard),calls=sum(map(len,results.values()))))


def rank_summary(y,scores):
    positive=scores[y]
    negative=scores[~y]
    wins=positive[:,None]-negative[None,:]
    top=scores==scores.max()
    return dict(auc=float(np.mean((wins>0)+.5*(wins==0))),top_fraction=float(y[top].mean()))


def evaluate():
    data=read(OUT/'sealed.json')
    assert data['input_sha']==file_sha(BASE/'inputs.json') and data['answers_sha']==file_sha(OUT/'answers.json')
    a=read(OUT/'answers.json')
    old=read(PUBLIC/'face_group_glance_20261201.json')
    gt={(p,x['video'],x['frame'],x['q']):x['hits'] for p,ds in old['details'].items() for x in ds}
    old_rows={(p,x['video'],x['frame'],x['q']):x for p,ds in old['details'].items() for x in ds}
    entries={}
    for i,x in enumerate(read(BASE/'inputs.json')):
        hit=gt[x['pair'],x['video'],x['frame'],x['q']]
        entry=dict(video=x['video'],frame=x['frame'],query=x['q'],hits=hit,
            score=[a[p][i]['y'] for p in PAIRS],
            truth=[any(hit['ABC'.index(c)] for c in p) for p in PAIRS])
        prior=old_rows[x['pair'],x['video'],x['frame'],x['q']]['scores']
        if 0<sum(hit)<3:
            scores_by_id=-np.array(entry['score'])[::-1]
            gold=np.array(hit,bool)
            entry['rankings']=dict(exclusion=rank_summary(gold,scores_by_id),
                individual=rank_summary(gold,np.array([prior[s] for s in 'ABC'])))
        entries.setdefault(x['pair'],[]).append(entry)
    groups={}
    for k,records in entries.items():
        subsets={}
        for j,p in enumerate(PAIRS):
            subsets[p]=measure([r['score'][j] for r in records],[r['truth'][j] for r in records])
        single=[r for r in records if sum(r['hits'])==1]
        ds=[np.mean(np.array(r['score'])[r['truth']])-np.mean(np.array(r['score'])[~np.array(r['truth'])]) for r in single]
        rank={}
        for count in (1,2):
            mixed=[r['rankings'] for r in records if sum(r['hits'])==count]
            if mixed:
                rank[count]={mode:{metric:float(np.mean([m[mode][metric] for m in mixed]))
                    for metric in ('auc','top_fraction')} for mode in ('exclusion','individual')}
        groups[k]=dict(subsets=subsets,exploratory_id_rank=rank,one_true=len(single),exact=sum(
            np.array_equal(np.array(r['score'])>=.5,r['truth']) for r in single),any_bit_flip=sum(
            len(set(np.array(r['score'])>=.5))>1 for r in single),positive_minus_negative=ds,
            mean_positive_minus_negative=float(np.mean(ds)) if ds else None)
    atomic_json(PUBLIC/'face_group_glance_scope_20261201.json',dict(groups=groups,entries=entries,root=str(OUT),
        master_sha=file_sha(OUT/'sealed.json'),calls=data['calls'],GT_open_attempts=data['GT_open_attempts'],
        forward={k:sum(b['seconds'] for b in v) for k,v in a.items()},
        visual_tokens={k:sum(b['visual_tokens'] for b in v) for k,v in a.items()}))
    print(groups)


if __name__=='__main__':{'generate':generate,'evaluate':evaluate}[sys.argv[1]]()

