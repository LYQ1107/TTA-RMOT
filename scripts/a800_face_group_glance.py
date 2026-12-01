"""Test whether one frozen visual measurement detects any member of a small set."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from flex_uda.a100.mechanism import margin_bank, metadata
from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealTeacher, EXPECTED_WEIGHT_SHA
from scripts.a800_face_conditional_transfer import (PAIRS, V6, PUBLIC, atomic_json, file_sha, read,
    generation_guard, configure_worker, subset_metadata)
from scripts.a800_face_identity_witness import source
from scripts.a800_face_stay_switch_trial import sample

OUT=V6.parent/'face_group_glance_20261201'
RUNS=('GROUP','ROTATED','A','B','C')
COLORS=('red','lime','cyan')
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)
REPO=Path(__file__).resolve().parents[1]


def cases():
    rows=[]
    for c in sample():
        pair,video=c['pair'],c['evaluated_video']
        if pair not in ('C1','C2','C4'):continue
        target=c['target']
        md=metadata(target)
        bank=md['videos'][video]
        obs=np.array(bank['observations'])
        episodes={e['expression_id']:e for e in md['episodes'] if e['video_id']==video}
        scores=margin_bank(target,PAIRS[pair][0])
        path=source(c)
        seal=read(path/'sealed.json')
        assert file_sha(path/'answers.jsonl')==seal['answers_sha'] and seal['GT_open_attempts']==0
        slots={}
        for line in (path/'answers.jsonl').read_text().splitlines():
            a=json.loads(line)
            slots.setdefault(a['frame_id'],a)
        used=set()
        for t,a in sorted(slots.items()):
            q=a['query_id']
            idx=np.flatnonzero(obs[:,0]==t)
            if len(idx)<3 or q in used:continue
            a_i,=idx[obs[idx,1]==a['track_id']]
            source_value=scores[episodes[q]['start']+a_i]
            b_i=min((int(i) for i in idx if i!=a_i),key=lambda i:(abs(float(scores[episodes[q]['start']+i])-float(source_value)),int(obs[i,1])))
            c_i=min((int(i) for i in idx if i not in (a_i,b_i)),key=lambda i:hashlib.sha256(
                f'{video}:{t}:{obs[i,1]}'.encode()).digest())
            ii=[a_i,b_i,c_i]
            img=Path(bank['image_root'])/(f'{t:06d}.jpg' if target=='SportsMOT' else f'{t:06d}.png')
            rows.append(dict(pair=pair,video=video,target=target,frame=t,q=q,text=a['query_text'],
                ids=obs[ii,1].tolist(),boxes=[[float(v) for v in bank['lines'][i].split(',')[2:6]] for i in ii],
                image=str(img),image_sha=file_sha(img),original_key=a['key']))
            used.add(q)
            if len(used)==6:break
    return rows


def render(image,boxes,rotated):
    im=image.copy()
    dr=ImageDraw.Draw(im)
    crops=[]
    for i,(x,y,w,h) in enumerate(boxes):
        color=COLORS[i]
        dr.rectangle((x,y,x+w,y+h),outline=color,width=max(3,image.width//170))
        dr.text((x,y),'ABC'[i],font=FONT,fill='white',stroke_width=2,stroke_fill='black')
        xy=(max(0,int(x-.1*w)),max(0,int(y-.1*h)),min(image.width,int(np.ceil(x+1.1*w))),
            min(image.height,int(np.ceil(y+1.1*h))))
        crops.append(ImageOps.contain(image.crop(xy),(218,198)))
    canvas=Image.new('RGB',(672,448),'#202020')
    top=ImageOps.contain(im,(672,224))
    canvas.paste(top,((672-top.width)//2,(224-top.height)//2))
    pen=ImageDraw.Draw(canvas)
    order=list(range(len(crops)))
    for col,i in enumerate(order[1:]+order[:1] if rotated else order):
        left=224*col
        crop=crops[i]
        canvas.paste(crop,(left+(224-crop.width)//2,247+(198-crop.height)//2))
        pen.rectangle((left+1,225,left+222,446),outline=COLORS[i],width=2)
        pen.text((left+5,225),'ABC'[i],font=FONT,fill=COLORS[i])
    return canvas


def prompt(text,arm):
    intro='Top shows the current scene with subjects A, B, C marked. Bottom shows the same labeled subjects up close. '
    task=('Does at least one of the three marked subjects match the description?' if arm in RUNS[:2]
        else f'Does marked subject {arm} match the description? Judge that subject independently of the other two.')
    return f'{intro}Description: "{text}". {task} Answer Yes or No.'


def gen():
    configure_worker()
    guard=generation_guard()
    OUT.mkdir(exist_ok=True,parents=True)
    items=cases()
    atomic_json(OUT/'inputs.json',items)
    teacher=PeripheralFovealTeacher(REPO,[],OUT/'teacher.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    renderings=[]
    for a in items:
        assert file_sha(Path(a['image']))==a['image_sha']
        with Image.open(a['image']) as img:
            original=img.convert('RGB')
        renderings.append([render(original,a['boxes'],swap) for swap in (False,True)])
    outputs={}
    costs={}
    for arm in RUNS:
        out=[]
        sec=0.
        for start in range(0,len(items),4):
            group=items[start:start+4]
            imgs=[renderings[start+i][int(arm=='ROTATED')] for i in range(len(group))]
            prompts=[prompt(a['text'],arm) for a in group]
            preds=teacher.backend.forward([[im] for im in imgs],prompts)
            sec+=preds[0]['batch_forward_seconds']
            for im,pr,t in zip(imgs,prompts,preds):
                assert t['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
                out.append(dict(y=t['yes_probability'],yes=t['yes_logit'],no=t['no_logit'],
                    top1=t['top1_is_yes_no'],visual_tokens=t['visual_tokens'],input_tokens=t['input_tokens'],
                    rendered_sha=hashlib.sha256(im.tobytes()).hexdigest(),prompt=pr))
        outputs[arm]=out
        costs[arm]=sec
    teacher.close()
    assert not guard
    atomic_json(OUT/'answers.json',outputs)
    atomic_json(OUT/'sealed.json',dict(files={f:file_sha(OUT/f) for f in ('inputs.json','answers.json')},
        sha=EXPECTED_WEIGHT_SHA,cache_hits=0,gt=len(guard),forward=costs,actual_calls=sum(map(len,outputs.values()))))
    print('sealed',len(items),'groups',flush=True)


def measure(p,g):
    p=np.array(p)
    g=np.array(g,bool)
    tp=int(((p>=.5)&g).sum());fp=int(((p>=.5)&~g).sum())
    sens=tp/int(g.sum()) if g.any() else None
    spec=1-fp/int((~g).sum()) if (~g).any() else None
    return dict(TP=tp,FP=fp,TN=int((~g).sum())-fp,FN=int(g.sum())-tp,sensitivity=sens,specificity=spec,
        BA=(sens+spec)/2 if sens is not None and spec is not None else None,Brier=float(np.mean((p-g)**2)))


def offline():
    from scripts.a800_face_stay_switch_analysis import labels
    s=read(OUT/'sealed.json')
    assert s['gt']==0 and all(file_sha(OUT/k)==sha for k,sha in s['files'].items())
    items=read(OUT/'inputs.json')
    data=read(OUT/'answers.json')
    for arm in ('A','B','C'):
        assert [r['rendered_sha'] for r in data[arm]]==[r['rendered_sha'] for r in data['GROUP']]
    samples=defaultdict(list)
    truth={}
    for i,a in enumerate(items):
        vid=a['video']; target=a['target']
        if (target,vid) not in truth:
            md=subset_metadata(target,vid)
            obs,g=labels(md,target,vid)
            truth[target,vid]=({tuple(x):j for j,x in enumerate(obs)},g,{e['expression_id']:j for j,e in enumerate(md['episodes'])})
        addr,g,qi=truth[target,vid]
        hits=[bool(g[qi[a['q']],addr[a['frame'],track]]) for track in a['ids']]
        samples[a['pair']].append(dict(video=vid,frame=a['frame'],q=a['q'],hits=hits,
            scores={k:float(data[k][i]['y']) for k in RUNS}))
    summary={}
    for pair,rows in samples.items():
        y=[any(r['hits']) for r in rows]
        sc=np.array([[r['scores'][k] for k in RUNS] for r in rows])
        individual=sc[:,2:]>=.5
        passed=sc[:,0]>=.5
        g=np.asarray([r['hits'] for r in rows],bool)
        kept=passed[:,None]&individual
        cascade=dict(questions=len(y)+3*int(passed.sum()),three_single_questions=3*len(y),
            skipped_groups=int((~passed).sum()),matched_people_in_skipped_groups=int(g[~passed].sum()),
            lost_individual_TP=int((g&individual&~kept).sum()),
            removed_individual_FP=int((~g&individual&~kept).sum()))
        off_anchor=g.any(1)&~g[:,0]
        diagnostic=dict(positive_groups_with_negative_anchor=int(off_anchor.sum()),
            group_yes_on_off_anchor=int((passed&off_anchor).sum()),
            anchor_yes_on_off_anchor=int(((sc[:,2]>=.5)&off_anchor).sum()),
            group_anchor_different=int((passed!=(sc[:,2]>=.5)).sum()))
        summary[pair]=dict(anchor_check=diagnostic,cascade=cascade,groups=len(y),by_true_count=np.bincount([sum(r['hits']) for r in rows],minlength=4).tolist(),
            GROUP=measure(sc[:,0],y),ROTATED=measure(sc[:,1],y),FIRST_ONLY=measure(sc[:,2],y),
            THREE_SINGLE_MAX=measure(sc[:,2:].max(1),y),INDIVIDUAL=measure(sc[:,2:].ravel(),
                [g for r in rows for g in r['hits']]),rotation_flips=int(((sc[:,0]>=.5)!=(sc[:,1]>=.5)).sum()))
    dest=PUBLIC/'face_group_glance_20261201.json'
    atomic_json(dest,dict(summary=summary,details=samples,cost=s['forward'],calls=s['actual_calls'],
        visuals={k:sum(r['visual_tokens'] for r in ds) for k,ds in data.items()},
        master_sha=file_sha(OUT/'sealed.json'),root=str(OUT),GT_open_attempts=s['gt']))
    print(json.dumps(summary))


if __name__=='__main__':{'gen':gen,'offline':offline}[sys.argv[1]]()

