"""Causal paired object/query probes with an identical-coordinate mean-color control."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.stats import rankdata
import yaml

from scripts.a800_face_object_stream import OUT as PREVIOUS, PAIRS, metadata, margin_bank, official_labels, journal
from scripts.a800_face_four_state import teacher, configure_worker, EXPECTED_WEIGHT_SHA, generation_guard, read, file_sha, atomic_json, PUBLIC

OUT=PREVIOUS.parent/'face_grounded_reply_20261201'


def plan():
    guard=generation_guard()
    seal=read(PREVIOUS/'before_GT.json')
    result=[];skipped=[]
    for path,hash_value in sorted(seal['files'].items()):
        assert file_sha(Path(path))==hash_value
        unit=read(Path(path));pair,v=unit['pair'],unit['video']
        model,target=PAIRS[pair]
        actions,source=journal(pair,v)
        assert source==unit['source_sha']
        md=metadata(target);bank=md['videos'][v]
        obs=np.asarray(bank['observations'])
        qs={e['expression_id']:e['start'] for e in md['episodes'] if e['video_id']==v}
        found=False
        for number,(pred,event) in enumerate(zip(unit['rows'],actions,strict=True)):
            if not pred['fresh_cross']:continue
            f,q,t=pred['frame'],pred['query'],pred['track']
            selected=np.flatnonzero(obs[:,0]==f)
            if len(selected)<2:continue
            previous=[a for a in actions[:number] if a['frame_id']<f and a['track_id']==t and a['query_id']!=q]
            prior=sorted(previous,key=lambda a:(-a['frame_id'],a['query_id']))[0]
            other=selected[obs[selected,1]!=t]
            candidate=other[np.lexsort((obs[other,1],-margin_bank(target,model)[qs[q]+other]))[0]]
            own=selected[obs[selected,1]==t].item()
            indices=[own,candidate]
            lines=[bank['lines'][i].split(',') for i in indices]
            assert lines[0][0]==lines[1][0]
            ext='.jpg' if target=='SportsMOT' else '.png'
            image=Path(bank['image_root'])/(f'{f:06}'+ext)
            result.append(dict(pair=pair,video=v,target=target,frame=int(f),official_frame=int(float(lines[0][0])),
                query=[q,prior['query_id']],text=[event['query_text'],prior['query_text']],last_frame=prior['frame_id'],
                ids=obs[indices,1].tolist(),boxes=[list(map(float,l[2:6])) for l in lines],
                image=str(image),image_sha=file_sha(image),journal=source))
            found=True
            break
        if not found:skipped.append(path)
    assert not guard and len(result)+len(skipped)==148
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/'schedule.json',dict(rows=result,skipped=skipped,prior_seal=file_sha(PREVIOUS/'before_GT.json')))
    atomic_json(OUT/'schedule_sha.json',dict(sha=file_sha(OUT/'schedule.json'),GT_open_attempts=0))
    print('scheduled',len(result),'ineligible',len(skipped),flush=True)


def run():
    configure_worker()
    guard=generation_guard()
    sch=OUT/'schedule.json'
    assert file_sha(sch)==read(OUT/'schedule_sha.json')['sha']
    model=teacher('observer',OUT)
    form=yaml.safe_load(Path('configs/teacher/prompts_v1.yaml').read_text())['official_single']
    files={str(sch):file_sha(sch),str(OUT/'schedule_sha.json'):file_sha(OUT/'schedule_sha.json')}
    start=time.perf_counter();total=0;peak=0
    for index,r in enumerate(read(sch)['rows']):
        image=Path(r['image'])
        assert file_sha(image)==r['image_sha'] and r['last_frame']<r['frame']
        with Image.open(image) as im:im=im.convert('RGB')
        rgbs=[];centers=[]
        for box in r['boxes']:
            x,y,w,h=box
            patch=model.backend.upstream['crop_with_margin'](im,box,.2,None,8).resize((320,320))
            avg=tuple(int(x) for x in np.rint(np.asarray(patch).mean(axis=(0,1))))
            rgbs.append([patch,Image.new('RGB',patch.size,avg)])
            centers.append(f'{(x+.5*w)/im.width:.3f} {(y+.5*h)/im.height:.3f}')
        for j,sentence in enumerate(r['text']):
            prompts=[form.format(coord=c,sentence=sentence) for c in centers for _ in range(2)]
            images=[z for group in rgbs for z in group]
            keys=[sha256(im.tobytes()).hexdigest() for im in images]
            hashes=[sha256(p.encode()).hexdigest() for p in prompts]
            path=OUT/'answers'/f'{index:03}_{j}.json';path.parent.mkdir(exist_ok=True)
            if not path.exists():
                data=model.backend.forward([[z] for z in images],prompts)
                atomic_json(path,dict(images=keys,prompts=hashes,p=[x['yes_probability'] for x in data],
                    logits=[[x['yes_logit'],x['no_logit']] for x in data],seconds=data[0]['batch_forward_seconds'],
                    peak_bytes=data[0]['allocated_peak_bytes'],visual=[x['visual_tokens'] for x in data],
                    weight=model.backend.weight_sha,frame=r['frame'],tracks=r['ids']))
            d=read(path)
            assert d['images']==keys and d['prompts']==hashes and d['weight']==EXPECTED_WEIGHT_SHA and d['visual']==[100]*4
            files[str(path)]=file_sha(path);total+=d['seconds'];peak=max(peak,d['peak_bytes'])
    frozen=model.backend.seal_frozen()
    model.close()
    assert not guard and frozen['frozen_parameters_unchanged']
    atomic_json(OUT/'before_GT.json',dict(files=files,GT_open_attempts=0,seconds=time.perf_counter()-start,forward_seconds=total,
                peak_bytes=peak,frozen=frozen,logical_questions=(len(files)-2)*4))


def roc_auc_score(label,score):
    yes=label.astype(bool);n=yes.sum()
    return (rankdata(score)[yes].sum()-n*(n+1)/2)/(n*(len(yes)-n))


def evaluate():
    seal=read(OUT/'before_GT.json')
    for path,h in seal['files'].items():assert file_sha(Path(path))==h
    totals=defaultdict(Counter);conf=defaultdict(list)
    for i,r in enumerate(read(OUT/'schedule.json')['rows']):
        req=[(r['frame'],q,t) for q in r['query'] for t in r['ids']]
        labels=official_labels(r['target'],r['video'],req)
        assert all(offset==r['official_frame']-r['frame'] for _,_,offset in labels)
        for j,q in enumerate(r['query']):
            data=read(OUT/'answers'/f'{i:03}_{j}.json')
            logits=np.array(data['logits'])
            logits=(logits[:,0]-logits[:,1]).reshape(2,2)
            raw,null=logits.T
            gt=np.array([y for y,_,_ in labels[2*j:2*j+2]])
            for k in range(2):
                conf[r['pair']].append([int((raw[k]>0)==gt[k]), abs(raw[k]), np.sign(raw[k])*(raw[k]-null[k])])
            for name,l in [('RAW',raw),('MEAN',null),('DIFFERENCE',raw-null)]:
                c=totals[r['pair'],name]
                pred=l>0;err=(expit(l)-gt)**2
                c.update(n=2,correct=int(sum(pred==gt)),gt_positive=int(gt.sum()),sse=float(err.sum()),
                         fixed=int(sum((pred==gt)&((raw>0)!=gt))),harmed=int(sum((pred!=gt)&((raw>0)==gt))))
                if len(set(gt))==2:
                    dif=(l[0]-l[1])*(gt[0]-gt[1]);c.update(pairs=1,rank_correct=float(dif>0)+.5*float(dif==0))
    results={}
    for (p,m),c in totals.items():
        results[p+'/'+m]=dict(**c,acc=c['correct']/c['n'],brier=c['sse']/c['n'],
                               rank=c['rank_correct']/c['pairs'] if c['pairs'] else None)
    ranks={}
    for p,rows in conf.items():
        a=np.asarray(rows)
        ranks[p]=[roc_auc_score(a[:,0],a[:,k]) if len(set(a[:,0]))==2 else None for k in (1,2)]
    atomic_json(PUBLIC/'face_grounded_reply_20261201.json',dict(results=results,correctness_auc=ranks,cost={k:seal[k] for k in
        ('logical_questions','seconds','forward_seconds','peak_bytes','GT_open_attempts','frozen')},root=str(OUT),
        seal=file_sha(OUT/'before_GT.json'),units=len(read(OUT/'schedule.json')['rows'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('plan','run','evaluate'))
    {'plan':plan,'run':run,'evaluate':evaluate}[parser.parse_args().stage]()

