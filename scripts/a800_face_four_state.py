"""Measure and seal original and swapped four-way answers on real tracked candidates."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import time
import numpy as np
from PIL import Image,ImageDraw
import torch
from flex_uda.active.four_state import panel,question,probabilities,marginals,restore,contract
from flex_uda.teacher.structure_prompts import choice_forward
from scripts.a800_face_attribute_probe import inputs,digest,configure_worker,generation_guard,EXPECTED_WEIGHT_SHA,REPO,PeripheralFovealTeacher,read,file_sha,atomic_json,PUBLIC
from scripts.a800_face_two_question import OUT as PREV
OUT=PREV.parent/'face_four_state_20261201'


def load_plan():
    f=PREV/'decisions.json';m=read(PREV/'before_GT.json')
    assert file_sha(f)==m['files'][str(f)] and m['eligible']==6547
    frames,bank=inputs();groups=defaultdict(list)
    for r in read(f):groups[r['frame']].append(r)
    return frames,bank,groups


def forecast(teacher,imgs,qs):
    ans,sec=choice_forward(teacher.backend,imgs,qs)
    return [dict(logits=a['option_logits'],p=probabilities(a['option_logits']).tolist(),
                 visual=c['visual_tokens'],language=c['language_tokens'],token_ids=a['option_token_ids'][:4],raw_top=c['top_token_id'])
            for a,c in zip(ans,teacher.backend.capture,strict=True)],sec


def teacher(name, output=OUT):
    output.mkdir(parents=True,exist_ok=True)
    t=PeripheralFovealTeacher(REPO,[],output/(name+'.sqlite'),pf_mode='FACE_V6')
    assert t.backend.weight_sha==EXPECTED_WEIGHT_SHA
    return t


def synthetic(output=OUT, make_question=question, decode=lambda p:p, render=panel):
    contract();configure_worker();guard=generation_guard();t=teacher('smoke',output)
    imgs=[];qs=[]
    for a,b in [('blue','blue'),('red','blue'),('blue','red'),('red','red')]:
        im=Image.new('RGB',(320,160),'gray');draw=ImageDraw.Draw(im)
        boxes=[(20,30,90,90),(190,30,90,90)]
        for (x,y,w,h),color in zip(boxes,[a,b]):draw.rectangle((x,y,x+w,y+h),fill=color)
        imgs.append(render(im,boxes,[Image.new('RGB',(320,320),c) for c in (a,b)]));qs.append(make_question('a red square'))
    rows,sec=forecast(t,imgs,qs);t.close()
    assert not guard and all(np.isclose(sum(r['p']),1.) for r in rows)
    atomic_json(output/'smoke.json',dict(rows=rows,truth=list(range(4)),pred=[int(np.argmax(decode(r['p']))) for r in rows],seconds=sec,GT_open_attempts=0))


def frame_run(i,f,bank,items,t,*,output=OUT,make_question=question,render=panel):
    image=Path(f['image']);assert file_sha(image)==f['image_sha']
    with Image.open(image) as h:full=h.convert('RGB')
    queries={e['id']:e['text'] for e in f['queries']};ref=bank[f['queries'][0]['id']]
    crops={};pictures={};ordered={};tasks=[]
    for r in items:
        idx=r['selected'][0];assert len(idx)==2 and r['old'] is not None and all(j not in r['old'] for j in idx)
        keylist=[]
        for sel in (idx,idx[::-1]):
            key=(r['id'],*sel)
            if key not in ordered:ordered[key]=len(ordered)
            keylist.append(ordered[key])
        tasks.append(dict(id=r['id'],pair=r['pair'],old=r['old'],sel=idx,lookup=keylist))
    def make(a,b):
        if (a,b) not in pictures:
            for j in (a,b):
                if j not in crops:crops[j]=t.backend.upstream['crop_with_margin'](full,tuple(ref['boxes'][j]),.2,None,8).resize((320,320))
            pictures[a,b]=render(full,[ref['boxes'][a],ref['boxes'][b]],[crops[a],crops[b]])
        return pictures[a,b]
    keys=list(ordered);files={};answers=[];secs=0.
    for j in range(0,len(keys),4):
        batch=keys[j:j+4];qs=[make_question(queries[k]) for k,_,_ in batch]
        ims=[make(a,b) for _,a,b in batch]
        signature=[(k,f['track_ids'][a],f['track_ids'][b],digest(im.tobytes()),digest(q.encode())) for (k,a,b),im,q in zip(batch,ims,qs)]
        path=output/'batches'/str(i)/f'{j}.json'
        if not path.exists():
            rows,s=forecast(t,ims,qs);path.parent.mkdir(exist_ok=True,parents=True)
            atomic_json(path,dict(signature=signature,rows=rows,seconds=s,image=f['image_sha'],weight=EXPECTED_WEIGHT_SHA))
        data=read(path)
        assert data['signature']==[list(x) for x in signature] and data['image']==f['image_sha'] and data['weight']==EXPECTED_WEIGHT_SHA
        files[str(path)]=file_sha(path);answers.extend(data['rows']);secs+=data['seconds']
    dst=output/'frames'/f'{i}.json';dst.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(dst,dict(tasks=tasks,answers=answers,batches=files,seconds=secs,image=f['image_sha'],frame=i))


def worker(shard,n):
    configure_worker();guard=generation_guard();read(OUT/'smoke.json');frames,bank,groups=load_plan();t=teacher('worker'+str(shard))
    loads=np.zeros(n);jobs=[[] for _ in range(n)]
    for i in sorted(range(len(frames)),key=lambda i:-len(groups[i])):
        k=loads.argmin();jobs[k].append(i);loads[k]+=len(groups[i])+1
    start=time.time()
    for i in jobs[shard]:frame_run(i,frames[i],bank,groups[i],t)
    t.close();assert not guard
    atomic_json(OUT/f'worker_{shard}.json',dict(start=start,end=time.time(),peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))


def seal():
    guard=generation_guard();frames,bank,groups=load_plan();files={};results=[];cost=defaultdict(Counter)
    for i,f in enumerate(frames):
        path=OUT/'frames'/f'{i}.json';d=read(path);files[str(path)]=file_sha(path)
        assert d['image']==f['image_sha'] and d['frame']==i
        for b,h in d['batches'].items():
            assert file_sha(Path(b))==h
            files[b]=h
        rs=d['answers'];cost[f['target']].update(calls=len(rs),seconds=d['seconds'],visual=sum(r['visual'] for r in rs),language=sum(r['language'] for r in rs))
        for e in d['tasks']:
            a,b=e['lookup'];p=np.array(rs[a]['p']);rev=restore(rs[b]['p'])
            source=bank[e['id']]
            crop=[source['probabilities']['TEACHER_CROP'][j] for j in e['sel']]
            results.append(dict(**e,forward=p.tolist(),restored=rev.tolist(),crop=crop))
    for file in [OUT/'smoke.json',*OUT.glob('worker_*.json')]:files[str(file)]=file_sha(file)
    f=OUT/'decisions.json';atomic_json(f,results);files[str(f)]=file_sha(f)
    assert not guard and len(results)==6547
    atomic_json(OUT/'before_GT.json',dict(files=files,cost=cost,lists=len(results),source=file_sha(PREV/'before_GT.json'),GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('smoke','launch','worker','seal','eval'));ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int);a=ap.parse_args()
    if a.phase=='smoke':synthetic()
    elif a.phase=='launch':
        from scripts.a800_face_dual_question_launch import main
        main(OUT,'scripts.a800_face_four_state',max_cards=5)
    elif a.phase=='worker':worker(a.shard,a.workers)
    elif a.phase=='seal':seal()
    else:
        from scripts.a800_face_four_state_report import report
        report()

