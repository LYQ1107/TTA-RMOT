"""Collect, seal and independently evaluate physical attribute observations."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from flex_uda.active.attribute_fixation import canonical, contract, evidence, prompt, query_rules
from flex_uda.teacher.structure_prompts import choice_forward
from scripts.a800_face_token_attention import (OUT as INPUT, REPO, PUBLIC, EXPECTED_WEIGHT_SHA,
    PeripheralFovealTeacher, atomic_json, read, file_sha, configure_worker, generation_guard)
from scripts.a800_face_transfer_dense_probe import runtime
from scripts.a800_face_conditional_transfer import PAIRS

OUT=INPUT.parent/'face_attribute_fixation_20261201'
MODELS={'C1':'V2-best','C2':'Dance-best','C3':'V2-best','C4':'Dance-best','C5':'LaMOT-best','C6':'LaMOT-best'}
ORDERS=('forward','reverse','mean')


def inputs():
    src=INPUT/'inputs.json'
    assert file_sha(src)==read(INPUT/'input_seal.json')['inputs']
    frames=read(src)
    assert len(frames)==198
    return frames,{r['list_id']:r for r in runtime()}


def digest(b):
    return sha256(b).hexdigest()


def ask(teacher,images,field,reverse):
    caption,order=prompt(field,reverse)
    answers,seconds=choice_forward(teacher.backend,images,[caption]*len(images))
    rows=[]
    for out,meas in zip(answers,teacher.backend.capture,strict=True):
        logits=out['option_logits']
        rows.append(dict(logits=logits,probability=canonical(logits,field,reverse).tolist(),
            token_ids=out['option_token_ids'],visual=meas['visual_tokens'],language=meas['language_tokens'],
            raw_top=meas['top_token_id'],top_offered=meas['top_token_id'] in out['option_token_ids'][:len(order)]))
    return rows,seconds


def measure(i,f,bank,teacher,guard):
    path=OUT/'frames'/f'{i}.json'
    records=[bank[q['id']] for q in f['queries']]
    assert all(r['track_ids']==f['track_ids'] and r['boxes']==records[0]['boxes'] for r in records)
    rules=query_rules([q['text'] for q in f['queries']]);fields=sorted({field for rule in rules for field,_ in rule})
    image=Path(f['image'])
    assert file_sha(image)==f['image_sha']
    with Image.open(image) as frame:
        im=frame.convert('RGB')
    crops=[teacher.backend.upstream['crop_with_margin'](im,tuple(box),.2,None,8).resize((320,320)) for box in records[0]['boxes']]
    hashes=[digest(im.tobytes()) for im in crops]
    all_answers={};all_batches={};seconds=0.
    for field in fields:
        for reverse,order in enumerate(ORDERS[:2]):
            key=order+'/'+field
            entries=[]
            for j in range(0,len(crops),4):
                part=OUT/'batches'/str(i)/field/order/f'{j}.json'
                caption=prompt(field,reverse)[0]
                signature=dict(image=f['image_sha'],frame=f['frame'],video=f['video'],target=f['target'],field=field,order=order,
                               tracks=f['track_ids'][j:j+4],crops=hashes[j:j+4],prompt=digest(caption.encode()),weight=EXPECTED_WEIGHT_SHA)
                if not part.is_file():
                    rows,elapsed=ask(teacher,crops[j:j+4],field,reverse)
                    part.parent.mkdir(parents=True,exist_ok=True)
                    atomic_json(part,dict(signature=signature,rows=rows,seconds=elapsed))
                ans=read(part)
                assert ans['signature']==signature and len(ans['rows'])==len(signature['tracks'])
                entries+=ans['rows'];all_batches[str(part)]=file_sha(part);seconds+=ans['seconds']
            all_answers[key]=entries
    assert not guard
    path.parent.mkdir(exist_ok=True,parents=True)
    atomic_json(path,dict(frame=i,image=f['image_sha'],tracks=f['track_ids'],fields=fields,answers=all_answers,batches=all_batches,
        seconds=seconds,GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA))


def create_teacher(label):
    OUT.mkdir(parents=True,exist_ok=True)
    teacher=PeripheralFovealTeacher(REPO,[],OUT/(label+'.sqlite'),pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    return teacher


def smoke():
    contract();configure_worker();guard=generation_guard()
    frames,bank=inputs();teacher=create_teacher('smoke')
    colors=['white','red','blue','green'];truth=[0,3,4,5]
    swatches=[]
    for reverse in (False,True):
        ans,sec=ask(teacher,[Image.new('RGB',(320,320),c) for c in colors],'swatch',reverse)
        pred=[int(np.argmax(r['probability'])) for r in ans]
        swatches.append(dict(reverse=reverse,pred=pred,truth=truth,rows=ans,seconds=sec))
    receipt=dict(swatches=swatches,pass_swatch=all(r['pred']==truth for r in swatches),weight=EXPECTED_WEIGHT_SHA)
    atomic_json(OUT/'smoke.json',receipt)
    assert receipt['pass_swatch'],[(s['pred'],s['truth']) for s in swatches]
    measure(0,frames[0],bank,teacher,guard)
    assert read(OUT/'frames/0.json')['answers'] and not guard
    teacher.close()


def worker(shard,n):
    contract();configure_worker();guard=generation_guard()
    assert read(OUT/'smoke.json')['pass_swatch']
    start=time.time();frames,bank=inputs();teacher=create_teacher('worker_'+str(shard))
    for i in range(shard,len(frames),n):
        measure(i,frames[i],bank,teacher,guard)
    assert not guard
    atomic_json(OUT/f'worker_{shard}.json',dict(start=start,end=time.time(),peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    teacher.close()


def seal():
    from scripts.a800_face_scene_count import OUT as SCENE
    guard=generation_guard()
    frames,bank=inputs();old=SCENE/'counts.json'
    assert file_sha(old)==read(SCENE/'before_GT.json')['counts']
    deployed={(r['p'],r['id']):r['masks'][0] for r in read(old)}
    counts=Counter();cost={};decisions=[];files={}
    for i,f in enumerate(frames):
        path=OUT/'frames'/f'{i}.json';d=read(path);files[str(path)]=file_sha(path)
        assert d['frame']==i and d['image']==f['image_sha'] and d['tracks']==f['track_ids'] and not d['GT_open_attempts']
        for b,h in d['batches'].items():
            assert file_sha(Path(b))==h
            files[b]=h
        rules=query_rules([q['text'] for q in f['queries']]);n=len(f['track_ids'])
        group=cost.setdefault(f['target'],Counter())
        group.update(dict(frames=1,lists=len(rules),dense=n*len(rules),served=n*sum(bool(rr) for rr in rules),
                      uses_one_order=n*sum(len(rr) for rr in rules),seconds=d['seconds']))
        attrs=[{} for _ in ORDERS]
        for field in d['fields']:
            for j,order in enumerate(ORDERS[:2]):
                rs=d['answers'][order+'/'+field]
                attrs[j][field]=np.array([r['probability'] for r in rs])
                group.update(dict(calls=len(rs),visual=sum(r['visual'] for r in rs),language=sum(r['language'] for r in rs),
                               unknown=int((attrs[j][field].argmax(1)==attrs[j][field].shape[1]-1).sum()),
                               outside=sum(not r['top_offered'] for r in rs)))
            attrs[2][field]=(attrs[0][field]+attrs[1][field])/2
            group['agree']+=int((attrs[0][field].argmax(1)==attrs[1][field].argmax(1)).sum())
        for order,attr in zip(ORDERS,attrs):
            upper,lr=evidence(rules,attr,n)
            for q,(entry,rule) in enumerate(zip(f['queries'],rules)):
                b=bank[entry['id']]
                for pair,(_,t) in PAIRS.items():
                    if t!=f['target']:continue
                    m=np.asarray(b['margins'][MODELS[pair]],float);raw=expit(m)
                    mask=deployed[pair,entry['id']]
                    decisions.append(dict(id=entry['id'],pair=pair,order=order,parsed=bool(rule),old=mask,
                        native=(m>0).nonzero()[0].tolist(),upper=upper[q].tolist(),raw=raw.tolist(),
                        cap=np.minimum(upper[q],raw).tolist(),relative=expit(m+lr[q]).tolist(),
                        equal=np.lexsort((f['track_ids'],-(m+lr[q])))[:len(mask)].tolist()))
    assert len(decisions)==3706*2*3 and not guard
    dest=OUT/'decisions.json';atomic_json(dest,decisions);files[str(dest)]=file_sha(dest)
    for path in [OUT/'smoke.json',*OUT.glob('worker_*.json')]:files[str(path)]=file_sha(path)
    atomic_json(OUT/'before_GT.json',dict(files=files,inputs=file_sha(INPUT/'inputs.json'),original_masks=file_sha(old),cost=cost,
                GT_open_attempts=len(guard),weight=EXPECTED_WEIGHT_SHA))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['smoke','worker','seal','eval','launch'])
    ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int)
    a=ap.parse_args()
    if a.phase=='worker':worker(a.shard,a.workers)
    elif a.phase=='launch':
        from scripts.a800_face_dual_question_launch import main
        main(OUT,'scripts.a800_face_attribute_probe')
    elif a.phase=='eval':
        from scripts.a800_face_attribute_report import report
        report()
    else:globals()[a.phase]()

