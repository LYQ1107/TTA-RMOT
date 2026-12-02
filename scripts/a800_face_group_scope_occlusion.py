"""Test if physically hiding an excluded candidate improves subset-count evidence."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_causal_cold as cold
from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_group_glance_scope as groups
from scripts.a800_face_group_glance import (
    EXPECTED_WEIGHT_SHA, PUBLIC, REPO, PeripheralFovealTeacher, configure_worker,
)
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_paired_live import recording

NAME='face_group_scope_occlusion_20261202'
OUT=independent.OUT.with_name(NAME)
ARMS=('BASE','REMOVE','SHAM')
gaze,read,sha,write=cold.gaze,cold.read,cold.sha,cold.write


def raster(box,shape):
    x,y,w,h=box
    left=max(0,int(np.floor(x)))
    top=max(0,int(np.floor(y)))
    right=min(shape[1],int(np.ceil(x+w)))
    bottom=min(shape[0],int(np.ceil(y+h)))
    return np.s_[top:max(top,bottom),left:max(left,right)]


def support_masks(shape,boxes,dropped):
    # Protect other object pixels even when detector boxes overlap.
    protected=np.zeros(shape,bool)
    for i,box in enumerate(boxes):
        if i!=dropped:
            protected[raster(box,shape)]=True
    removed=np.zeros(shape,bool)
    removed[raster(boxes[dropped],shape)]=True
    scope=np.flatnonzero(removed & ~protected)
    background=np.flatnonzero(~(removed | protected))
    n=min(len(scope),len(background))
    x,y,w,h=boxes[dropped]
    distance=(background//shape[1]-(y+h/2))**2+(background%shape[1]-(x+w/2))**2
    sham=background[np.argsort(distance,kind='stable')[:n]]
    return scope[:n],sham


def boards(image,item,subset):
    x=np.asarray(image)
    excluded=next(i for i,c in enumerate('ABC') if c not in subset)
    visible,sham=support_masks(x.shape[:2],item['frame_boxes'],item['triple'][excluded])
    base=groups.board(image,item['boxes'],subset)
    output=[base]
    bottom=base.crop((0,224,672,448))
    for mask in (visible,sham):
        a=x.copy()
        a.reshape(-1,3)[mask]=128
        changed=groups.board(Image.fromarray(a),item['boxes'],subset)
        changed.paste(bottom,(0,224))
        assert changed.size==base.size and changed.crop((0,224,672,448)).tobytes()==bottom.tobytes()
        output.append(changed)
    return output,len(visible)


def contract():
    boxes=[(1,1,4,4),(3,3,4,4),(8,8,2,2)]
    a,b=support_masks((12,14),boxes,0)
    assert len(a)==len(b)==12
    for i in a:
        r,c=divmod(int(i),14)
        assert 1<=r<5 and 1<=c<5 and (r<3 or c<3)
    assert not np.intersect1d(a,b).size
    image=Image.new('RGB',(84,80),'white')
    item=dict(frame_boxes=boxes,triple=[0,1,2],boxes=boxes)
    canvas,n=boards(image,item,'BC')
    assert n==12 and all(p.size==(672,448) for p in canvas)
    print('PASS protected object pixels, equal-area sham and unchanged foveal crops',flush=True)


def prepare():
    guard=gaze.generation_guard()
    master=independent.OUT/'before_GT.json'
    r=read(master)
    assert not r['GT_open_attempts'] and len(r['units'])==148
    items,missing=[],[]
    for key,pin in r['units'].items():
        root=Path(key)
        assert sha(root/'sealed.json')==pin
        unit=read(root/'sealed.json')
        item=None
        d,v=root.parts[-2:]
        target=gaze.PAIRS[d][1]
        md=gaze.subset_metadata(target,v)
        bank=md['videos'][v]
        obs=np.asarray(bank['observations'])
        by=gaze.by_frame(obs)
        book=Path(unit['book'])
        assert not unit['GT_open_attempts'] and sha(book)==unit['answers_sha']
        for a in read(book):
            f,tr=a['frame_id'],a['track_id']
            rr=by[f]
            if len(rr)<3:
                continue
            j=int(np.flatnonzero(obs[rr,1]==tr).item())
            boxes=np.array([bank['lines'][i].split(',')[2:6] for i in rr],float)
            center=boxes[:,:2]+.5*boxes[:,2:]
            distance=np.linalg.norm(center-center[j],axis=1)
            picks=[j,*[int(i) for i in np.lexsort((obs[rr,1],distance)) if i!=j][:2]]
            path=Path(bank['image_root'])/(f'{f:06d}.jpg' if target=='SportsMOT' else f'{f:06d}.png')
            item=dict(direction=d,video=v,target=target,frame=f,query=a['query_id'],text=a['query_text'],
                      tracks=obs[rr[picks],1].tolist(),frame_boxes=boxes.tolist(),triple=picks,boxes=boxes[picks].tolist(),
                      image=str(path),image_sha=sha(path),parent_pin=pin,parent_answer=a['key'])
            break
        if item:
            items.append(item)
        else:
            missing.append([d,v])
    assert len(items)+len(missing)==148 and not guard
    items.sort(key=lambda a:(a['direction'],a['video']))
    write(OUT/'plan.json',dict(items=items,missing=missing,source=sha(master),GT_open_attempts=0))
    print(len(items), 'planned natural group images',len(missing),'without a paid frame of >=3 candidates',flush=True)


def worker(idx):
    configure_worker()
    guard=gaze.generation_guard()
    plan=OUT/'plan.json'
    rows=read(plan)['items']
    admission=read(OUT/'admission.json')
    assert admission['plan']==sha(plan)
    directory=OUT/'workers'/str(idx)
    directory.mkdir(parents=True,exist_ok=True)
    teacher=PeripheralFovealTeacher(REPO,[],directory/'teacher.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    answers, costs = [], defaultdict(float)
    for pos in admission['shards'][idx]:
        row=rows[pos]
        path=Path(row['image'])
        assert sha(path)==row['image_sha']
        with Image.open(path) as handle:
            image=handle.convert('RGB')
        for j,subset in enumerate(groups.PAIRS):
            images,n=boards(image,row,subset)
            prompt=(f'Top shows the current scene. Two subjects are marked. The same two subjects are shown close up. '
                    f'Description: "{row["text"]}". Does at least one of these two marked subjects '
                    'match the description? Answer Yes or No.')
            order=np.roll(np.arange(len(ARMS)),(pos+j)%len(ARMS)).tolist()
            measured=teacher.backend.forward([[images[k]] for k in order],[prompt]*len(images))
            result=[measured[order.index(k)] for k in range(len(ARMS))]
            assert all(y['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for y in result)
            assert len({y['visual_tokens'] for y in result})==1
            costs['physical_batch_seconds']+=result[0]['batch_forward_seconds']
            data=[]
            for x,y in zip(images,result,strict=True):
                data.append(dict(p=y['yes_probability'],yes=y['yes_logit'],no=y['no_logit'],
                            visual_tokens=y['visual_tokens'],input_tokens=y['input_tokens'],
                            sha=hashlib.sha256(x.tobytes()).hexdigest()))
            answers.append(dict(index=pos,subset=subset,mask_area_pixels=n,responses=dict(zip(ARMS,data))))
    teacher.close()
    assert not guard
    write(directory/'answers.json',answers)
    write(directory/'sealed.json',dict(answers=sha(directory/'answers.json'),plan=sha(plan),teacher=EXPECTED_WEIGHT_SHA,
                                        GT_open_attempts=0,teacher_cache_hits=0,costs=costs))
    print('worker',idx,'completed',len(answers)*len(ARMS),'physical forward samples',flush=True)


def launch():
    guard=gaze.generation_guard()
    plan=OUT/'plan.json'
    p=OUT/'admission.json'
    if not p.exists():
        snap=cold.snapshot()
        cards=sorted((r for r in snap.values() if cold.admitted(r)),
                     key=lambda r:(len(r['jobs']),int(r['utilization.gpu']),-int(r['memory.free'])))[:4]
        assert cards
        shards=[list(range(i,len(read(plan)['items']),len(cards))) for i in range(len(cards))]
        write(p,dict(plan=sha(plan),devices=[r['index'] for r in cards],shards=shards,admission=cards))
    a=read(p)
    assert a['plan']==sha(plan)
    def run(i):
        directory=OUT/'workers'/str(i)
        if not (directory/'sealed.json').exists():
            directory.mkdir(parents=True,exist_ok=True)
            dev=a['devices'][i]
            assert cold.admitted(cold.snapshot()[dev])
            with (directory/'worker.log').open('a') as log:
                subprocess.run([sys.executable,'-u','-m','scripts.a800_face_group_scope_occlusion','worker',str(i)],
                               stdout=log,stderr=subprocess.STDOUT,check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev))
        r=read(directory/'sealed.json')
        assert r['plan']==sha(plan) and r['answers']==sha(directory/'answers.json')
        assert not r['GT_open_attempts'] and not r['teacher_cache_hits']
        return str(directory),sha(directory/'sealed.json')
    start=perf_counter()
    with ThreadPoolExecutor(len(a['devices'])) as pool:
        roots=dict(pool.map(run,range(len(a['devices']))))
    assert not guard
    write(OUT/'before_GT.json',dict(plan=sha(plan),workers=roots,GT_open_attempts=0,wall=perf_counter()-start))


def evaluate():
    from scripts.a800_face_stay_switch_analysis import labels

    master=OUT/'before_GT.json'
    r=read(master)
    plan=OUT/'plan.json'
    assert not r['GT_open_attempts'] and sha(plan)==r['plan']
    records=read(plan)['items']
    all_answers={}
    seconds=0.
    for key,pin in r['workers'].items():
        directory=Path(key)
        f=directory/'sealed.json'
        receipt=read(f)
        assert sha(f)==pin and sha(directory/'answers.json')==receipt['answers']
        assert not receipt['GT_open_attempts'] and receipt['teacher']==EXPECTED_WEIGHT_SHA
        seconds+=receipt['costs']['physical_batch_seconds']
        for row in read(directory/'answers.json'):
            identifier=(row['index'],row['subset'])
            assert identifier not in all_answers
            all_answers[identifier]=row
    assert len(all_answers)==len(records)*3
    truth_cache={}
    summary=defaultdict(list)
    for i,item in enumerate(records):
        key=item['target'],item['video']
        if key not in truth_cache:
            meta=gaze.subset_metadata(*key)
            obs,truth=labels(meta,*key)
            index={tuple(row):j for j,row in enumerate(obs)}
            queries={q['expression_id']:j for j,q in enumerate(meta['episodes'])}
            truth_cache[key]=index,queries,truth
        index,queries,truth=truth_cache[key]
        y=[bool(truth[queries[item['query']],index[item['frame'],tr]]) for tr in item['tracks']]
        response=[]
        actual=[]
        for s in groups.PAIRS:
            response.append(all_answers[i,s]['responses'])
            actual.append(any(y['ABC'.index(c)] for c in s))
        summary[item['direction']].append(dict(video=item['video'],truth=y,subset_truth=actual,tables=response,
            area=[all_answers[i,s]['mask_area_pixels'] for s in groups.PAIRS]))
    table_rows=[]
    all_gaps=defaultdict(list)
    for d,items in sorted(summary.items()):
        p=np.array([[[x[arm]['p'] for arm in ARMS] for x in row['tables']] for row in items])
        y=np.array([row['subset_truth'] for row in items],bool)
        loss=((p-y[:,:,None])**2).mean(axis=1)
        one=np.array([sum(row['truth'])==1 for row in items],bool)
        by=defaultdict(list)
        for row,z in zip(items,loss,strict=True):
            cluster=recording(row['video']) if gaze.PAIRS[d][1]=='SportsMOT' else row['video']
            by[cluster].append(z)
        moments=[np.stack(v) for _,v in sorted(by.items())]
        n=len(moments)
        weights=np.array([len(v) for v in moments])
        sums=np.stack([v.sum(axis=0) for v in moments])
        picks=np.random.RandomState(0).randint(n,size=(2000,n))
        draws=sums[picks].sum(axis=1)/weights[picks].sum(axis=1,keepdims=True) if n>4 else np.repeat(loss.mean(axis=0)[None],2000,axis=0)
        all_gaps['BASE'].append(draws[:,1]-draws[:,0])
        all_gaps['SHAM'].append(draws[:,1]-draws[:,2])
        for mi,arm in enumerate(ARMS):
            s=p[:,:,mi]
            truth_positive=int(y.sum())
            delta=float((np.where(y[one],s[one],0).sum(axis=1)/2-
                         np.where(~y[one],s[one],0).sum(axis=1)).mean()) if one.any() else None
            table_rows.append([d,arm,len(items),int(one.sum()),float(loss[:,mi].mean()),delta,
                               int(((s>=.5)==y).all(axis=1).sum()),
                               float(((s<.5)&y).sum()/truth_positive) if truth_positive else None])
    macro={}
    for i,arm in enumerate(ARMS):
        selected=[x for x in table_rows if x[1]==arm]
        macro[arm]=dict(brier=float(np.mean([x[4] for x in selected])),
                        margin=float(np.mean([x[5] for x in selected if x[5] is not None])))
    gap={a:np.quantile(np.mean(v,axis=0),[.025,.975]).tolist() for a,v in all_gaps.items()}
    passed=all(macro['REMOVE']['brier']<macro[a]['brier'] and macro['REMOVE']['margin']>macro[a]['margin']
               for a in ('BASE','SHAM'))
    tokens={a:sum(x['responses'][a]['visual_tokens'] for x in all_answers.values()) for a in ARMS}
    assert len(set(tokens.values()))==1
    write(PUBLIC/(NAME+'.json'),dict(seal=sha(master),rows=table_rows,macro=macro,paired_brier_intervals=gap,
          passed=passed,visual_tokens=tokens,calls_by_arm=len(all_answers),actual_seconds=seconds,units=summary,
          missing=read(plan)['missing'],GT_open_attempts_in_generation=0))
    show=[[f'{x:.5f}' if isinstance(x,float) else '—' if x is None else x for x in row] for row in table_rows]
    doc='# 周边图中屏蔽未入组的第三人\n\n'+table(
         ['方向','方法','组数','恰一人真','子集 Brier','恰一人时正负分差','三子集全对','子集漏检率'],show)
    doc+=f'\n\n宏 Brier 与分差分别为 {macro}。两项联合晋级条件{"通过" if passed else "未通过"}。'
    doc+=f'每臂 {len(all_answers)} 问和 {tokens["BASE"]} 视觉 token。生成目标 GT 打开 0。全部数据为 DEV。'
    doc+=' [事前登记](face_group_scope_occlusion_20261202_PROTOCOL.md)\n'
    (PUBLIC/(NAME+'.md')).write_text(doc,encoding='utf-8')
    print(macro,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','launch','worker','evaluate'))
    parser.add_argument('worker_index',type=int,nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.worker_index)
    else:
        globals()[args.phase]()
