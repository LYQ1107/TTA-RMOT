"""Score existing candidate coordinates using one shared frozen visual prefix."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_count_visual_factorial import OUT as INDEPENDENT
from scripts.a800_face_earlier_witness import ROOT, admit, configure_worker, family
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_native_early_box import ranked
from scripts.a800_face_native_grounding import BOX_PROMPT, OUT as OLD, decode, digest
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_coordinate_likelihood_20261202'
OUT=OLD.parent/NAME
PROMPT=('Point inside one object matching {query} in the first image. The second image is for context only. '
        'Give normalized integer x,y coordinates in 0 to 1000 relative to the first image. '
        'Use JSON with the point_2d field.')
SCHEMA='[\n  {"point_2d": ['
BRANCHES=('POINT_REAL','POINT_GRAY','POINT_CONTRAST')
MODES=('COUNT_SOURCE',*BRANCHES,'BOX_FULL')


def point_grid(boxes,size):
    w,h=size
    scale=np.array([w,h],float)
    p=np.asarray(boxes,float)
    xs=p[:,0]+.5*p[:,2]
    ys=p[:,1,None]+p[:,3,None]*np.array([.25,.5,.75])
    xx=np.broadcast_to(xs[:,None],ys.shape)
    q=np.stack((xx,ys),axis=2)
    cells=np.floor(np.clip(q/scale,0,1)*1000+.5).astype(int)
    return np.unique(cells.reshape(-1,2),axis=0,return_inverse=True)


def points_to_ranking(scores,inverse,k):
    best=np.asarray(scores)[np.asarray(inverse)].reshape(-1,3).max(axis=1)
    return sorted(np.lexsort((np.arange(len(best)),-best))[:k].tolist()),best.tolist()


def contract():
    loc,ix=point_grid([[0,0,20,40],[0,0,20,40],[10,10,20,40]],(100,100))
    assert loc.tolist()==[[100,100],[100,200],[100,300],[200,200],[200,300],[200,400]]
    assert ix.tolist()==[0,1,2,0,1,2,3,4,5]
    assert points_to_ranking([1,2,0,1,4,3],ix,2)[0]==[0,2]
    assert points_to_ranking([1,2,0,1,4,3],ix,0)[0]==[]
    print('verified normalized within-box points, duplicate branches and count-matched ties',flush=True)


def encoded(backend,images,prompt,points):
    proc=backend.processor
    tok=proc.tokenizer
    message=[dict(role='user',content=[*[dict(type='image',image=p) for p in images],dict(type='text',text=prompt)])]
    data=proc.apply_chat_template(message,tokenize=True,add_generation_prompt=True,return_dict=True,
                                  return_tensors='pt').to(backend.device)
    schema=tok.encode(SCHEMA,add_special_tokens=False)
    rows=[]
    numeric=[]
    for x,y in points:
        text=f'{x}, {y}'
        ids=tok.encode(text,add_special_tokens=False)
        assert tok.encode(SCHEMA+text,add_special_tokens=False)==schema+ids
        keep=[str(t).isdigit() for t in tok.convert_ids_to_tokens(ids)]
        assert sum(keep)==len(str(x)+str(y)) and keep[0]
        rows.append(ids)
        numeric.append(keep)
    head=data['input_ids']
    data['input_ids']=torch.cat((head,head.new_tensor(schema)[None,:]),dim=1)
    data['attention_mask']=torch.ones_like(data['input_ids'])
    return data,rows,numeric,tok.pad_token_id


def sequence_scores(model,prompt,rows,digits,pad):
    prefix=prompt['input_ids']
    dev=prefix.device
    p=prefix.shape[1]
    count=len(rows)
    longest=max(map(len,rows))
    suffix=torch.full((count,longest),pad,dtype=torch.long,device=dev)
    flags=torch.zeros_like(suffix,dtype=torch.bool)
    for i,(j,mark) in enumerate(zip(rows,digits,strict=True)):
        suffix[i,:len(j)]=suffix.new_tensor(j)
        flags[i,:len(j)]=flags.new_tensor(mark)
    root=model(**prompt,use_cache=True,logits_to_keep=1)
    assert root.past_key_values.get_seq_length()==p
    first=root.logits[0,0].float().log_softmax(dim=-1)
    root.past_key_values.batch_repeat_interleave(count)
    branch=model(input_ids=suffix[:,:-1],attention_mask=torch.ones((count,p+longest-1),device=dev,dtype=torch.long),
                 past_key_values=root.past_key_values,cache_position=torch.arange(p,p+longest-1,device=dev),
                 use_cache=True)
    dense=branch.logits.float()
    gathered=dense.gather(-1,suffix[:,1:,None]).squeeze(-1)-torch.logsumexp(dense,-1)
    probabilities=torch.cat((first[suffix[:,0,None]],gathered),dim=1)
    values=(probabilities*flags).sum(1)/flags.sum(1)
    return values.tolist(),probabilities[0,:len(rows[0])].tolist()


def unshared(model,data,suffix,numeric):
    h=data['input_ids']
    start=h.shape[1]
    seq=torch.cat((h,h.new_tensor(suffix)[None,:]),dim=1)
    original=dict(data,input_ids=seq,attention_mask=torch.ones_like(seq))
    positions=torch.arange(start-1,seq.shape[1]-1,device=h.device)
    output=model(**original,use_cache=False,logits_to_keep=positions).logits[0].float()
    v=output.log_softmax(dim=-1).gather(-1,h.new_tensor(suffix)[:,None]).flatten().tolist()
    return [p for p,k in zip(v,numeric,strict=True) if k]


@torch.inference_mode()
def score(backend,images,prompt,points,verify=False):
    data,rows,flags,pad=encoded(backend,images,prompt,points)
    visual=int((data['input_ids']==backend.model.config.image_token_id).sum())
    torch.cuda.synchronize(backend.device)
    started=perf_counter()
    ranking,first=sequence_scores(backend.model,data,rows,flags,pad)
    torch.cuda.synchronize(backend.device)
    elapsed=perf_counter()-started
    assert np.isfinite(ranking).all()
    equivalence=None
    if verify:
        check=unshared(backend.model,data,rows[0],flags[0])
        actual=[v for v,t in zip(first,flags[0],strict=True) if t]
        error=np.abs(np.asarray(check)-actual)
        equivalence=dict(max=float(error.max()),mean=float(error.mean()),cached=actual,unshared=check,
                         passed=bool(error.max()<=.2 and error.mean()<=.08))
        assert equivalence['passed'],equivalence
    return dict(scores=ranking,seconds=elapsed,visual_tokens=visual,kvs=len(rows),digits=sum(sum(a) for a in flags),
                peak_bytes=torch.cuda.max_memory_allocated(backend.device),equivalence=equivalence)


def inputs():
    all_studies={}
    pool=[]
    for name,root,dirpath,control in [('old',OLD,'answers','COUNT_DUAL'),('independent',INDEPENDENT,'outputs','PLAIN_SHORT')]:
        seal=root/'before_GT.json'
        plan=root/'plan.json'
        proof=read(seal)
        assert proof['plan']==file_sha(plan) and not proof['GT_open_attempts']
        all_studies[name]=file_sha(seal)
        for row in read(plan)['rows']:
            src=root/dirpath/f"{row['index']:03}.json"
            assert file_sha(src)==proof.get('answers',proof.get('files'))[str(src)]
            answer=read(src)
            assert not answer['GT_open_attempts']
            original=answer['results' if name=='old' else 'responses'][control]
            assert original['weight']==EXPECTED_WEIGHT_SHA
            k=len(original['selected']) if name=='old' else original['count']
            run=original['valid'] and k>0 and (name=='old' or k<len(row['tracks']))
            pool.append(dict(group=name,row=row,k=k,run=run,count_seconds=original['seconds'],
                             alternate_count_visual=original['visual_tokens']))
    assert len(pool)==248 and sum(x['run'] and x['group']=='old' for x in pool)==41
    return all_studies,pool


def build_views(row,backend):
    image=Path(row['image'])
    assert file_sha(image)==row['image_sha']
    with Image.open(image) as content:
        frame=content.convert('RGB')
    scene=frame.copy()
    scene.thumbnail((672,672),Image.Resampling.BICUBIC)
    box=row['boxes'][row['tracks'].index(row['track'])]
    crop=backend.upstream['crop_with_margin'](frame,box,.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
    return [scene,crop],frame.size


def worker(shard):
    configure_worker()
    guard=generation_guard()
    hashes,pool=inputs()
    g=OUT/'gpu.json'
    schedule=read(g)
    assert schedule['source']==hashes
    model=PeripheralFovealTeacher(ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    backend=model.backend
    backend.pre_hook.remove()
    backend.post_hook.remove()
    receipts={}
    check=True
    for i in schedule['units'][shard]:
        z=pool[i]
        r=z['row']
        assert z['run']
        p=OUT/'answers'/f'{i:03}.json'
        images,shape=build_views(r,backend)
        key=images_sha(images)
        cue=PROMPT.format(query=json.dumps(r['text']))
        ids,mapping=point_grid(r['boxes'],shape)
        if p.exists():
            data=read(p)
            assert data['key']==key and data['i']==i and data['pose']==ids.tolist() and not data['GT_open_attempts']
        else:
            gray=[Image.new('RGB',x.size,(128,128,128)) for x in images]
            arms=['real','gray'] if z['group']!='old' else ['real','gray','box']
            arms=arms[i%len(arms):]+arms[:i%len(arms)]
            answers={}
            for mode in arms:
                if mode=='box':
                    box=decode(backend,images,BOX_PROMPT.format(query=json.dumps(r['text'])),192)
                    box['selected']=ranked(box,r['boxes'],z['k'],*shape)
                    answers[mode]=box
                else:
                    answers[mode]=score(backend,images if mode=='real' else gray,cue,ids,check and mode=='real')
                    if mode=='real':
                        check=False
            calc={}
            real=np.array(answers['real']['scores']); blank=np.array(answers['gray']['scores'])
            for name,values in zip(BRANCHES,(real,blank,real-blank),strict=True):
                picked,st=points_to_ranking(values,mapping,z['k'])
                calc[name]=dict(selected=picked,score=st)
            assert not guard and len({q['visual_tokens'] for q in answers.values()})==1
            assert next(iter(answers.values()))['visual_tokens']==z['alternate_count_visual']
            data=dict(i=i,pose=ids.tolist(),inverse=mapping.tolist(),key=key,prompt_sha=digest(cue),only_frame=r['frame'],
                scores=calc,answers=answers,weight=backend.weight_sha,GT_open_attempts=len(guard))
            atomic_json(p,data)
        receipts[str(p)]=file_sha(p)
        print(z['group'],i,'coords',len(ids),flush=True)
    state=backend.seal_frozen()
    model.close()
    assert not guard
    atomic_json(OUT/f'worker_{shard}.json',dict(files=receipts,GT_open_attempts=0,weight=state,gpu=file_sha(g)))


def launch():
    guard=generation_guard()
    source,pool=inputs()
    ready=[i for i,x in enumerate(pool) if x['run']]
    g=OUT/'gpu.json'
    if not g.exists():
        cards,snapshot=admit()
        if not cards:
            raise RuntimeError('A800 admission requires 25 GB free')
        cards=cards[:3]
        atomic_json(g,dict(source=source,cards=cards,units=[ready[i::len(cards)] for i in range(len(cards))],
                          audit=snapshot,limit=.16))
    schedule=read(g)
    assert schedule['source']==source and sorted(sum(schedule['units'],[]))==ready
    pending=[(i,d) for i,d in enumerate(schedule['cards']) if not (OUT/f'worker_{i}.json').exists()]
    if pending:
        cards,_=admit()
        assert all(d in cards for _,d in pending)

        def run(x):
            i,d=x
            with (OUT/f'worker_{i}.log').open('a') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_coordinate_likelihood','worker',str(i)],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=d),stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(pending)) as pool_fn:
            list(pool_fn.map(run,pending))
    artifacts={}
    jobs=[OUT/f'worker_{i}.json' for i in range(len(schedule['cards']))]
    for path in jobs:
        worker_receipt=read(path)
        assert worker_receipt['weight']['frozen_parameters_unchanged'] and not worker_receipt['GT_open_attempts']
        assert worker_receipt['gpu']==file_sha(g)
        artifacts.update(worker_receipt['files'])
    assert len(artifacts)==len(ready) and not guard
    atomic_json(OUT/'before_GT.json',dict(files=artifacts,source=source,layout=file_sha(g),GT_open_attempts=0,
                 wall=max(x.stat().st_mtime for x in jobs)-g.stat().st_mtime))
    print('sealed',len(ready),'actual rank queries with gray controls and matched box timing',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    f=OUT/'before_GT.json'
    s=read(f)
    source,pool=inputs()
    assert s['source']==source and not s['GT_open_attempts']
    labels={}
    stats=defaultdict(Counter)
    costs=defaultdict(Counter)
    subgroups=defaultdict(Counter)
    proofs=[]
    changes=[]
    for i,x in enumerate(pool):
        p=x['row']
        c,d,v,t=(x['group'],p['direction'],p['video'],p['target'])
        k=x['k']
        modes=MODES if c=='old' else MODES[:-1]
        selection={m:list(range(k)) for m in modes}
        if x['run']:
            a=OUT/'answers'/f'{i:03}.json'
            assert s['files'][str(a)]==file_sha(a)
            answer=read(a)
            assert answer['weight']==EXPECTED_WEIGHT_SHA and not answer['GT_open_attempts'] and answer['only_frame']==p['frame']
            for m,data in answer['scores'].items():
                selection[m]=data['selected']
            if c=='old':
                selection['BOX_FULL']=answer['answers']['box']['selected']
            for name,r in answer['answers'].items():
                cost=costs[c,d,name]
                cost.update(calls=1,sec=r['seconds'],visual=r['visual_tokens'],branches=r.get('kvs',0),
                            coord_digits=r.get('digits',0),generated=r.get('output_tokens',0))
                cost['peak']=max(cost['peak'],r.get('peak_bytes',r.get('allocated_peak_bytes',0))/2**30)
                if r.get('equivalence'):
                    proofs.append([i,r['equivalence']])
        if (t,v) not in labels:
            md=subset_metadata(t,v)
            labels[t,v]=({q['expression_id']:j for j,q in enumerate(md['episodes'])},truth(md,t,v))
        index,bank=labels[t,v]
        y=bank[index[p['query']],p['rows']]
        n=int(y.sum())
        tag=family(t,p['text']) or 'other'
        for m,list0 in selection.items():
            assert len(list0)==k
            hits=int(y[list0].sum())
            f1=2*hits/(n+k) if n+k else 1.
            z=dict(n=1,hits=hits,true=n,selected=k,f1=f1,positive=int(n>0),present_f1=f1 if n else 0.,
                   empty_fp=int(not n and k>0),changed=int(list0!=selection['COUNT_SOURCE']))
            stats[c,d,m].update(z)
            subgroups[c,d,tag,m].update(z)
        changes.append(dict(index=i,d=d,v=v,group=c,actual=n,reordered=selection))
    assert len(proofs)>=1 and all(q['passed'] for _,q in proofs)
    columns=['样本','方向','臂','列表','命中','可匹配真行','输出','列表F1','有目标F1','空表误选','改变名单']
    def values(x):
        return [x['n'],x['hits'],x['true'],x['selected'],x['f1']/x['n'],x['present_f1']/max(1,x['positive']),
                x['empty_fp'],x['changed']]
    results=[[*key,*values(x)] for key,x in sorted(stats.items())]
    slices=[[*key,*values(x)] for key,x in sorted(subgroups.items())]
    def delta(c,d,left,right):
        a,b=[stats[c,d,m] for m in (left,right)]
        return a['f1']/a['n']-b['f1']/b['n']
    pairs=[(a,'COUNT_SOURCE') for a in BRANCHES]
    table_delta=[[c,d,*[delta(c,d,*q) for q in pairs],delta(c,d,'POINT_REAL','POINT_GRAY')]
                 for c in ('old','independent') for d in PAIRS]
    chosen=[x for x in table_delta if x[0]=='independent']
    direct=mean(x[2] for x in chosen)
    over_gray=mean(x[-1] for x in chosen)
    improved=[x[1] for x in chosen if x[2]>0]
    time0={arm:sum(v['sec'] for (c,d,a),v in costs.items() if c=='old' and a==arm) for arm in ('real','gray','box')}
    ratio=time0['real']/time0['box']
    passed=direct>=.03 and over_gray>=.02 and len(improved)>=4 and {'C2','C5'}.issubset(improved) and ratio<=.5
    ledger=[[*key,*[v[q] for q in ('calls','sec','visual','branches','coord_digits','generated','peak')]]
            for key,v in sorted(costs.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=results,contrast=table_delta,spend=ledger,styles=slices,per_list=changes,
         best=direct,over_gray=over_gray,improved=improved,speed=time0,ratio=ratio,passed=passed,GT_open_attempts=0,
         seal=file_sha(f),verification=proofs,wall=s['wall']))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 共享视觉前缀的候选位置似然',
        f'独立 160 个帧–表达中，真图候选位置似然较同人数源排序 {direct:+.4f} F1，较纯灰 {over_gray:+.4f}，'
        f'严格改善 {len(improved)}/6 向。阶段门槛{"通过" if passed else "未通过"}。',
        f'固定旧 41 个实际付费位的累计模型秒为位置 {time0["real"]:.2f}、灰先验 {time0["gray"]:.2f}、'
        f'完整坐标 {time0["box"]:.2f}。实际位置提速 {1/ratio:.2f} 倍；若用真图减灰图，需两次成本。',
        table(columns,results),
        table(['分组','方向','真图−源','灰图−源','去先验−源','真图−灰图'],table_delta),
        table(['分组','方向','臂','调用','模型秒','视觉 token','KV 分支','坐标数字','输出 token','峰值 GiB'],ledger),
        f'{len(proofs)} 个实际前缀等价契约通过。最大单 token 对数概率偏差 {max(v["max"] for _,v in proofs):.4f}。'
        '所有模式保持原已观测人数，未改变 MOT 框和 ID。生成只读取当前帧，GT 打开为零。'
        '模型秒不含前序计数，也不代表全视频端到端开销。并行短后缀减少自回归代价，全部结果为 DEV 候选列表。',
        '[登记](face_coordinate_likelihood_protocol_20261202.md) · [逐表、切面与精确收据](face_coordinate_likelihood_20261202.json)',
    ])+'\n')
    print(direct,over_gray,improved,ratio,passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    worker(a.index) if a.phase=='worker' else globals()[a.phase]()
