"""Test whether same-pass, layer-contrast visual rereading improves paid replies."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_residual_paid_witness as parent
from scripts.a800_face_gaze_head import allowed_mask
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_visual_credit_validation import recording

NAME='face_paid_visual_review_20261203'
OUT=parent.OUT.with_name(NAME)
PUBLIC=parent.plan.retrieval.PUBLIC
gaze,read,sha,write=parent.gaze,parent.read,parent.sha,parent.write
ARMS=('BASE','REVIEW','SHAM')


def partition(logit_change, visual, starts, control=False):
    selected=torch.zeros_like(visual)
    for row in range(len(visual)):
        # Each vision-start token is followed by one contiguous image token block.
        groups=torch.cumsum(starts[row],dim=0)
        for group in groups[visual[row]].unique():
            tokens=(visual[row]&(groups==group)).nonzero().flatten()
            order=logit_change[row,tokens].argsort(stable=True)
            part=torch.zeros_like(tokens,dtype=torch.bool)
            part[order[:len(tokens)//2]]=True
            if control:
                part=part.roll(len(tokens)//2)
            selected[row,tokens]=part
    return selected


def add_bias(mask, selected):
    if mask.dtype==torch.bool:
        mask=torch.where(mask,0.,-torch.inf).to(torch.bfloat16)
    length=selected.shape[1]
    assert mask.ndim==4 and mask.shape[1]==1 and mask.shape[2] in (1,length)
    edited=mask.expand(-1,-1,length,-1).clone()
    n,k=selected.nonzero(as_tuple=True)
    edited[n,0,-1,k]-=np.log(4)
    return edited


def contract():
    starts=torch.tensor([[False,True,False,False,False,True,False,False,False]])
    vis=torch.tensor([[False,False,True,True,False,False,True,True,False]])
    values=torch.tensor([[3.,0.,1.,0.,2.,0.,0.,1.,0.]])
    selected=partition(values,vis,starts)
    assert selected.nonzero()[:,1].tolist()==[3,6]
    sham=partition(values,vis,starts,control=True)
    assert sham.nonzero()[:,1].tolist()==[2,7]
    mask=allowed_mask(torch.ones_like(starts))
    edited=add_bias(mask,selected)
    assert torch.equal(edited[:,:,:-1],mask[:,:,:-1])
    assert torch.equal(edited[:,:,-1,:][~selected[:,None]],mask[:,:,-1,:][~selected[:,None]])
    assert (edited[0,0,-1,[3,6]]<0).all()
    boolean=mask==0
    biased=add_bias(boolean,selected)
    assert torch.equal(torch.isneginf(biased),~boolean)
    assert torch.equal(biased[boolean],edited[boolean])
    expanded=add_bias(boolean[:,:,-1:],selected)
    assert torch.equal(expanded[:,:,-1],biased[:,:,-1]) and torch.count_nonzero(expanded[:,:,:-1])==0
    print('PASS stable per-view contrast, equal-size sham and final-token-only bias',flush=True)


def rotate(state,cos,sin):
    x,y=state.chunk(2,dim=-1)
    return state*cos[:,:,None,:]+torch.cat((-y,x),dim=-1)*sin[:,:,None,:]


@contextmanager
def review(backend, arm, receipt):
    if arm=='BASE':
        yield
        return
    lm=backend.model.model.language_model
    cfg=backend.model.config
    assert lm.config._attn_implementation=='sdpa'
    total=len(lm.layers)
    levels=(total//3,2*total//3,5*total//6)
    values,projected={},{}
    hooks=[]
    def save(key,_module,_args,result):
        projected[key]=result
    def retrieve(layer,module,_args,kwargs,_result):
        cos,sin=kwargs['position_embeddings']
        q=rotate(projected.pop('q')[:,-1:],cos[:,-1:],sin[:,-1:]).transpose(1,2)
        k=rotate(projected.pop('k'),cos,sin).transpose(1,2)
        k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
        ids=backend.last_inputs['input_ids']
        valid=backend.last_inputs.get('attention_mask',torch.ones_like(ids)).bool()
        logits=(q.float()@k.float().transpose(-1,-2)).squeeze(2)*module.scaling
        values[layer]=logits.masked_fill(~valid[:,None,:],-torch.inf).softmax(-1).mean(1)
    def apply(_module,args,kwargs):
        ids=backend.last_inputs['input_ids']
        valid=backend.last_inputs.get('attention_mask',torch.ones_like(ids)).bool()
        visual=ids.eq(cfg.image_token_id)
        starts=ids.eq(cfg.vision_start_token_id)
        assert bool((starts.sum(1)==2).all()) and bool((~visual[:,-1]).all())
        groups=starts.cumsum(1)
        change=torch.zeros_like(values[levels[0]])
        for group in (1,2):
            tokens=visual&(groups==group)
            early=values[levels[0]]*tokens
            late=values[levels[1]]*tokens
            change+=late/late.sum(1,keepdim=True).clamp_min(1e-20)-early/early.sum(1,keepdim=True).clamp_min(1e-20)
        selected=partition(change,visual,starts,control=arm=='SHAM')
        mask=kwargs.get('attention_mask')
        if mask is None:
            mask=allowed_mask(valid)
        kwargs['attention_mask']=add_bias(mask,selected)
        receipt.update(layers=levels,muted=selected.sum(1).tolist(),visual=visual.sum(1).tolist())
        return args,kwargs
    for layer in levels[:2]:
        attention=lm.layers[layer].self_attn
        hooks.extend((attention.q_norm.register_forward_hook(partial(save,'q')),
                      attention.k_norm.register_forward_hook(partial(save,'k')),
                      attention.register_forward_hook(partial(retrieve,layer),with_kwargs=True)))
    hooks.append(lm.layers[levels[-1]].self_attn.register_forward_pre_hook(apply,with_kwargs=True))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def prepare():
    guard=gaze.generation_guard()
    old=parent.OUT/'before_GT.json'
    plan=parent.plan.OUT/'before_GT.json'
    witness=read(old)
    registered=read(plan)
    assert witness['plan']==sha(plan) and not witness['GT_open_attempts'] and not registered['GT_open_attempts']
    directions=defaultdict(list)
    for path,pin in witness['units'].items():
        path=Path(path)
        assert sha(path)==pin
        stamp=read(path)
        addresses=path.with_name('answers.json')
        assert sha(addresses)==stamp['answers'] and not stamp['GT_open_attempts']
        pairs=[row for row in read(addresses) if len(row['image_dims'])==2]
        if not pairs:
            continue
        d,v=path.parent.parts[-2:]
        directions[d].append((sha256(v.encode()).hexdigest(),v,path,pin,pairs))
    specs={}
    inputs={str(old):sha(old),str(plan):sha(plan)}
    lookup={tuple(Path(p).parts[-2:]):(p,h) for p,h in registered['units'].items()}
    for d,units in sorted(directions.items()):
        for _,v,source,pin,pairs in sorted(units)[:8]:
            path,key=lookup[d,v+'.json']
            f=Path(path)
            assert sha(f)==key
            x=read(f)
            assert read(source)['plan']==key
            selected=[pairs[0]] if len(pairs)==1 else [pairs[0],pairs[-1]]
            result=OUT/'inputs'/d/(v+'.json')
            write(result,dict(target=x['target'],direction=d,video=v,clock=x['clock'],
                              source={path:key,str(source):pin,x['clock']:sha(Path(x['clock'])),
                                      str(source.with_name('answers.json')):read(source)['answers']},
                              selected=selected,GT_open_attempts=0))
            specs[str(result)]=sha(result)
    assert specs and not guard
    write(OUT/'plan.json',dict(inputs=inputs,units=specs,GT_open_attempts=0))
    print('SEALED PLAN', {d:sum(Path(p).parent.name==d for p in specs) for d in directions},flush=True)


def collect(path,pin,teacher):
    guard=gaze.generation_guard()
    f=Path(path)
    u=read(f)
    assert sha(f)==pin and not u['GT_open_attempts']
    assert all(sha(Path(a))==h for a,h in u['source'].items())
    d,v,target=(u[key] for key in ('direction','video','target'))
    result=OUT/'answers'/d/(v+'.json')
    if result.exists():
        saved=read(result)
        assert saved['source']==pin and not saved['GT_open_attempts']
        return str(result),sha(result)
    bank=gaze.subset_metadata(target,v)['videos'][v]
    source=np.asarray(bank['observations'])
    obs=[]
    video=dict(target=target,video_id=v,image_root=bank['image_root'],observations=obs,image_offset=0,
               extension='.jpg' if target=='SportsMOT' else '.png',delta=parent.FPS_STEP[target])
    replies=[]
    for index,row in enumerate(u['selected']):
        frame=row['frame']
        end=int(np.searchsorted(source[:,0],frame,side='right'))
        obs.extend(dict(frame_id=int(t),track_id=int(k),
                        bbox_xywh=list(map(float,bank['lines'][i].split(',')[2:6])))
                   for i,(t,k) in enumerate(source[len(obs):end],len(obs)))
        teacher.set_videos([video])
        spec=[teacher.prepare(parent.request(target,v,frame,row['query'],tr)) for tr in row['candidate_ids']]
        assert [p[0] for p in spec]==row['request_keys']
        assert all(max(p[3]['clip']['causal_frames'])<=frame for p in spec)
        images,prompts=map(list,zip(*[(p[1],p[2]) for p in spec],strict=True))
        assert [images_sha(group) for group in images]==row['image_sha']
        offset=(int(sha256(v.encode()).hexdigest(),16)+index)%len(ARMS)
        stats,observations={},{}
        for arm in (*ARMS[offset:],*ARMS[:offset]):
            audit={}
            with review(teacher.backend,arm,audit):
                outs=teacher.backend.forward(images,prompts)
            assert [a['visual_tokens'] for a in outs]==row['vision_tokens']
            assert all(a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for a in outs)
            observations[arm]=audit
            stats[arm]=outs
        assert observations['REVIEW']==observations['SHAM']
        delta=np.max(np.abs([a['yes_probability']-p for a,p in zip(stats['BASE'],row['probability'],strict=True)]))
        assert delta<=.01,(d,v,frame,delta)
        replies.append(dict(frame=frame,track_ids=row['candidate_ids'],query=row['query']['query_id'],
                            replay_max_delta=float(delta),arms=stats,review_audit=observations))
    assert not guard
    write(result,dict(source=pin,rows=replies,GT_open_attempts=0))
    print(d,v,len(replies),flush=True)
    return str(result),sha(result)


def worker(card):
    from scripts.a800_face_causal_pareto_kd import configure,ROOT
    from scripts.a800_face_raw_reuse import IncrementalTeacher

    configure()
    torch.cuda.set_per_process_memory_fraction(.14)
    guard=gaze.generation_guard()
    selection=OUT/'plan.json'
    setup=read(OUT/'admission.json')
    assert setup['plan']==sha(selection)
    start=perf_counter()
    teacher=IncrementalTeacher(ROOT,[],OUT/f'answers_{card}.sqlite',pf_mode='FACE_V6')
    rows=dict(collect(f,h,teacher) for f,h in setup['lanes'][card])
    proof=teacher.backend.seal_frozen()
    records=teacher.close()
    assert not guard and not records['cache_hits']
    assert proof['final_parameter_sha256']==records['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
    write(OUT/f'lane_{card}.json',dict(units=rows,wall=perf_counter()-start,frozen=proof,
                                       peak_bytes=torch.cuda.max_memory_allocated(),plan=sha(selection),GT_open_attempts=0))


def launch(exclude):
    guard=gaze.generation_guard()
    plan=OUT/'plan.json'
    z=read(plan)
    assert not z['GT_open_attempts'] and all(sha(Path(p))==h for p,h in z['inputs'].items())
    devices=parent.snapshot()
    cards=[g for g,x in devices.items() if g not in exclude and 'A800' in x['name'] and int(x['memory.free'])>=24*1024]
    cards.sort(key=lambda g:(len(devices[g]['jobs']),int(devices[g]['utilization.gpu']),-int(devices[g]['memory.free'])))
    assert cards
    p=OUT/'admission.json'
    if not p.exists():
        lanes={card:[] for card in cards}
        for j,item in enumerate(z['units'].items()):
            lanes[cards[j%len(cards)]].append(item)
        write(p,dict(lanes={k:v for k,v in lanes.items() if v},plan=sha(plan),snapshot=devices,memory_fraction=.14))
    a=read(p)
    todo=[g for g in a['lanes'] if not (OUT/f'lane_{g}.json').exists()]
    assert all(g in cards for g in todo)
    def run(g):
        with (OUT/f'lane_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_paid_visual_review','worker',g],
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),
                           stdout=log,stderr=subprocess.STDOUT)
    start=perf_counter()
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,todo))
    units,receipts={},{}
    for g in a['lanes']:
        f=OUT/f'lane_{g}.json'
        record=read(f)
        assert record['plan']==sha(plan) and not record['GT_open_attempts']
        units.update(record['units'])
        receipts[str(f)]=sha(f)
    assert len(units)==len(z['units']) and not guard
    write(OUT/'before_GT.json',dict(plan=sha(plan),units=units,lanes=receipts,GT_open_attempts=0,
                                    wall=perf_counter()-start))
    print('SEALED REVIEW',len(units),'videos',flush=True)


def evaluation():
    from sklearn.metrics import average_precision_score
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    master=read(p)
    assert not master['GT_open_attempts'] and master['plan']==sha(OUT/'plan.json')
    assert all(sha(Path(f))==h for f,h in master['lanes'].items())
    by=defaultdict(list)
    for path,h in master['units'].items():
        f=Path(path)
        assert sha(f)==h
        u=read(f)
        assert not u['GT_open_attempts']
        d,v=f.parent.name,f.stem
        target=gaze.PAIRS[d][1]
        metadata=gaze.subset_metadata(target,v)
        y=truth(metadata,target,v)
        obs={tuple(a):i for i,a in enumerate(metadata['videos'][v]['observations'])}
        qs={q['expression_id']:i for i,q in enumerate(metadata['episodes'])}
        for row in u['rows']:
            yy=[bool(y[qs[row['query']],obs[row['frame'],tr]]) for tr in row['track_ids']]
            by[d].append(dict(video=v,truth=yy,**row))
    def counts(rows,arm):
        y=np.asarray([r['truth'] for r in rows])
        p=np.asarray([[t['yes_probability'] for t in r['arms'][arm]] for r in rows])
        log=np.asarray([[t['yes_logit']-t['no_logit'] for t in r['arms'][arm]] for r in rows])
        mixed=y[:,0]!=y[:,1]
        diff=(log[:,0]-log[:,1])*(y[:,0].astype(int)*2-1)
        correct=np.where(diff==0,.5,diff>0)
        yes=p>=.8
        nums=np.array([correct[mixed].sum(),mixed.sum(),((p-y)**2).sum(),p.size,
                       (y&yes).sum(),y.sum(),(~y&yes).sum(),(~y).sum(),
                       sum(r['arms'][arm][0]['batch_forward_seconds'] for r in rows),len(rows)])
        return nums,y,p
    def result(rows):
        output={}
        for arm in ARMS:
            n,y,p=counts(rows,arm)
            rates=np.divide(n[::2],n[1::2],out=np.full(5,np.nan),where=n[1::2]>0)
            output[arm]=dict(zip(('rank','Brier','recall_at_08','FPR_at_08','batch_seconds'),
                                 [float(x) if np.isfinite(x) else None for x in rates],strict=True))
            output[arm].update(AP=float(average_precision_score(y.ravel(),p.ravel())) if y.any() else None,
                               pairs=len(rows),mixed=int(n[1]),positives=int(n[5]))
        return output
    def intervals(rows,d):
        if gaze.PAIRS[d][1]=='KITTI-V2':
            return None
        groups=defaultdict(list)
        for r in rows:
            groups[recording(r['video'])].append(r)
        acc=np.array([[counts(g,a)[0] for a in ARMS] for g in groups.values()])
        draws=np.random.RandomState(0).randint(len(acc),size=(2000,len(acc)))
        agg=acc[draws].sum(1)
        scores=np.divide(agg[:,:,::2],agg[:,:,1::2],out=np.full(agg[:,:,::2].shape,np.nan),
                         where=agg[:,:,1::2]>0)
        sims={}
        for arm in ('BASE','SHAM'):
            diff=scores[:,1]-scores[:,ARMS.index(arm)]
            sims[arm]=[np.quantile(vals[np.isfinite(vals)],[.025,.975]).tolist()
                       if np.isfinite(vals).any() else None for vals in diff.T]
        return dict(clusters=len(acc),keys=['rank','Brier','recall_at_08','FPR_at_08','batch_seconds'],intervals=sims)
    combined=[r for rows in by.values() for r in rows]
    pooled=result(combined)
    a,b,s=(pooled[arm] for arm in ('REVIEW','BASE','SHAM'))
    gate=dict(rank=min(a['rank']-b['rank'],a['rank']-s['rank'])>=.03,
              brier=a['Brier']<min(b['Brier'],s['Brier']),false_positive=a['FPR_at_08']<=b['FPR_at_08'],
              forward=a['batch_seconds']<=1.1*b['batch_seconds'])
    output=dict(scope={d:result(rows) for d,rows in by.items()},pooled=pooled,gate=gate,
                bootstrap={d:intervals(rows,d) for d,rows in by.items()},sealed_prediction_sha=sha(p),
                teacher_calls=2*len(ARMS)*len(combined),cases=dict(by),
                worker_proof={f:read(Path(f)) for f in master['lanes']},GT_open_attempts=0)
    write(PUBLIC/(NAME+'.json'),output)
    metrics=('pairs','mixed','rank','Brier','recall_at_08','FPR_at_08','AP','batch_seconds')
    lines=[[d,arm,*[r[m] for m in metrics]] for d,stats in [*output['scope'].items(),('合计',pooled)]
           for arm,r in stats.items()]
    report=['# 同次冻结前向的层间视觉重读检验',
            f'晋级 {all(gate.values())}。本次覆盖 {len(master["units"])} 个方向–视频、{len(combined)} 对真实候选，实际冻结教师调用 {output["teacher_calls"]} 次。预测先封存，生成 GT 打开 0。',
            table(['方向','方法','候选对','一真一假','配对正确率','Brier','高置信召回','高置信误确认率','AP','批次墙钟'],lines),
            '每臂使用完全相同的双视野像素、原问题、候选与冻结参数。只有 REVIEW 与 SHAM 在同一后层的最后一个文本 token 上加入等规模偏置。各臂两候选批次交替执行。',
            'KitTI-V2 仅报告点值。Dance 和 SportsMOT 的方向级视频聚类区间、评测封存与实际成本见机器文件。',
            f'[固定口径]({NAME}_PROTOCOL.md) · [逐地址报告和收据]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print('REVIEW RESULT',pooled,gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','launch','worker','evaluation'))
    parser.add_argument('arg',nargs='?')
    args=parser.parse_args()
    if args.phase=='launch':
        launch(set(args.arg.split(',')) if args.arg else set())
    elif args.phase=='worker':
        worker(args.arg)
    else:
        globals()[args.phase]()
