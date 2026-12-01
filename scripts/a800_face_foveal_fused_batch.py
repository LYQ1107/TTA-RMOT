"""Benchmark complete multimodal batches of real foveal crops."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from scripts import a800_face_shared_region as shared
from scripts.a800_face_true_crop_cache import OUT as SOURCE, encode_many
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_count_full_clock import OUT as CLOCK


NAME='face_foveal_fused_batch_20261202'
OUT=SOURCE.parent/NAME
ARMS=('REF','FUSE','PACK_FUSE')


def left_pad(sequences, pad):
    length=max(map(len,sequences))
    return ([[pad]*(length-len(s))+s for s in sequences],
            [[0]*(length-len(s))+[1]*len(s) for s in sequences])


def contract():
    ids,mask=left_pad([[3,7,12],[4,5],[6,2,1,3]],99)
    assert ids==[[99,3,7,12],[99,99,4,5],[6,2,1,3]]
    assert mask==[[0,1,1,1],[0,0,1,1],[1,1,1,1]]
    assert [j[-1] for j in ids]==[12,5,3]
    assert [[v for v,m in zip(s,b,strict=True) if m] for s,b in zip(ids,mask,strict=True)]==[
        [3,7,12],[4,5],[6,2,1,3]]
    print('verified joint left-padding and prompt/answer order',flush=True)


def complete_batch(backend, first, regions, prompts):
    proc=backend.processor
    tok=proc.tokenizer
    model=backend.model.model
    sequences=[]
    grids=[]
    tokens=[]
    depth=[[] for _ in first.deep]
    a=len(first.tokens)
    queries=[len(q) for q in prompts]
    for region,group in zip(regions,prompts,strict=True):
        b=len(region.tokens)
        for p in group:
            start,sep,end=p.split(proc.image_token)
            text=start+proc.image_token*a+sep+proc.image_token*b+end
            seq=tok.encode(text,add_special_tokens=False)
            assert seq.count(backend.model.config.image_token_id)==a+b
            sequences.append(seq)
        n=len(group)
        grids.append(torch.cat((first.grid,region.grid)).repeat(n,1))
        tokens.append(torch.cat((first.tokens,region.tokens)).repeat(n,1))
        for output,x,y in zip(depth,first.deep,region.deep,strict=True):
            output.append(torch.cat((x,y)).repeat(n,1))
    id_rows,mask_rows=left_pad(sequences,tok.pad_token_id)
    ids=first.grid.new_tensor(id_rows)
    mask=first.grid.new_tensor(mask_rows)
    visual=torch.cat(tokens)
    emb=model.get_input_embeddings()(ids)
    image_mask,_=model.get_placeholder_mask(ids,emb,image_features=visual)
    emb=emb.masked_scatter(image_mask,visual.to(emb))
    positions,_=model.get_rope_index(ids,torch.cat(grids),attention_mask=mask)
    hidden=model.language_model(inputs_embeds=emb,position_ids=positions,attention_mask=mask,use_cache=False,
        visual_pos_masks=image_mask[...,0],deepstack_visual_embeds=[torch.cat(items) for items in depth]).last_hidden_state
    z=backend.model.lm_head(hidden[:,-1,:])[:,[backend.yes_id,backend.no_id]].float()
    values=z[:,0]-z[:,1]
    logical=sum(map(len,sequences))
    info=dict(total_tokens=logical,pad_tokens=ids.numel()-logical,
              visual_tokens=len(visual),max_batch=len(sequences))
    return [x.tolist() for x in values.split(queries)], info


@torch.inference_mode()
def measure(teacher,row,known,verify):
    b=teacher.backend
    sync=lambda:shared.synchronize(b)
    p=Path(row['image'])
    assert shared.file_sha(p)==row['image_sha']
    with Image.open(p) as f:
        im=f.convert('RGB')
    coords=shared.clip_xyxy(row['boxes'],*im.size)/np.asarray(im.size*2)
    queries=[q['text'] for q in row['queries']]
    shift=row['i']%len(ARMS)
    out={}
    layout_check=None
    for arm in ARMS[shift:]+ARMS[:shift]:
        start=sync()
        scene=shared.encode(b,shared.resize(im,448))
        clues=[shared.prompts_for(b,queries,(x[:2]+x[2:])*.5) for x in coords]
        crops=[b.upstream['crop_with_margin'](im,box,.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
               for box in row['boxes']]
        encode_step=4 if arm=='PACK_FUSE' else 1
        regions=[r for lo in range(0,len(crops),encode_step) for r in encode_many(b,crops[lo:lo+encode_step])]
        encoded=sync()
        step=1 if arm=='REF' else 4
        values=[]
        lm=Counter()
        for lo in range(0,len(crops),step):
            answers,counts=complete_batch(b,scene,regions[lo:lo+step],clues[lo:lo+step])
            values.extend(answers)
            lm.update({k:v for k,v in counts.items() if k!='max_batch'})
            lm['max_batch']=max(lm['max_batch'],counts['max_batch'])
        finish=sync()
        out[arm]=dict(margins=values,visual_and_cpu=encoded-start,language=finish-encoded,seconds=finish-start,
                      vision_calls=1+ceil(len(crops)/encode_step),language_calls=ceil(len(crops)/step),
                      tower_tokens=len(scene.tokens)+sum(len(r.tokens) for r in regions),**lm)
        assert np.isfinite(values).all()
        if arm=='REF' and verify:
            native=shared.embed_and_answer(b,scene,regions[0],clues[0])[0]
            layout_check=float(np.max(np.abs(np.array(native)-values[0])))
            assert layout_check==0,layout_check
    base=np.array(out['REF']['margins'])
    gap=float(np.max(np.abs(base-known['arms']['REF']['margins'])))
    assert gap<=.35,gap
    for arm in ARMS[1:]:
        assert all(out[arm][k]==out['REF'][k] for k in ('visual_tokens','total_tokens','tower_tokens'))
    return out,gap,layout_check


def work(shard):
    shared.configure_worker()
    guard=shared.generation_guard()
    p,src,rows=shared.inputs()
    prev=SOURCE/'before_GT.json'
    pinned=shared.read(prev)
    assert pinned['plan']==shared.file_sha(p) and not pinned['GT_open_attempts']
    g=OUT/'admission.json'
    job=shared.read(g)
    assert job['plan']==shared.file_sha(p) and job['prior']==shared.file_sha(src)
    t=shared.PeripheralFovealTeacher(shared.ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    b=t.backend
    b.pre_hook.remove()
    b.post_hook.remove()
    receipts={}
    check=True
    for i in job['shards'][shard]:
        addr=SOURCE/'answers'/f'{i:03}.json'
        orig=shared.file_sha(addr)
        assert pinned['files'][str(addr)]==orig
        dest=OUT/'answers'/f'{i:03}.json'
        if dest.exists():
            z=shared.read(dest)
            assert z['parent']==orig and z['i']==i and not z['GT_open_attempts']
            receipts[str(dest)]=shared.file_sha(dest)
            continue
        row=rows[i]
        past=shared.read(addr)
        assert past['i']==i and not past['GT_open_attempts']
        data,gap,layout=measure(t,row,past,check)
        check=False
        score={m:np.array(z['margins']) for m,z in data.items()}
        selectors={}
        for d in row['directions']:
            selectors[d]=[{m:shared.indices(a[:,q],row['track_ids'],len(r['parent'][d]))
                            for m,a in score.items()} for q,r in enumerate(row['queries'])]
        assert not guard
        shared.atomic_json(dest,dict(i=i,arms=data,predictions=selectors,archived_error=gap,parent=orig,
                 check=layout,weight=b.weight_sha,peak=torch.cuda.max_memory_allocated(b.device),GT_open_attempts=0))
        receipts[str(dest)]=shared.file_sha(dest)
        print(i,row['target'],row['video'],*[(m,round(data[m]['seconds'],3)) for m in ARMS],flush=True)
    proof=b.seal_frozen()
    t.close()
    assert not guard
    shared.atomic_json(OUT/f'worker_{shard}.json',dict(proof=proof,admission=shared.file_sha(g),files=receipts,
                                                       GT_open_attempts=0))


def clock():
    guard=shared.generation_guard()
    p=CLOCK/'before_GT.json'
    z=shared.read(p)
    assert not z['GT_open_attempts'] and z['calls']==14038 and len(z['units'])==148
    hist=defaultdict(Counter)
    for name,h in z['units'].items():
        fname=Path(name)
        assert shared.file_sha(fname)==h
        unit=shared.read(fname)
        log=Path(unit['journal'])
        assert shared.file_sha(log)==unit['journal_sha'] and not unit['GT_open_attempts']
        frames=Counter()
        for event in shared.read(log):
            assert max(event['causal_frames'])<=event['frame_id']
            frames[event['frame_id']]+=1
        hist[unit['direction']].update(frames.values())
    assert not guard
    def count(d,h):
        return [d,sum(h.values()),sum(n*c for n,c in h.items()),h[1],
                sum(n*c for n,c in h.items() if n>=8),sum(n*c for n,c in h.items() if n>=16),
                sum(ceil(n/4)*c for n,c in h.items()),sum(ceil(n/16)*c for n,c in h.items())]
    total=Counter()
    for h in hist.values():
        total.update(h)
    raw=[count(d,h) for d,h in sorted(hist.items())]+[count('总计',total)]
    assert raw[-1][2]==z['calls']
    shared.atomic_json(OUT/'batch_capacity.json',dict(hist=hist,rows=raw,source=shared.file_sha(p),GT_open_attempts=0))
    print('real address capacity',raw[-1],flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p,s,rows=shared.inputs()
    a=OUT/'before_GT.json'
    pin=shared.read(a)
    assert not pin['GT_open_attempts'] and pin['plan']==shared.file_sha(p) and pin['src']==shared.file_sha(s)
    scarcity=shared.read(OUT/'batch_capacity.json')
    assert not scarcity['GT_open_attempts']
    stage,errors,metrics=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    labels={}
    checks,details,replayed=[],[],[]
    for r in rows:
        i,t,v=r['i'],r['target'],r['video']
        f=OUT/'answers'/f'{i:03}.json'
        assert pin['files'][str(f)]==shared.file_sha(f)
        z=shared.read(f)
        assert not z['GT_open_attempts'] and z['weight']==shared.EXPECTED_WEIGHT_SHA
        replayed.append(z['archived_error'])
        if z['check'] is not None:
            checks.append(z['check'])
        ref=np.array(z['arms']['REF']['margins'])
        for m,ev in z['arms'].items():
            c=stage[t,m]
            c.update({k:x for k,x in ev.items() if k not in ('margins','max_batch')})
            c['max_batch']=max(c['max_batch'],ev['max_batch'])
            c['worker_peak']=max(c['worker_peak'],z['peak']/2**30)
            x=np.array(ev['margins'])
            diff=np.abs(expit(x)-expit(ref))
            e=errors[t,m]
            e.update(n=ref.size,abs=float(diff.sum()),flips=int(((ref>0)!=(x>0)).sum()))
            e['max_logit_error']=max(e['max_logit_error'],float(np.abs(x-ref).max()))
        if (t,v) not in labels:
            data=shared.subset_metadata(t,v)
            seq={q['expression_id']:i for i,q in enumerate(data['episodes'])}
            labels[t,v]=(seq,truth(data,t,v))
        ids,y=labels[t,v]
        for d,chosen in z['predictions'].items():
            for j,q in enumerate(r['queries']):
                subset=y[ids[q['q']],r['candidate_rows']]
                k=len(q['parent'][d])
                active=0<k<len(subset)
                n=int(subset.sum())
                hits={}
                for m,ix in chosen[j].items():
                    assert len(ix)==k
                    hit=int(subset[ix].sum())
                    metrics[d,m].update(n=1,active=int(active),tp=hit,tp_active=hit if active else 0,
                                        changed=int(ix!=chosen[j]['REF']),F1=2*hit/(n+k) if active else 0)
                    hits[m]=hit
                details.append(dict(i=i,d=d,q=q['q'],active=active,k=k,n=n,hits=hits))
    totals={}
    for m in ARMS[1:]:
        changes={d:metrics[d,m]['F1']/metrics[d,m]['active']-metrics[d,'REF']['F1']/metrics[d,'REF']['active']
                 for d in shared.PAIRS}
        speed=sum(z['seconds'] for (_,a),z in stage.items() if a=='REF')/sum(
            z['seconds'] for (_,a),z in stage.items() if a==m)
        n=sum(z['n'] for (_,a),z in errors.items() if a==m)
        mae=sum(z['abs'] for (_,a),z in errors.items() if a==m)/n
        flip=sum(z['flips'] for (_,a),z in errors.items() if a==m)/n
        totals[m]=dict(delta=changes,speed=speed,probability_mae=mae,flip=flip,
                       pass_gate=speed>=1.5 and min(changes.values())>=-.005 and mae<=.005 and flip<=.01)
    costs=('vision_calls','language_calls','max_batch','tower_tokens','visual_tokens','total_tokens','pad_tokens',
           'visual_and_cpu','language','seconds','worker_peak')
    cost=[[t,m,*[z[k] for k in costs]] for (t,m),z in sorted(stage.items())]
    validation=[[t,m,z['n'],z['abs']/z['n'],z['flips'],z['max_logit_error']] for (t,m),z in sorted(errors.items())]
    fields=('n','active','tp','tp_active','changed')
    matches=[[d,m,*[z[x] for x in fields],z['F1']/z['active']] for (d,m),z in sorted(metrics.items())]
    shared.atomic_json(PUBLIC/(NAME+'.json'),dict(total=totals,cost=cost,validation=validation,matches=matches,
        clock=scarcity,detail=details,checks=checks,reference_error=max(replayed),GT_open_attempts=0,
        seal=shared.file_sha(a),wall=pin['wall']))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 同帧完整语言批与真裁剪',
        f'原 REF 与封存基准的最大 logit 差 {max(replayed):.4f}。所有 86 帧、688 个列表先封存再评测。'
        f'正常调度、三臂及模型加载共 {pin["wall"]:.2f} 秒。',
        table(['模式','子路径提速','概率 MAE','二元翻转率','最差 F1 差','六向平均 F1 差','准入'],
              [[m,e['speed'],e['probability_mae'],e['flip'],min(e['delta'].values()),
                mean(e['delta'].values()),'通过' if e['pass_gate'] else '未通过'] for m,e in totals.items()]),
        table(['方向','模式','列表','可换名单','全命中','可换命中','名单改变','等人数 F1'],matches),
        table(['目标','模式','核验数','概率 MAE','翻转数','最大 logit 差'],validation),
        table(['目标','模式','塔调用','语言调用','最大物理批','塔 token','语言视觉 token','非填充词元总数',
               '填充词元','视觉和输入秒','语言秒','累计教师秒','工作器峰 GiB'],cost),
        table(['方向','付费帧','问题','单问题帧','8+ 帧内问题','16+ 帧内问题','理想4批调用','理想16批调用'],
              scarcity['rows']),
        '真实时钟表是组批上界。它暂把同一帧的请求全视作已发出，实际状态可能有先后依赖。'
        '此项为原像素候选级 DEV 对照，固定当前帧的逻辑输入，无缓存、零 GT 生成。'
        '候选批物理宽度 4/16，实测不能替代正式 batch_size=4 的整视频端到端结果。',
        '[登记](face_foveal_fused_batch_protocol_20261202.md) · [机器全表](face_foveal_fused_batch_20261202.json)',
    ])+'\n')
    print(totals,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','clock','launch','worker','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    if a.phase=='launch':
        shared.launch(OUT,'scripts.a800_face_foveal_fused_batch')
    elif a.phase=='worker':
        work(a.index)
    else:
        globals()[a.phase]()
