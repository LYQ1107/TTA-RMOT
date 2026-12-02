"""Check exact Qwen3-VL within-frame visual reuse on existing F25 requests."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
import os

import numpy as np
import torch

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, images_sha
from scripts import a800_face_persistence_allocation_pilot as measured
from scripts.a800_face_reply_mediation import route
from scripts.a800_face_measurement_tables import table

NAME='face_batch_visual_reuse_20261203'
OUT=measured.OUT.with_name(NAME)
read,sha,write,gaze=measured.read,measured.sha,measured.write,measured.gaze
PUBLIC=measured.PUBLIC


def duplicate_groups(images):
    unique=[]
    address={}
    inverse=[]
    for i,hash_ in enumerate(images):
        if hash_ not in address:
            address[hash_]=len(unique)
            unique.append(i)
        inverse.append(address[hash_])
    return unique,inverse


def encode_unique(original, pixels, grid, unique, inverse, merge, *, verify=False):
    sizes=grid.prod(-1).tolist()
    assert sum(sizes)==len(pixels) and len(sizes)==len(inverse)
    cuts=np.cumsum([0,*sizes]).tolist()
    pieces=[pixels[i:j] for i,j in zip(cuts[:-1],cuts[1:],strict=True)]
    if verify:
        for i,representative in enumerate(inverse):
            assert torch.equal(grid[i],grid[unique[representative]])
            assert torch.equal(pieces[i],pieces[unique[representative]])
    selected=grid[unique]
    features,deep=original(torch.cat([pieces[i] for i in unique]),selected)
    token_counts=[sizes[i]//merge**2 for i in unique]
    restored=[]
    for layer in deep:
        chunks=layer.split(token_counts)
        restored.append(torch.cat([chunks[i] for i in inverse]))
    return tuple(features[i] for i in inverse),restored


def contract():
    keys=['a','a','b','a','c','b']
    unique,inverse=duplicate_groups(keys)
    assert unique==[0,2,4] and inverse==[0,0,1,0,2,1]
    grid=torch.tensor([[1,2,2],[1,2,2],[1,4,2],[1,2,2],[1,2,4],[1,4,2]])
    x=torch.cat([torch.full((int(n),2),ord(k)) for n,k in zip(grid.prod(-1),keys,strict=True)])
    def synthetic(pix,gr):
        rows=pix.split(gr.prod(-1).tolist())
        embeds=tuple(z[::4] for z in rows)
        ordered=torch.cat(embeds)
        return embeds,[ordered+i for i in range(3)]
    restored,deep=encode_unique(synthetic,x,grid,unique,inverse,2,verify=True)
    expected,deep_original=synthetic(x,grid)
    assert all(torch.equal(a,b) for a,b in zip(restored,expected,strict=True))
    assert all(torch.equal(a,b) for a,b in zip(deep,deep_original,strict=True))
    print('PASS arbitrary image-grid sizes, position order and DeepStack reconstruction',flush=True)


def prepare():
    guard=gaze.generation_guard()
    book=measured.archive.full.independent.OUT/'before_GT.json'
    sources=read(book)
    assert not sources['GT_open_attempts']
    counts={}
    for path,pin in sources['units'].items():
        src=Path(path)/'sealed.json'
        assert sha(src)==pin
        r=read(src)
        z=Path(r['book'])
        assert sha(z)==r['answers_sha'] and not r['GT_open_attempts']
        direction=Path(path).parent.name
        count=counts.setdefault(direction,Counter())
        count['videos']+=1
        for group in measured.batches(read(z)).values():
            options=[(route(a),a['track_id']) for a in group]
            images=lambda a:1 if a[0]=='FOVEAL_CLEAN' else 2
            total=sum(images(x) for x in options)
            count['images']+=total
            count['possible_repeats']+=total-sum(images(x) for x in set(options))
    items=[]
    sample=measured.OUT/'plan.json'
    for p in read(sample)['units']:
        c=p['case']
        bank=Path(p['book'])
        assert sha(bank)==p['inputs'][str(bank)]
        selected=[]
        for f,rows in measured.batches(read(bank)).items():
            locations={(route(a),a['track_id']) for a in rows}
            if len(locations)<len(rows):
                selected.append(f)
            if len(selected)==4:
                break
        items.append(dict(case=c,frames=selected,book=str(bank),pin=sha(bank)))
    assert len(items)==12 and sum(n['videos'] for n in counts.values())==148 and not guard
    write(OUT/'plan.json',dict(source=sha(book),sample=sha(sample),counts=counts,units=items,GT_open_attempts=0))
    print('plan frames by unit',[(p['case']['pair'],p['case']['evaluated_video'],len(p['frames'])) for p in items],flush=True)


def benchmark(client,rows,frame):
    raw=[{k:a[k] for k in measured.KEYS} for a in rows]
    prepared=[client.prepare(a) for a in raw]
    image_sets=[a[1] for a in prepared]
    texts=[a[2] for a in prepared]
    assert all(max(a[3]['clip']['causal_frames'])<=frame for a in prepared)
    image_hash=[images_sha([im]) for ims in image_sets for im in ims]
    unique,inverse=duplicate_groups(image_hash)
    archive_matched=sum(a[0]==b['key'] for a,b in zip(prepared,rows,strict=True))
    if len(unique)==len(image_hash):
        return dict(frame=frame,images=len(image_hash),unique=len(unique),same_archived_keys=archive_matched)
    backend=client.backend
    inner=backend.model.model
    original=inner.get_image_features
    merge=inner.visual.spatial_merge_size
    tally={}
    verified=False
    def shared(px, image_grid_thw):
        nonlocal verified
        if not verified:
            tally['source_image_patches']=image_grid_thw.prod(-1).tolist()
        out=encode_unique(original,px,image_grid_thw,unique,inverse,merge,verify=not verified)
        verified=True
        return out
    def sample(is_shared):
        if is_shared:
            with patch.object(inner,'get_image_features',shared):
                result=backend.forward(image_sets,texts)
        else:
            result=backend.forward(image_sets,texts)
        p=[[x[k] for k in ('yes_logit','no_logit','yes_probability')] for x in result]
        return p,result[0]['batch_forward_seconds'],sum(x['visual_tokens'] for x in result)
    original_run=sample(False)
    reused_run=sample(True)
    values={'original':[],'reuse':[]}
    feature_tokens=sum(tally['source_image_patches'][i]//merge**2 for i in unique)
    for rep in range(3):
        for name in (('original','reuse') if rep%2==0 else ('reuse','original')):
            values[name].append(sample(name=='reuse'))
    assert all(t==original_run[2] for v in values.values() for _,_,t in v)
    reference=np.asarray(original_run[0])
    original_max=max(float(np.max(np.abs(np.asarray(x)-reference))) for x,_,_ in values['original'])
    alternate_max=max([float(np.max(np.abs(np.asarray(x)-reference))) for x,_,_ in values['reuse']]
                       +[float(np.max(np.abs(np.asarray(reused_run[0])-reference)))])
    return dict(frame=frame,images=len(image_hash),unique=len(unique),batch=len(raw),same_archived_keys=archive_matched,
                route=[a[3]['clip']['route'] for a in prepared],render_hashes=image_hash,
                vision_tokens=original_run[2],physical_vision_tokens=feature_tokens,
                original_max_error=original_max,changed_max_error=alternate_max,
                times={n:[z[1] for z in v] for n,v in values.items()},
                yes_signs_same=all(np.array_equal(np.asarray(x)[:,2]>=.5,reference[:,2]>=.5) for x,_,_ in values['reuse']))


def run(*,output=OUT,measure=benchmark):
    from scripts.a800_face_causal_pareto_kd import configure
    from scripts.a800_face_causal_cold import snapshot
    from scripts.a800_face_prefix_pilot import ROOT

    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    head=snapshot()[gpu]
    configure()
    guard=gaze.generation_guard()
    path=OUT/'plan.json'
    plan=read(path)
    assert plan['sample']==sha(measured.OUT/'plan.json') and not plan['GT_open_attempts']
    client=None
    out={}
    start=perf_counter()
    for item in plan['units']:
        c=item['case']
        d,t,v=c['pair'],c['target'],c['evaluated_video']
        root=Path(item['book'])
        assert sha(root)==item['pin']
        frames=set(item['frames'])
        bank=gaze.subset_metadata(t,v)['videos'][v]
        groups=measured.batches(read(root))
        obs=defaultdict(list)
        for (frame,track),line in zip(bank['observations'],bank['lines'],strict=True):
            obs[frame].append(dict(frame_id=frame,track_id=track,bbox_xywh=list(map(float,line.split(',')[2:6]))))
        past=[]
        spec=dict(target=t,video_id=v,image_root=bank['image_root'],observations=past,image_offset=0,
                  extension='.jpg' if t=='SportsMOT' else '.png',delta={'Dance':2,'KITTI-V2':1,'SportsMOT':3}[t])
        data=[]
        for f,records in sorted(obs.items()):
            if not frames or f>max(frames):
                break
            past.extend(records)
            if f not in frames:
                continue
            if client is None:
                client=PeripheralFovealTeacher(ROOT,[spec],output/'isolated.sqlite',pf_mode='FACE_V6')
            else:
                client.set_videos([spec])
            data.append(measure(client,groups[f],f))
        assert len(data)==len(frames)
        out[d+'/'+v]=data
        print(d,v,len(data),'batches',flush=True)
    proof=client.close()
    assert not guard and proof['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and proof['backend_unmodified']
    write(output/'sealed.json',dict(input=sha(path),units=out,GPU=gpu,device_start=head,device_end=snapshot()[gpu],
                                seconds=perf_counter()-start,GT_open_attempts=0,checkpoint=proof))


def report():
    p=OUT/'sealed.json'
    z=read(p)
    plan=read(OUT/'plan.json')
    assert z['input']==sha(OUT/'plan.json') and not z['GT_open_attempts']
    rows=[]
    checks=[]
    for unit,records in z['units'].items():
        data=[x for x in records if x['unique']<x['images']]
        if not data:
            rows.append([unit,len(records),0,0,0,0,0,'—','—','—','—'])
            continue
        checks.extend(data)
        mid=[sum(median(x['times'][f]) for x in data) for f in ('original','reuse')]
        rows.append([unit,len(records),len(data),sum(x['images'] for x in data),sum(x['unique'] for x in data),
            sum(x['vision_tokens'] for x in data),sum(x['physical_vision_tokens'] for x in data),
            max(x['changed_max_error'] for x in data),*mid,mid[0]/mid[1]])
    exact=bool(checks and all(x['changed_max_error']==0 and x['original_max_error']==0 for x in checks))
    times=[sum(median(x['times'][k]) for x in checks) for k in ('original','reuse')]
    value=PUBLIC/NAME
    write(value.with_suffix('.json'),dict(seal=sha(p),exact=exact,rows=rows,full_eligible=plan['counts'],
         exact_batches=len(checks),timing_sums=times,GPU=z['GPU'],GT_open_attempts=0,
         stable_binary_decisions=sum(x['yes_signs_same'] for x in checks)))
    full=[(d,a['videos'],a['images'],a['possible_repeats'],a['possible_repeats']/a['images'])
          for d,a in sorted(plan['counts'].items())]
    value.with_suffix('.md').write_text('\n\n'.join((
        '# 冻结视觉编码复用的实际等价性',
        f'真实重复渲染批次共 {len(checks)}，原 logits 与概率严格复现为 {exact}。'
        f'A800 {z["GPU"]} 上复用了同批相同图像视觉编码及各 DeepStack 层。'
        '文本逐条计算，实际语义问答数与逻辑视觉 token 一致。零训练、零生成 GT 打开和零答复缓存命中。',
        table(['方向视频','潜在重复批','实际复用批','逻辑图像','编码图像','逻辑视觉 token','编码视觉 token',
               '最大绝对分差','原始秒','复用秒','倍数'],rows),
        table(['方向','完整视频','原图像调用','潜在重复','比例'],full),
        '全量潜力按原同帧同轨同路由统计。测速使用预先固定的重复批次和热模型，保留正反执行次序及验收日志。'
        '耗时含处理器和模型前向，按批中位数累加。原图流式吞吐仍需全量计时。',
        f'[预登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print('accepted',exact,len(checks),times,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','prepare','run','report'))
    globals()[p.parse_args().phase]()
