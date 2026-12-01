"""Stop a frozen native grounding response once it supplies the planned coordinates."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
import json
import os
import re
import subprocess
import sys

from PIL import Image
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_earlier_witness import ROOT, admit, configure_worker
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_native_grounding import BOX_PROMPT, OUT as PARENT, attach, decode, digest, parse
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_native_early_box_20261202'
OUT=PARENT.parent/NAME
PAID=('FULL','EARLY')
MODES=('COUNT_SOURCE','FULL_COUNT','EARLY_COUNT')
COORDS=re.compile(r'"bbox_2d"\s*:\s*\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]')


def completed(raw):
    text=raw.lstrip()
    if text.startswith('```'):
        text=text.partition('\n')[2].lstrip()
    if not text.startswith('['):
        return []
    output=[]
    for m in COORDS.finditer(text):
        x1,y1,x2,y2=map(int,m.groups())
        if not (0<=x1<x2<=1000 and 0<=y1<y2<=1000):
            break
        output.append([x1,y1,x2,y2])
    return output


class CoordinateStop(StoppingCriteria):
    """Only inspect emitted tokens. The visual prompt and causal prefix are shared."""
    def __init__(self,tokenizer,prefix,goal):
        self.tokenizer=tokenizer
        self.prefix=prefix
        self.goal=goal
        self.stopped=False
        self.boxes=[]

    def __call__(self,input_ids,scores,**unused):
        text=self.tokenizer.decode(input_ids[0,self.prefix:].tolist(),skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
        self.boxes=completed(text)
        self.stopped=len(self.boxes)>=self.goal
        return input_ids.new_full((1,),self.stopped,dtype=torch.bool)


def stopped_decode(backend,images,prompt,k):
    processor=backend.processor
    msg=[dict(role='user',content=[*[dict(type='image',image=i) for i in images],dict(type='text',text=prompt)])]
    data=processor.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,
        return_dict=True,return_tensors='pt').to(backend.device)
    ids=data['input_ids']
    visual=int((ids==backend.model.config.image_token_id).sum().item())
    length=ids.shape[-1]
    rule=CoordinateStop(processor.tokenizer,length,k)
    torch.cuda.synchronize(backend.device)
    start=perf_counter()
    with torch.inference_mode():
        seq=backend.model.generate(**data,do_sample=False,max_new_tokens=192,use_cache=True,
                                   stopping_criteria=StoppingCriteriaList([rule]))
    torch.cuda.synchronize(backend.device)
    elapsed=perf_counter()-start
    tokens=seq[0,length:].tolist()
    raw=processor.tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return dict(raw=raw,visual_tokens=visual,input_language_tokens=length-visual,output_tokens=len(tokens),
                seconds=elapsed,allocated_peak_bytes=torch.cuda.max_memory_allocated(backend.device),
                stopped=rule.stopped,boxes=rule.boxes[:k] if rule.stopped else None)


def ranked(r,box,k,w,h):
    coords=r.get('boxes')
    if coords is None:
        try:
            coords=parse(r['raw'],'BOX_DUAL',len(box))
        except ValueError:
            coords=[]
    ass=sorted(attach(coords,box,(w,h)),key=lambda x:(-x[2],x[1]))
    retained=[j for _,j,_ in ass]
    selected=set(retained)
    retained.extend(i for i in range(len(box)) if i not in selected)
    return sorted(retained[:k])


def contract():
    t='```json\n[{"bbox_2d":[10,21,88,93]'
    assert completed(t)==[[10,21,88,93]]
    assert completed(t[:-1])==[]
    assert completed('[{"bbox_2d":[10,21,9,93]}')==[]
    assert completed('preamble '+t)==[]
    assert ranked({'raw':'', 'boxes':[[10,21,88,93]]},[[50,50,9,10],[1,2.1,7.8,7.2]],1,100,100)==[1]
    print('validated stopping on coordinates before redundant labels and exact matched count',flush=True)


def inputs():
    base=PARENT/'before_GT.json'
    p=PARENT/'plan.json'
    seal=read(base)
    assert seal['plan']==file_sha(p) and not seal['GT_open_attempts']
    result=[]
    for a in read(p)['rows']:
        path=PARENT/'answers'/f"{a['index']:03}.json"
        assert file_sha(path)==seal['answers'][str(path)]
        record=read(path)
        c=record['results']['COUNT_DUAL']
        assert not record['GT_open_attempts']
        result.append(dict(row=a,k=len(c['selected']),valid=c['valid'],count_seconds=c['seconds'],
                           prior=record['results']['BOX_DUAL']))
    assert len(result)==88 and sum(x['k']>0 and x['valid'] for x in result)==41
    return base,result


def worker(shard):
    configure_worker()
    guard=generation_guard()
    base,rows=inputs()
    file=OUT/'gpu.json'
    job=read(file)
    assert file_sha(base)==job['base']
    teacher=PeripheralFovealTeacher(ROOT,[],OUT/f'worker{shard}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    backend.pre_hook.remove()
    backend.post_hook.remove()
    pins={}
    for i in job['groups'][shard]:
        entry=rows[i]
        a=entry['row']
        k=entry['k']
        assert entry['valid'] and k>0 and i==a['index']
        image=Path(a['image'])
        assert file_sha(image)==a['image_sha']
        with Image.open(image) as original:
            frame=original.convert('RGB')
        scene=frame.copy()
        scene.thumbnail((672,672),Image.Resampling.BICUBIC)
        box=a['boxes'][a['tracks'].index(a['track'])]
        patch=backend.upstream['crop_with_margin'](frame,box,.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
        images=[scene,patch]
        immutable=entry['prior']
        prompt=BOX_PROMPT.format(query=json.dumps(a['text']))
        assert images_sha(images)==immutable['image_sha'] and digest(prompt)==immutable['prompt_sha']
        path=OUT/'answers'/f'{i:03}.json'
        saved=read(path)['answers'] if path.exists() else {}
        for mode in PAID[i%2:]+PAID[:i%2]:
            if mode in saved:
                assert saved[mode]['pixel_sha']==immutable['image_sha'] and saved[mode]['prompt_sha']==immutable['prompt_sha']
                continue
            r=decode(backend,images,prompt,192) if mode=='FULL' else stopped_decode(backend,images,prompt,k)
            assert r['visual_tokens']==immutable['visual_tokens']
            r.update(selected=ranked(r,a['boxes'],k,*frame.size),weight=backend.weight_sha,frame=a['frame'],
                     pixel_sha=immutable['image_sha'],prompt_sha=immutable['prompt_sha'])
            saved[mode]=r
            atomic_json(path,dict(answers=saved,GT_open_attempts=len(guard),index=i))
        assert not guard and len({len(z['selected']) for z in saved.values()}|{k})==1
        pins[str(path)]=file_sha(path)
        print(i,k,saved['FULL']['output_tokens'],saved['EARLY']['output_tokens'],flush=True)
    proof=backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(OUT/f'worker_{shard}.json',dict(files=pins,proof=proof,plan=file_sha(file),GT_open_attempts=0))


def launch():
    guard=generation_guard()
    source,rows=inputs()
    path=OUT/'gpu.json'
    planned=[r['row']['index'] for r in rows if r['valid'] and r['k']]
    if not path.exists():
        cards,snapshot=admit()
        if not cards:
            raise RuntimeError('A800 admission requires 25 GB free')
        gpus=cards[:2]
        groups=[planned[i::len(gpus)] for i in range(len(gpus))]
        atomic_json(path,dict(devices=gpus,groups=groups,base=file_sha(source),snapshot=snapshot,limit=.16))
    job=read(path)
    assert job['base']==file_sha(source) and sorted(sum(job['groups'],[]))==planned
    jobs=[(i,gpu) for i,gpu in enumerate(job['devices']) if not (OUT/f'worker_{i}.json').exists()]
    if jobs:
        safe,_=admit()
        assert all(gpu in safe for _,gpu in jobs)

        def run(item):
            i,gpu=item
            with (OUT/f'worker_{i}.log').open('a') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_native_early_box','worker',str(i)],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    files={}
    worker_paths=[OUT/f'worker_{i}.json' for i in range(len(job['devices']))]
    for w in worker_paths:
        a=read(w)
        assert a['plan']==file_sha(path) and a['proof']['frozen_parameters_unchanged'] and not a['GT_open_attempts']
        files.update(a['files'])
    assert not guard and len(files)==41
    atomic_json(OUT/'before_GT.json',dict(files=files,source=file_sha(source),layout=file_sha(path),
                        wall=max(w.stat().st_mtime for w in worker_paths)-path.stat().st_mtime,GT_open_attempts=0))
    print('sealed 41 matched full and early real outputs',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    seal=read(p)
    source,rows=inputs()
    assert seal['source']==file_sha(source) and not seal['GT_open_attempts']
    stats=defaultdict(Counter)
    costs=defaultdict(Counter)
    cache={}
    stop=Counter()
    check=[]
    identical_lists=0
    for z in rows:
        a=z['row']
        d,v,t=a['direction'],a['video'],a['target']
        k=z['k']
        original=list(range(k))
        count_source={m:original for m in MODES}
        if z['valid'] and k>0:
            r=OUT/'answers'/f"{a['index']:03}.json"
            assert file_sha(r)==seal['files'][str(r)]
            pair=read(r)['answers']
            f,e=[pair[b] for b in PAID]
            prefix=f['raw'].startswith(e['raw'])
            identical_lists+=int(f['selected']==e['selected'])
            stop[d]+=int(e['stopped'])
            check.append([d,a['index'],e['stopped'],prefix,f['output_tokens'],e['output_tokens']])
            for m,res in pair.items():
                assert res['weight']==EXPECTED_WEIGHT_SHA and res['frame']==a['frame'] and len(res['selected'])==k
                count_source[m+'_COUNT']=res['selected']
                c=costs[d,m]
                c.update(calls=1,visual=res['visual_tokens'],out=res['output_tokens'],secs=res['seconds'])
                c['peak']=max(c['peak'],res['allocated_peak_bytes']/2**30)
        costs[d,'COUNT']['secs']+=z['count_seconds']
        if (t,v) not in cache:
            meta=subset_metadata(t,v)
            cache[t,v]=({r['expression_id']:i for i,r in enumerate(meta['episodes'])},truth(meta,t,v))
        q,labels=cache[t,v]
        y=labels[q[a['query']],a['rows']]
        n=int(y.sum())
        for m,c in count_source.items():
            hits=int(y[c].sum())
            f1=2*hits/(k+n) if k+n else 1.
            stats[d,m].update(lists=1,f1=f1,hits=hits,true=n,selected=k,empty_fp=int(n==0 and k>0))
    cols=['方向','策略','列表数','F1','真匹配','可匹配真行','预测数','空名单误选']
    values=[[d,m,x['lists'],x['f1']/x['lists'],x['hits'],x['true'],x['selected'],x['empty_fp']] for (d,m),x in sorted(stats.items())]
    assert len(check)==41
    diff={d:[(stats[d,m]['f1']-stats[d,'COUNT_SOURCE']['f1'])/stats[d,m]['lists'] for m in MODES[1:]] for d in sorted({row[0] for row in stats})}
    full,early=[mean(a[i] for a in diff.values()) for i in range(2)]
    sums={m:sum(v['secs'] for (d,k),v in costs.items() if k==m) for m in (*PAID,'COUNT')}
    ratio=sums['FULL']/sums['EARLY']
    broken=sum(bool(st and not prefix) for _,_,st,prefix,_,_ in check)
    passed=early>=.03 and early>=.8*full and all(diff[d][1]>0 for d in ('C2','C5')) and ratio>=2 and broken==0
    ledger=[[d,m,*[x[k] for k in ('calls','visual','out','secs','peak')]] for (d,m),x in sorted(costs.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=values,deltas=diff,mean=[full,early],cost=ledger,seconds=sums,
        relative=ratio,prefix_disagreement=broken,identical_lists=identical_lists,stops=stop,check=check,
        passed=passed,seal=file_sha(p),GT_open_attempts=0,wall=seal['wall']))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 检测到完整坐标就停止生成',
        f'对同一固定人数的 88 个列表评估。41 个非空测量地址上实测 {len(check)*2} 次，'
        f'{sum(stop.values())} 次提前停止，{broken} 次提前停止不符合完整文本前缀。晋升{"通过" if passed else "未通过"}。',
        f'逐列表核对后，{len(check)} 个实测名单中 {identical_lists} 个完全一致，另 {len(check)-identical_lists} 个选人不同。',
        f'完整和提前停相对原计数名单的 F1 分别变化 {full:+.4f}、{early:+.4f}。'
        f'同卡配对的累计定位时间为 {sums["FULL"]:.2f}、{sums["EARLY"]:.2f} 秒，定位阶段提速 {ratio:.2f} 倍。'
        f'另有原计数 {sums["COUNT"]:.2f} 秒。把原计数与新定位相加仅用于预算比较。',
        table(cols,values),
        table(['方向','完整−计数','停机−计数'],[[d,*g] for d,g in sorted(diff.items())]),
        table(['方向','阶段','新调用','视觉 token','输出 token','模型秒','峰值 GiB'],ledger),
        '各对同 GPU 同提示同像素。输入只含当前帧，目标 GT 由独立评测进程读取。生成 GT 打开 0。'
        '停止规则使用固定的已预测人数，保留 MOT 框与 ID。所有结果仍属于开发列表，模型秒不代表完整追踪墙钟。',
        '[登记](face_native_early_box_protocol_20261202.md) · [机器表](face_native_early_box_20261202.json)',
    ])+'\n')
    print('paired tokens, score and cost:',len(check),sum(stop.values()),broken,full,early,ratio,passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    worker(a.index) if a.phase=='worker' else globals()[a.phase]()
