"""Score ordered, repeated and reversed native clips on whole KITTI motion queries."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from transformers.video_utils import VideoMetadata

import a800_face_conjunction_budget as previous

base = previous.parent
gaze, native, official = base.gaze,base.native,base.official
read, write, verify, pin, sha = base.read,base.write,base.verify,base.pin,base.sha
OUT = Path('/dev/shm/face_native_causal_video_20261204')
ARMS = ('IMAGE','VIDEO_ORDER','VIDEO_REPEAT','VIDEO_REVERSE')
OFFSETS = (12,8,4,0)


def indices(obs, kind, plan, qtype, terms):
    row = {(int(t),int(k)):j for j,(t,k) in enumerate(obs)}
    seen = set()
    chosen = []
    for t,event in sorted(plan.items()):
        if len(chosen) >= 24:
            break
        cols = np.flatnonzero(obs[:,0] == t)
        for q in sorted(event['root']):
            if (t,q) in seen or not any(previous.missing_kind(atom) == 'motion_or_heading' for atom in terms[q]):
                continue
            seen.add((t,q))
            available = []
            for j in cols:
                k = int(obs[j,1])
                if kind[j] != qtype[q] or not qtype[q]:
                    continue
                history = [row.get((t-i,k)) for i in range(13)]
                if None in history or not all(kind[h] == kind[j] for h in history):
                    continue
                available.append(dict(k=k,cols=[history[i] for i in OFFSETS]))
            if len(available) >= 2:
                chosen.append(dict(t=t,q=q,candidates=available))
                if len(chosen) >= 24:
                    break
    return chosen


def prepare_unit(job):
    guard = gaze.generation_guard()
    key,entry = job
    p = verify(entry)
    md,obs,_,_,kind,_,_,_ = base.old.inputs(p['before'],p['evidence'])
    text,terms,_,qtype = base.text_bank(md,'KITTI-V2')
    plan = {int(t):row for t,row in p['schedule'].items()}
    lists = indices(obs,kind,plan,qtype,terms)
    cut = np.flatnonzero(obs[:,0] <= (obs[:,0].min()+obs[:,0].max())//2)
    prefix = indices(obs[cut],kind[cut],{t:p for t,p in plan.items() if t <= obs[cut,0].max()},
                     qtype,terms)
    for item in prefix:
        for candidate in item['candidates']:
            candidate['cols'] = [int(cut[i]) for i in candidate['cols']]
    assert prefix == [a for a in lists if a['t'] <= obs[cut,0].max()] and not guard
    path = OUT/'plan'/key/'seal.json'
    write(path,dict(key=key,parent=entry,lists=lists,num=sum(len(x['candidates']) for x in lists),
                    GT_open_attempts=0,prefix=True))
    return key,pin(path)


def prepare():
    p = base.OUT/'plan.json'
    ref = read(p)
    assert not ref['GT_open_attempts']
    jobs = [(k,v) for k,v in ref['units'].items() if k[:2] in ('C2','C5')]
    with ProcessPoolExecutor(8) as pool:
        tasks = dict(pool.map(prepare_unit,jobs))
    assert len(tasks) == 8 and sum(verify(s)['num'] for s in tasks.values()) > 0
    write(OUT/'plan.json',dict(units=tasks,sources=dict(map(pin,(p,OUT/'PROTOCOL.md'))),GT_open_attempts=0))
    print('SEALED NATIVE VIDEO PILOT', {k:[len(verify(s)['lists']),verify(s)['num']] for k,s in tasks.items()},flush=True)


@torch.inference_mode()
def score(backend, prompts, pixels, arm):
    if arm=='IMAGE':
        captures=backend.forward([[f[-1]] for f in pixels],prompts)
        assert all(r['visual_tokens']==100 for r in captures)
        return captures
    clips = []
    for frames in pixels:
        v = frames if arm=='VIDEO_ORDER' else frames[::-1] if arm=='VIDEO_REVERSE' else [frames[-1]]*4
        clips.append(np.stack([np.asarray(im.resize((224,224),Image.Resampling.LANCZOS)) for im in v]))
    backend.capture=[]
    processor = backend.processor
    messages = [[dict(role='user',content=[dict(type='video'),dict(type='text',text=text)])]
                for text in prompts]
    templates = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert all(s.count(processor.video_token)==1 for s in templates)
    metadata = [VideoMetadata(total_num_frames=4, fps=2.5, frames_indices=[0,1,2,3])
                for _ in templates]
    pack = processor(text=templates, videos=clips, video_metadata=metadata,
                     do_sample_frames=False, do_resize=False, padding=True, return_tensors='pt').to(backend.device)
    assert pack['video_grid_thw'].tolist()==[[2,14,14]]*len(clips)
    assert not any(k in pack for k in ('pixel_values','image_grid_thw'))
    torch.cuda.synchronize(backend.device)
    start = perf_counter()
    backend.model(**pack)
    torch.cuda.synchronize(backend.device)
    elapsed=perf_counter()-start
    backend.check_versions()
    assert len(backend.capture)==len(prompts)
    for r in backend.capture:
        assert r['visual_tokens']==98
        r.update(batch_forward_seconds=elapsed, batch_size=len(prompts),
                 allocated_peak_bytes=torch.cuda.max_memory_allocated(backend.device))
    return backend.capture


def acquire(stamp, teacher, guard):
    p = verify(stamp)
    key = p['key']
    f = OUT/'answers'/key/'seal.json'
    if f.exists():
        f0=read(f)
        assert f0['plan']==list(stamp)
        verify(f0['scores'])
        return pin(f)
    parent = verify(p['parent'])
    md,obs,_,_,_,_,_,_ = base.old.inputs(parent['before'],parent['evidence'])
    video = md['videos'][key.split('/')[1]]
    text = [u['query_text'] for u in md['episodes']]
    boxes = np.array([s.split(',')[2:6] for s in video['lines']],float)
    path = Path(video['image_root'])
    ref = teacher.prompts['official_single']
    backend = teacher.backend
    result = []
    costs = defaultdict(Counter)
    begin=perf_counter()
    for item in p['lists']:
        t,q = item['t'],item['q']
        clip=[]
        for offset in OFFSETS:
            with Image.open(path/f'{t-offset:06d}.png') as im:
                clip.append(im.convert('RGB'))
        row = []
        for start in range(0,len(item['candidates']),4):
            batch = item['candidates'][start:start+4]
            prompts,pixels = [],[]
            for r in batch:
                assert obs[r['cols'],0].tolist()==[t-i for i in OFFSETS] and all(obs[r['cols'],1]==r['k'])
                x,y,w,h=boxes[r['cols'][-1]]
                cx,cy=(x+w/2)/clip[-1].width,(y+h/2)/clip[-1].height
                prompts.append(ref.format(coord=f'{cx:.3f} {cy:.3f}',sentence=text[q]))
                pixels.append([backend.upstream['crop_with_margin'](im,boxes[j],.2,None,8).resize((320,320))
                               for im,j in zip(clip,r['cols'],strict=True)])
            answers={}
            shift=len(result)%len(ARMS)
            for arm in ARMS[shift:]+ARMS[:shift]:
                started=perf_counter()
                a=score(backend,prompts,pixels,arm)
                answers[arm]=a
                costs[arm].update(forward_sec=a[0]['batch_forward_seconds'],wall=perf_counter()-started,
                           batches=1,calls=len(a),vision=sum(r['visual_tokens'] for r in a),
                           text=sum(r['language_tokens'] for r in a))
            for i,r in enumerate(batch):
                row.append(dict(**r,sha320=[native.images_sha([im]) for im in pixels[i]],
                                arms={k:a[i] for k,a in answers.items()}))
        result.append(dict(t=t,q=q,candidates=row))
    assert not guard
    file=f.with_name('scores.json')
    write(file,result)
    write(f,dict(key=key,plan=stamp,scores=pin(file),cost=costs,wall=perf_counter()-begin,
                 peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(f)


def worker(dev):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    configure()
    p=read(OUT/'plan.json')
    assignment=read(OUT/'admission.json')
    assert assignment['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                       OUT/f'worker_{dev}.sqlite',pf_mode='FACE_V6')
    outputs={key:acquire(p['units'][key],teacher,guard) for key in assignment['jobs'][dev]}
    f=teacher.close()
    assert f['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA and f['backend_unmodified'] and not guard
    assert not f['cache_hits']
    write(OUT/f'worker_{dev}.json',dict(units=outputs,teacher=f,GT_open_attempts=0))


def launch():
    begin=perf_counter()
    p=read(OUT/'plan.json')
    assert not p['GT_open_attempts'] and all(sha(Path(x))==h for x,h in p['sources'].items())
    resource=native.native.cold.snapshot()
    devices=[g for g,r in sorted(resource.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
             if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert devices
    sizes={k:verify(s)['num'] for k,s in p['units'].items()}
    used=devices[:sum(n>0 for n in sizes.values())]
    jobs={g:[] for g in used}
    load=Counter()
    for k,n in sorted(sizes.items(),key=lambda x:-x[1]):
        if n:
            dev=min(used,key=load.__getitem__)
            jobs[dev].append(k)
            load[dev]+=n
    write(OUT/'admission.json',dict(jobs=jobs,resource=resource,plan=sha(OUT/'plan.json')))
    print('NATIVE VIDEO ADMISSION',jobs,flush=True)
    def run(g):
        with (OUT/f'gpu_{g}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],check=True,stdout=fd,
                           stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(used)) as pool:
        list(pool.map(run,used))
    workers=[pin(OUT/f'worker_{g}.json') for g in used]
    outputs={k:v for e in workers for k,v in verify(e)['units'].items()}
    assert set(outputs)=={k for k,n in sizes.items() if n}
    write(OUT/'before_GT.json',dict(units=outputs,workers=workers,sources=dict(map(pin,(OUT/'plan.json',OUT/'admission.json'))),
                 wall=perf_counter()-begin,GT_open_attempts=0))
    print('SEALED NATIVE VIDEO ANSWERS',len(outputs),flush=True)


def evaluate_unit(stamp):
    from scripts.a800_face_proxy_risk import truth
    root=verify(stamp)
    d,v=root['key'].split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    labels=truth(md,'KITTI-V2',v)
    prev=previous.read(previous.OUT/'tracking'/'before_GT.json')
    current=next(verify(item) for item in prev['units'].items() if item[0].endswith(f'/{d}/{v}/sealed.json'))
    prior=official.fair.source_mask(current['tasks']['MIXED_RSI'],current['pins']['MIXED_RSI'],md)
    effects=defaultdict(Counter)
    out=[]
    for item in verify(root['scores']):
        idx=np.asarray([r['cols'][-1] for r in item['candidates']])
        tracks=np.asarray([r['k'] for r in item['candidates']])
        q=item['q']
        y=labels[q,idx]
        keep=prior[q,idx]
        n=int(keep.sum())
        original=int((keep&y).sum())
        group={a:np.asarray([r['arms'][a]['yes_probability_fp32'] for r in item['candidates']]) for a in ARMS}
        pairs=bool(y.any() and not y.all())
        out.append(dict(t=item['t'],query=q,n=len(y),matches=int(y.sum()),mixed=pairs,k=n,anchor_true=original))
        for arm,p in group.items():
            rec=effects[arm]
            rec.update(lists=1,candidates=len(y),positive=int(y.sum()),
                       squared_error=float(np.square(p-y).sum()),fixed_hits=int(y[np.lexsort((tracks,-p))[:n]].sum()),
                       anchor_hits=original)
            if pairs:
                order=p[y,None]-p[None,~y]
                auc=float(((order>0)+.5*(order==0)).mean())
                rec.update(mixed=1,auroc_sum=auc)
            if arm!='IMAGE':
                rec['changed_p']+=int((np.abs(group['VIDEO_ORDER']-p)>.01).sum())
                rec['abs_delta_sum']+=float(np.abs(group['VIDEO_ORDER']-p).sum())
    return root['key'],effects,out


def evaluate():
    f=OUT/'before_GT.json'
    p=read(f)
    assert not p['GT_open_attempts'] and all(sha(Path(x))==h for x,h in p['sources'].items())
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        groups=list(pool.map(evaluate_unit,p['units'].values()))
    directions=defaultdict(lambda:defaultdict(Counter))
    for key,arms,probe in groups:
        for arm,r in arms.items():
            directions[key[:2]][arm].update(r)

    def metric(data):
        return {a:dict(x,AUROC=x['auroc_sum']/x['mixed'] if x['mixed'] else None,
                                    Brier=x['squared_error']/x['candidates']) for a,x in data.items()}
    output={d:metric(arms) for d,arms in directions.items()}
    comparisons=('VIDEO_REPEAT','VIDEO_REVERSE')
    passed={}
    for d,t in output.items():
        main=t['VIDEO_ORDER']
        passed[d]=(main['mixed']>=20
                   and all(main['AUROC']-t[a]['AUROC']>=.02 and t[a]['Brier']-main['Brier']>=.01
                           for a in comparisons))
    asset={key:verify(stamp) for key,stamp in p['units'].items()}
    total=defaultdict(Counter)
    for x in asset.values():
        for arm,r in x['cost'].items():
            total[arm].update(r)
    expected={c['calls'] for c in total.values()}
    assert len(expected)==1
    assert len({total[a]['vision'] for a in ARMS[1:]})==1
    write(OUT/'RESULT.json',dict(directions=output,by_video={k:metric(r) for k,r,_ in groups},
         list_counts={k:x for k,_,x in groups},passes=passed,pass_all=all(passed.values()),
         cost=total,wall=p['wall'],evaluation_seconds=perf_counter()-start,
         peak=max(x['peak'] for x in asset.values()),source=pin(f),
         main_reference=pin(previous.OUT/'tracking'/'before_GT.json'),official_changes=0))
    print('NATIVE VIDEO DIAGNOSIS',output,passed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','worker','launch','evaluate'))
    parser.add_argument('gpu',nargs='?')
    a=parser.parse_args()
    if a.stage=='worker':
        worker(a.gpu)
    else:
        dict(prepare=prepare,launch=launch,evaluate=evaluate)[a.stage]()
