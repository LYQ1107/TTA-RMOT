"""Read a shared wardrobe state from one frozen teacher crop at the original vision cost."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import string
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import softmax
from scipy.stats import rankdata

from scripts import a800_face_dance_garment_parts as parts
from scripts import a800_face_dance_wardrobe_count as wardrobe
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_state_observation_20261203'
OUT = parts.OUT.with_name(NAME)
read, sha, write, gaze = parts.read, parts.sha, parts.write, parts.gaze
ARMS = ('PART','STATE')


def descriptions(queries):
    matrix = wardrobe.wardrobe(queries)
    states = []
    for bits in matrix:
        support = np.flatnonzero(bits)
        if not len(support):
            states.append('Other or not clear enough')
            continue
        q = max(support,key=lambda j:bool(wardrobe.TOP.search(queries[j]) and
                                         'tshirt' in queries[j].replace('-','').replace(' ','').lower()))
        text = queries[q]
        all_one = wardrobe.ALL.search(text)
        if all_one:
            color = all_one[1]
            states.append(f'{color} upper and lower clothing')
        else:
            upper,lower = (reg.search(text)[0].lower() for reg in (wardrobe.TOP,wardrobe.BOTTOM))
            if 'tshirt' in upper.replace('-','').replace(' ',''):
                upper = upper.split(' ',1)[0]+' T-shirt'
            elif any(other[q] and other.sum()>bits.sum() for other in matrix):
                upper += ' other than a T-shirt'
            states.append(upper+' and '+lower)
    assert len(set(states))==len(matrix) and len(matrix)<=len(string.ascii_uppercase)
    return matrix,states


def report_probabilities(logits, permutation, matrix):
    canonical = np.asarray(logits)[np.argsort(permutation)]
    return canonical,softmax(canonical)@matrix


def contract():
    queries = ['white T-shirt and black pants','white shirt and black pants',
               'person dressed all in brown']
    matrix,menu = descriptions(queries)
    assert any('other than a T-shirt' in x for x in menu)
    code = np.array([3,2,1,0])
    matching = np.flatnonzero(matrix[:,0])[0]
    logits = np.where(code==matching,20.,0.)
    z,p = report_probabilities(logits,code,matrix)
    assert z[matching]==20. and p[0]>.99 and p[0]<=p[1] and p[2]<.01
    print('PASS disjoint wardrobe states, non-match option, alias support and permutation',flush=True)


def plan():
    guard = gaze.generation_guard()
    contract()
    units,statements,known = defaultdict(list),{},set()
    pins = {}
    sizes = {}
    for group,root in [('initial',parts.OUT),('confirmation',parts.OUT.with_name(parts.NAME+'_CONFIRM'))]:
        master = root/'before_GT.json'
        source = root/'plan.json'
        proof = read(master)
        assert not proof['GT_open_attempts'] and sha(source)==proof['plan'] and len(proof['outputs'])==25
        pins[str(master)] = sha(master)
        previous = read(source)
        sizes[group] = previous['total']
        for v,rows in previous['cases'].items():
            for row in rows:
                address=(v,row['t'],row['track'],row['q'])
                assert address not in known
                known.add(address)
                units[v].append(dict(row,group=group))
    assert len(units)==25 and len(known)==920 and sizes==dict(initial=246,confirmation=674)
    for v,rows in units.items():
        texts = [q['query_text'] for q in gaze.subset_metadata('Dance',v)['episodes']]
        matrix,menu = descriptions(texts)
        assert len(matrix)==18 and len(texts)==17
        statements[v] = dict(matrix=matrix.tolist(),menu=menu)
        for row in rows:
            assert texts[row['q']]==row['text']
            seed = int(sha256(f"{v}/{row['t']}/{row['track']}/{row['q']}/state".encode()).hexdigest()[:8],16)
            row['state_order'] = np.random.RandomState(seed).permutation(len(matrix)).tolist()
    assert not guard
    p = OUT/'plan.json'
    data = dict(cases=units,statements=statements,pins=pins,GT_open_attempts=0)
    if p.exists():
        assert read(p)==data
    else:
        write(p,data)
    print('REGISTERED',len(known),'paired factual addresses on',len(units),'videos',flush=True)


def worker(slot):
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
    from flex_uda.teacher.decompose_inputs import images_sha
    import torch

    guard = gaze.generation_guard()
    parts.configure_worker()
    plan = OUT/'plan.json'
    schedule = read(plan)
    assigned = read(OUT/'admission.json')
    assert assigned['plan']==sha(plan) and not schedule['GT_open_attempts']
    p = read(OUT/'admission.json')['shards'][slot]
    started = perf_counter()
    teacher = PeripheralFovealTeacher(wardrobe.archive.ROOT,[],OUT/f'worker_{slot}.sqlite',pf_mode='FACE_V6')
    backend = teacher.backend
    assert backend.weight_sha==EXPECTED_WEIGHT_SHA
    n = len(next(iter(schedule['statements'].values()))['matrix'])
    labels = string.ascii_uppercase[:n]
    ids = [backend.processor.tokenizer.encode(c,add_special_tokens=False) for c in labels]
    assert all(len(z)==1 for z in ids)
    ids = [z[0] for z in ids]
    captured = []

    def collect(module,args,kwargs,output):
        full = output.logits[:,-1].detach().float()
        allowed = full[:,ids]
        normal = (allowed.logsumexp(1)-full.logsumexp(1)).exp()
        captured.extend(zip(allowed.cpu().tolist(),normal.cpu().tolist(),strict=True))

    hook = backend.model.register_forward_hook(collect,with_kwargs=True)
    receipts = {}
    for j,v in enumerate(p):
        dest = OUT/'answers'/(v+'.json')
        rows = schedule['cases'][v]
        if dest.exists():
            z = read(dest)
            assert not z['GT_open_attempts'] and z['plan']==assigned['plan'] and len(z['rows'])==len(rows)
            receipts[str(dest)] = sha(dest)
            continue
        result = []
        vocabulary = schedule['statements'][v]
        matrix,menu = np.array(vocabulary['matrix'],dtype=bool),vocabulary['menu']
        for m in range(0,len(rows),4):
            batch = rows[m:m+4]
            inputs,part,state,pixel = [],[],[],[]
            for row in batch:
                pixels = Path(row['image'])
                assert sha(pixels)==row['image_sha']
                with Image.open(pixels) as original:
                    frame=original.convert('RGB')
                crop = backend.upstream['crop_with_margin'](frame,row['box'],.2,None,8)
                assert crop is not None
                crop = crop.resize((320,320))
                inputs.append([crop])
                pixel.append(images_sha([crop]))
                _,t = parts.prompts(row,frame.width,frame.height,teacher.prompts['official_single'])
                part.append(t)
                choices = ' '.join(f'{letter}: {menu[k]}.' for letter,k in zip(labels,row['state_order'],strict=True))
                state.append('Look only at the central person. Which one outfit describes this person? '
                             + choices+' Answer with one letter only.')
            prompts = dict(PART=part,STATE=state)
            signals = {}
            for arm in (ARMS if (j+m//4)%2==0 else ARMS[::-1]):
                captured.clear()
                values = backend.forward(inputs,prompts[arm])
                output = []
                for row,ans,(logits,mass) in zip(batch,values,captured,strict=True):
                    assert ans['visual_tokens']==100 and ans['batch_size']==len(batch)
                    assert ans['frozen_weight_sha256']==backend.weight_sha
                    if arm=='PART':
                        take = np.argsort(row['permutation'])
                        z = np.array(logits[:4])[take]
                        output.append(dict(ans,logits=z.tolist(),probability=float(softmax(z)[3])))
                    else:
                        z, marginal = report_probabilities(logits,row['state_order'],matrix)
                        output.append(dict(ans,logits=z.tolist(),probability=float(marginal[row['q']]),
                                           complete=marginal.tolist(),allowed_mass=mass))
                signals[arm]=output
            for i,row in enumerate(batch):
                result.append(dict(q=row['q'],frame=row['t'],track=row['track'],group=row['group'],
                                   pixel_sha=pixel[i],arms={a:signals[a][i] for a in ARMS}))
        assert not guard
        write(dest,dict(plan=assigned['plan'],rows=result,GT_open_attempts=0))
        receipts[str(dest)]=sha(dest)
        print(v,len(result),'paired',flush=True)
    hook.remove()
    proof = backend.seal_frozen()
    assert proof['frozen_parameters_unchanged'] and not guard
    write(OUT/f'worker_{slot}.json',dict(files=receipts,proof=proof,wall=perf_counter()-started,GT_open_attempts=0))


def launch():
    guard = gaze.generation_guard()
    registry=OUT/'plan.json'
    schedule=read(registry)
    devices,inventory=parts.admit()
    assert devices and not schedule['GT_open_attempts']
    path=OUT/'admission.json'
    if not path.exists():
        shards=[[] for _ in devices]
        loads=np.zeros(len(devices))
        for v in sorted(schedule['cases'],key=lambda r:-len(schedule['cases'][r])):
            i=int(loads.argmin())
            shards[i].append(v)
            loads[i]+=len(schedule['cases'][v])
        write(path,dict(shards=shards,gpus=devices,inventory=inventory,plan=sha(registry),GT_open_attempts=0))
    plan=read(path)
    assert plan['plan']==sha(registry) and not plan['GT_open_attempts']
    pending=[(i,g) for i,g in enumerate(plan['gpus']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(g in devices for _,g in pending)
    tick=perf_counter()

    def run(job):
        i,g=job
        with (OUT/f'worker_{i}.log').open('a') as output:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_dance_state_observation','worker',str(i)],
                           stdout=output,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))

    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,pending))
    outputs,workers={},{}
    for i in range(len(plan['gpus'])):
        path=OUT/f'worker_{i}.json'
        z=read(path)
        assert not z['GT_open_attempts'] and z['proof']['frozen_parameters_unchanged']
        outputs.update(z['files'])
        workers[str(path)]=sha(path)
    assert len(outputs)==25 and not guard
    write(OUT/'before_GT.json',dict(outputs=outputs,workers=workers,plan=sha(registry),wall=perf_counter()-tick,
                                  gpus=plan['gpus'],GT_open_attempts=0))
    print('SEALED',len(outputs),'videos on',plan['gpus'],flush=True)


def evaluate():
    from scripts.a800_face_dance_scene_switch_report import label_presence

    before=OUT/'before_GT.json'
    seal=read(before)
    assert not seal['GT_open_attempts'] and seal['plan']==sha(OUT/'plan.json')
    assert all(sha(Path(p))==h for p,h in (seal['outputs']|seal['workers']).items())
    rows=[]
    for p in sorted(seal['outputs']):
        source=read(Path(p))
        assert source['plan']==seal['plan'] and not source['GT_open_attempts']
        v=Path(p).stem
        md=gaze.subset_metadata('Dance',v)
        _,_,truth=label_presence(md,v)
        index={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
        for r in source['rows']:
            label=truth[:,index[r['frame'],r['track']]]
            rows.append(dict(r,video=v,truth=label.tolist()))
    assert len(rows)==920
    originally_billed={(r['video'],r['frame'],r['track'],r['q']) for r in rows}
    names=('initial','confirmation','all')
    output={}
    for group in names:
        group_rows=[r for r in rows if group=='all' or r['group']==group]
        y=np.array([r['truth'][r['q']] for r in group_rows])
        n=int(y.sum())
        assert n>0
        p={a:np.array([r['arms'][a]['probability'] for r in group_rows]) for a in ARMS}
        result={}
        for a in ARMS:
            positive=p[a]>=.5
            raw=[r['arms'][a] for r in group_rows]
            result[a]=dict(n=len(y),positive=n,brier=float(np.mean((p[a]-y)**2)),
                           auc=float((rankdata(p[a])[y].sum()-n*(n+1)/2)/(n*(len(y)-n))),
                           tp=int((y&positive).sum()),fp=int((~y&positive).sum()),recall=float(positive[y].mean()),
                           image_tokens=sum(r['visual_tokens'] for r in raw),
                           language_tokens=sum(r['language_tokens'] for r in raw),
                           forward_seconds=sum(r['batch_forward_seconds']/r['batch_size'] for r in raw),
                           peak_GiB=max(r['allocated_peak_bytes'] for r in raw)/1024**3)
        errors=(p['STATE']-y)**2-(p['PART']-y)**2
        by_video=defaultdict(list)
        extras={}
        for r,error in zip(group_rows,errors,strict=True):
            by_video[r['video']].append(error)
            for q,z in enumerate(r['arms']['STATE']['complete']):
                key=r['video'],r['frame'],r['track'],q
                if z>=.5 and key not in originally_billed:
                    extras[key]=r['truth'][q]
        videos=sorted(by_video)
        stats=np.array([[sum(by_video[v]),len(by_video[v])] for v in videos])
        draws=np.random.RandomState(0).randint(len(videos),size=(2000,len(videos)))
        estimates=stats[draws].sum(axis=1)
        lohi=np.quantile(estimates[:,0]/estimates[:,1],[.025,.975]).tolist()
        extra_true=sum(extras.values())
        output[group]=dict(scores=result,delta=float(errors.mean()),ci95=lohi,
                           true_elsewhere=extra_true,false_elsewhere=len(extras)-extra_true,
                           state_allowed_mass=float(np.mean([r['arms']['STATE']['allowed_mass'] for r in group_rows])))
    overall=output['all']
    score=overall['scores']
    gate=bool(overall['delta']<=0 and score['STATE']['recall']>=score['PART']['recall']-.05
              and overall['true_elsewhere']>overall['false_elsewhere'])
    report=dict(results=output,pass_gate=gate,GT_open_attempts=0,source=sha(before),gpus=seal['gpus'],wall=seal['wall'])
    write(parts.PUBLIC/(NAME+'.json'),report)
    fields=('n','positive','brier','auc','tp','fp','recall','image_tokens','language_tokens','forward_seconds','peak_GiB')
    lines=['# 单次中央凹视觉观察的完整服装状态',
           '同一裁剪同一视觉预算，比较单句分部件答复与一次覆盖所有表达的状态答复。' +
           ('达到预登记观测准入。' if gate else '未达到预登记观测准入。'),
           table(['分组','控臂',*fields],[[g,a,*[v[k] for k in fields]] for g,z in output.items()
                                      for a,v in z['scores'].items()]),
           table(['分组','原地址 Brier 差','95% 录像区间','未问地址新增真匹配','未问地址误肯定','允许标签总概率'],
                 [[g,z['delta'],ci(z['ci95']),z['true_elsewhere'],z['false_elsewhere'],z['state_allowed_mass']]
                  for g,z in output.items()]),
           '新增行以录像、帧、物理轨迹、表达去重并排除前述所有原付费地址。GT 只在全部答复封存后独立归因。'
           '结果为已用于开发的 25 个录像，一次调用仍为同一个 320 裁剪和 100 视觉 token。所有原标签次序按地址哈希固定。'
           '没有新的追踪预测或 HOTA 值。',
           f'运行卡 {seal["gpus"]}，任务墙钟 {seal["wall"]:.2f} 秒，生成 GT 打开次数 0。',
           f'输入、输出及冻结模型证明存于 `{OUT}`。']
    (parts.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    print('STATE',output,'GATE',gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('contract','plan','launch','worker','evaluate'))
    parser.add_argument('slot',type=int,nargs='?')
    args=parser.parse_args()
    if args.stage=='worker':
        worker(args.slot)
    else:
        globals()[args.stage]()
