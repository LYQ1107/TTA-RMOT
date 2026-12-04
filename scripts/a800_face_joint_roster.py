"""Ask for a joint roster over two fully rendered foveal candidates at equal visual cost."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_double_clean as pair

OUT = pair.OUT.with_name('face_joint_roster_20261204')
METHODS = ('OLD','OLD_FIXED','DOUBLE_NATIVE','DOUBLE_FIXED','DOUBLE_RANK',
           'JOINT_NATIVE','JOINT_FIXED','JOINT_RANK')
ORDER = ('neither','first only','second only','both')
LETTERS = 'ABCD'
gaze,official,ledger = pair.gaze,pair.official,pair.ledger
read,write,pin,verify = pair.read,pair.write,pair.pin,pair.verify
images_sha = pair.backend_code.images_sha


def assignment(number):
    return bool(number%2), tuple((i+number//2)%4 for i in range(4))


def prompt(query, code):
    names = '; '.join(f'{letter} {ORDER[i]}' for letter,i in zip(LETTERS,code,strict=True))
    return (f'Images 1–2 show candidate 1; images 3–4 show candidate 2, each with scene, '
            f'trail and detail. Which candidates in the scene fit "{query}"? {names}. One letter.')


def restore(values, swap, code):
    p = np.zeros_like(values)
    p[:,list(code)] = values
    return p[:,[0,2,1,3]] if swap else p


def marginals(p):
    return p[...,1]+p[...,3], p[...,2]+p[...,3]


def contract():
    for n in range(8):
        swap,code = assignment(n)
        for k in range(4):
            canonical = 3-k if swap and k in (1,2) else k
            letter = np.eye(4)[[code.index(canonical)]]
            ans = restore(letter,swap,code)
            np.testing.assert_array_equal(ans,np.eye(4)[[k]])
            a,b = marginals(ans)
            assert 2*int(b[0])+int(a[0])==k
    assert len({assignment(n) for n in range(8)})==8
    pair.contract()
    print('PASS all four states and balanced physical / code permutations',flush=True)


def project(backend, hidden, letters):
    import torch

    head = backend.model.get_output_embeddings()
    weights = head.weight[letters].float()
    bias = None if head.bias is None else head.bias[letters].float()
    return torch.nn.functional.linear(hidden.float(),weights,bias).softmax(-1).cpu().numpy()


def scores(backend, images, prompts, letters, audit):
    import torch

    core = backend.model
    code = pair.backend_code
    with torch.inference_mode():
        visual,rows,bind = code.joint.encode_views(backend,images,prompts)
        trunk = code.joint.ref.common(rows)
        data = bind(rows[0][:trunk])
        assert int((data['input_ids']==core.config.image_token_id).sum())==visual
        prefix = core.model(**data,use_cache=True)
        lengths = [len(row)-trunk for row in rows]
        span = max(lengths)
        ids = data['input_ids'].new_full((len(rows),span),backend.processor.tokenizer.pad_token_id)
        mask = ids.new_ones((len(rows),trunk+span))
        pos = ids.new_zeros((3,len(rows),span))
        for i,(row,n) in enumerate(zip(rows,lengths,strict=True)):
            ids[i,:n] = ids.new_tensor(row[trunk:])
            mask[i,trunk+n:] = 0
            model_input = bind(row)
            rope,_ = core.model.get_rope_index(model_input['input_ids'],image_grid_thw=data['image_grid_thw'])
            pos[:,i,:n] = rope[:,0,trunk:]
        cache = prefix.past_key_values
        cache.batch_repeat_interleave(len(rows))
        steps = torch.arange(trunk,trunk+span,device=ids.device)
        hidden = core.model(input_ids=ids,attention_mask=mask,position_ids=pos,cache_position=steps,
                            past_key_values=cache,use_cache=True).last_hidden_state
        z = hidden[torch.arange(len(rows),device=ids.device),ids.new_tensor(lengths)-1]
        p = project(backend,z,letters)
        work = trunk+sum(lengths)-visual
        delta = []
        if audit:
            proc = backend.processor
            proc.tokenizer.padding_side = 'left'
            turns = [[dict(role='user',content=[*[dict(type='image',image=x) for x in images],
                                                dict(type='text',text=q)])] for q in prompts]
            independent = proc.apply_chat_template(turns,tokenize=True,add_generation_prompt=True,
                            return_dict=True,return_tensors='pt',padding=True).to(backend.device)
            assert int((independent['input_ids']==core.config.image_token_id).sum())==visual*len(prompts)
            z_ref = core.model(**independent,use_cache=False).last_hidden_state[:,-1]
            delta = np.abs(p-project(backend,z_ref,letters)).ravel().tolist()
        torch.cuda.synchronize()
    return p,visual,work,delta


def record(key,pointer,teacher):

    tick = perf_counter()
    unit = verify(pointer)
    parent = verify(unit['parent'])
    plan = verify(parent['plan'])
    _,md,obs,_,_,_,_,fps,_,_,_ = pair.parent.setup(key,plan['basis'])
    v = key.split('/')[1]
    vid = md['videos'][v]
    xy = np.asarray([x.split(',')[2:6] for x in vid['lines']],float)
    tracks = pair.focus.lifetime.tracks(obs)
    tok = teacher.backend.processor.tokenizer
    tokens = [tok.encode(s,add_special_tokens=False) for s in LETTERS]
    assert all(len(x)==1 for x in tokens) and len({x[0] for x in tokens})==4
    letters = [x[0] for x in tokens]
    notes, paid, parity = [], Counter(), []
    for i,old in enumerate(unit['records']):
        t,a,b = (old[k] for k in ('t','old','new'))
        fp = Path(vid['image_root'])/f'{t:06d}.png'
        lo = perf_counter()
        with Image.open(fp) as raw:
            im = raw.convert('RGB')
        first,_,hi = pair.parent.views_for(im,xy,tracks[a],t,obs,fps)
        second,_,lo_times = pair.parent.views_for(im,xy,tracks[b],t,obs,fps)
        assert images_sha(first)==old['hash_old'] and images_sha(second)==old['hash_new']
        assert max(hi)==max(lo_times)==t and min(hi+lo_times)>=t-fps
        paid['render'] += perf_counter()-lo
        exchange,code = assignment(i)
        images = second+first if exchange else first+second
        prompts = [prompt(md['episodes'][j]['query_text'],code) for j in old['queries']]
        lo = perf_counter()
        p,visual,language,audit = scores(teacher.backend,images,prompts,letters,i<2)
        paid['model_seconds'] += perf_counter()-lo
        assert visual==old['expense']['visual']==256 and p.shape==(8,4)
        p = restore(p,exchange,code)
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1.)
        parity.extend(audit)
        paid.update(forward=1,model_calls=2,visual=visual,language=language,old_language=old['expense']['language'],
                    answers=len(p),audit_answers=len(audit)//4)
        notes.append(dict(t=t,slot=old['slot'],old=a,new=b,queries=old['queries'],
                          p=p.tolist(),swap=exchange,code=code,hash_old=old['hash_old'],hash_new=old['hash_new'],
                          visual=visual,language=language,old_language=old['expense']['language']))
        teacher.backend.check_versions()
    paid['wall'] = perf_counter()-tick
    path = OUT/'evidence'/key/'sealed.json'
    write(path,dict(key=key,source=pointer,notes=notes,cost=paid,parity=parity,GT_open_attempts=0))
    return pin(path)


def worker(gpu):
    import torch
    from scripts.a800_face_causal_pareto_kd import configure

    source = pair.OUT/'evidence.json'
    plan = read(OUT/'admission.json')
    assert plan['source']==list(pin(source))
    guard = gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    code = pair.backend_code
    teacher = code.native.IncrementalTeacher(code.native.cold.kd.ROOT,[],OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    s = read(source)
    units = {k:record(k,s['units'][k],teacher) for k in plan['jobs'][gpu]}
    audit = teacher.close()
    assert not guard and not audit['cache_hits'] and audit['backend_unmodified']
    assert audit['teacher_weight_sha256']==code.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{gpu}.json',dict(units=units,teacher=audit,GT_open_attempts=0,
          peak=torch.cuda.max_memory_allocated()))


def launch():
    tick = perf_counter()
    source = pair.OUT/'evidence.json'
    a = read(source)
    assert not a['GT_open_attempts']
    samples = {k:len(verify(v)['records']) for k,v in a['units'].items()}
    gpu = pair.backend_code.native.cold.snapshot()
    selected = [k for k,r in sorted(gpu.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
                if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    n = dict.fromkeys(selected,0)
    jobs = defaultdict(list)
    for k in sorted(samples,key=lambda k:(-samples[k],k)):
        g = min(n,key=n.__getitem__)
        jobs[g].append(k)
        n[g]+=samples[k]
    write(OUT/'admission.json',dict(jobs=jobs,source=pin(source),resources=gpu,memory_fraction=.22))
    print('ADMITTED',n,flush=True)

    def call(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_joint_roster','worker',str(g)],
                 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(call,jobs))
    reports = [pin(OUT/f'worker_{g}.json') for g in jobs]
    units,paid,p99 = {},Counter(),[]
    for s in reports:
        x = verify(s)
        assert not x['GT_open_attempts']
        units.update(x['units'])
        for s in x['units'].values():
            u = verify(s)
            assert not u['GT_open_attempts']
            paid.update(u['cost'])
            p99.extend(u['parity'])
    assert set(units)==set(samples) and paid['forward']==642 and paid['visual']==a['cost']['visual']
    assert np.quantile(p99,.99)<=.075
    write(OUT/'evidence.json',dict(units=units,paid=paid,workers=reports,
                p99=float(np.quantile(p99,.99)),wall=perf_counter()-tick,GT_open_attempts=0))
    print('SEALED JOINT ANSWERS',dict(paid),flush=True)


def decode_unit(job):
    s,baseline = job
    guard = gaze.generation_guard()
    r,cur = verify(s),verify(baseline)
    key = r['key']
    d,v = key.split('/')
    existing = verify(r['source'])
    assert cur['key']==key and cur['audit']['source']==r['source']
    prior = verify(existing['parent'])
    plan = verify(prior['plan'])
    _,md,obs,base,raw,attrs,_,fps,books,roots,mid = pair.parent.setup(key,plan['basis'])
    found = {(x['t'],x['slot']):x for x in r['notes']}
    edges = defaultdict(list)
    tape = []
    for old in plan['schedules']['SPREAD']:
        t,a,q = old['t'],old['source_k'],old['queries']
        if old['moved']:
            row = found[t,old['slot']]
            b = row['new']
            assert row['queries']==q and b==old['k'] and a==row['old']
            p = np.asarray(row['p'])
            y0,y1 = marginals(p)
            tape.extend((t,j,b,float(prob)) for j,prob in zip(q,y1,strict=True))
            for j, pr in zip(q,p,strict=True):
                gap = np.log(max(pr[1],1e-8))-np.log(max(pr[2],1e-8))
                if pr[1]+pr[2]>=.5 and abs(gap)>=np.log(2.):
                    strong,weak = (a,b) if gap>0 else (b,a)
                    edges[t].append((-abs(float(gap)),j,strong,weak))
        else:
            y0 = pair.focus.scores(books['focus'][t,a])['FOCUS_VCD']
        tape.extend((t,j,a,float(prob)) for j,prob in zip(q,y0,strict=True))
    assert len(found)==sum(x['moved'] for x in plan['schedules']['SPREAD'])
    cut = obs[:,0]<=mid
    def decode(ix,trim):
        used = [x for x in tape if not trim or x[0]<=mid]
        native,fixed = pair.parent.readout(obs[ix],base[:,ix],raw[:,ix],roots,attrs,fps,used)
        ranked,swaps = pair.change_rank(obs[ix],fixed,roots,edges)
        return dict(JOINT_NATIVE=native,JOINT_FIXED=fixed,JOINT_RANK=ranked),swaps
    full,events = decode(slice(None),False)
    early,before = decode(cut,True)
    assert before==[x for x in events if x[0]<=mid]
    out = OUT/'tracking'/'masks'/key
    base_task = cur['tasks']['BASE']
    tasks = {a:cur['tasks'][a] for a in ('BASE','OLD','OLD_FIXED','DOUBLE_NATIVE','DOUBLE_FIXED','DOUBLE_RANK')}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=cur['pins']['BASE'])
    for a,x in full.items():
        np.testing.assert_array_equal(x[:,cut],early[a])
        tasks[a] = official.compact.save_mask(out/a,md,x.ravel(),card,a,base_task)
    assert not guard
    return official.seal(out,dict(key=key,tasks=tasks,audit=dict(source=s,costs=r['cost'],swap_rows=events,
          counts=dict(swaps=len(events),qualified=sum(map(len,edges.values()))),prefix=True)))


def generate():
    tick = perf_counter()
    guard = gaze.generation_guard()
    src = OUT/'evidence.json'
    before = pair.OUT/'tracking'/'before_GT.json'
    p = read(src)
    ref = ledger.sources(before)
    assert not p['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(decode_unit,[(s,ref[k]) for k,s in p['units'].items()]))
    assert len(units)==8 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=units,totals=dict(videos=8,queries=1724),
             sources=dict(map(pin,(src,before,OUT/'PROTOCOL.md'))),seconds=perf_counter()-tick,GT_open_attempts=0))


def evaluate():
    ledger.canonical_oracle()
    folder = OUT/'tracking'
    r = official.evaluate(folder,methods=METHODS,expected_units=8,
                          comparisons=[('JOINT_NATIVE','DOUBLE_NATIVE'),('JOINT_RANK','DOUBLE_RANK')],
                          aggregate_existing=(folder/'official_receipts.json').exists())
    native = r['metrics']['native']
    gate = all(m['JOINT_NATIVE']['HOTA']>max(m[a]['HOTA'] for a in ('OLD','DOUBLE_NATIVE'))
               and m['JOINT_RANK']['HOTA']>max(m[a]['HOTA'] for a in ('OLD_FIXED','DOUBLE_RANK'))
               for m in native.values())
    print('OFFICIAL',{d:{a:m['HOTA'] for a,m in t.items()} for d,t in native.items()},gate,flush=True)
    write(OUT/'RESULT.json',dict(result=r,gate=gate,predictions=pin(folder/'before_GT.json')))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','launch','worker','generate','evaluate'))
    parser.add_argument('gpu',nargs='?')
    args = parser.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
