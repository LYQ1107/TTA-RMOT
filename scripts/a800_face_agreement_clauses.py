"""Compare whole and factored observations on sustained, previously unchecked agreement."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import re
from time import perf_counter

import numpy as np
from scipy.special import softmax

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_entry_budget as clock
from scripts import a800_face_kitti_clause_probe as kitti
from scripts import a800_face_raw_reuse as raw
from scripts import a800_face_sports_clear_fovea as pilot

NAME = 'face_agreement_clauses_20261203'
OUT = clock.OUT.with_name(NAME)
gaze, read, sha, write = clock.gaze, clock.read, clock.sha, clock.write
table = pilot.table
ARMS = ('JOINT', 'CLAUSE')
LETTERS = 'ABCDE'
STATES = ('Both condition 1 and condition 2 are met.',
          'Only condition 1 is met.',
          'Only condition 2 is met.',
          'Neither condition is met.',
          'The views do not show enough evidence to decide.')
ROLE = re.compile(r'\b(?:goalkeeper|libero)\b')
TEAM = re.compile(r'\b(?:left|right|dark|light)-side team\b')
COLOR = re.compile(r'\b(?:black|white|red|blue|green|brown|purple|grey|gray|yellow|silver)\b')
GARMENT = re.compile(r'\b(?:black|white|red|blue|green|brown|purple|grey|gray|yellow)\s+(?:t-?shirt|shirt|jersey|pants|shorts|skirt|coat|clothes)\b')
MOTION = re.compile(r'\b(?:moving|parked|stationary|stopped|in motion|in transit)\b')


def decompose(text, domain):
    lower = text.lower()
    if re.search(r'\b(?:not|without|or|except|than|behind|ahead)\b|\b(?:left|right) of\b',lower):
        return None
    tail = None
    if domain=='KITTI-V2':
        remainder = kitti.residual(text)
        if remainder:
            side = kitti.parse(text)[0]
            return ('side', f'It is on the {side} side of the scene in the first image.',
                    f'It matches this description: "{remainder}".')
        if 'direction' not in lower and (m := MOTION.search(lower)):
            atom = m[0]
            family = 'motion'
        elif 'direction' not in lower and len(colors := COLOR.findall(lower))==1:
            atom = colors[0]
            family = 'color'
        else:
            return None
    elif domain=='SportsMOT' and (m := TEAM.search(lower)):
        atom,family = m[0],'team'
    elif domain=='SportsMOT' and (m := ROLE.search(lower)):
        atom,family = m[0],'role'
    elif (m := GARMENT.search(lower)):
        atom,family = m[0],'garment'
    elif domain=='Dance' and re.search(r'\ball in\b',lower) and len(colors := COLOR.findall(lower))==1:
        atom,family = 'dressed all in '+colors[0],'garment'
    else:
        return None
    if family=='team':
        first = f'It belongs to the "{atom}".'
    elif family=='role':
        first = f'It is playing the role "{atom}".'
    elif family=='motion':
        first = f'It is "{atom}" according to the visual history.'
    elif family=='color':
        first = f'It matches the requested "{atom}" color.'
    else:
        first = f'It is wearing what the text specifies as "{atom}".'
    tail = f'It meets all the other requirements in "{text}", ignoring only "{atom}".'
    return family,first,tail


def nominate(obs, score, base, paid, eligible, limit, fps):
    frames = gaze.by_frame(obs)
    tracks, ids = np.unique(obs[:,1],return_inverse=True)
    counts = np.zeros((2,len(base),len(tracks)),np.int32)
    prior = np.zeros((len(base),len(tracks)),bool)
    last = np.full(len(tracks),-2,np.int32)
    learned = set()
    chosen = set()
    paid_at = defaultdict(list)
    for n,(t,q,tr,view,_) in enumerate(paid):
        paid_at[t].append((n,q,tr,view))
    used = np.zeros(2,int)
    outputs = []
    for t,ix in sorted(frames.items()):
        cols = ids[ix]
        same = last[cols]==t-1
        yes = score[:,ix]>0
        old = prior[:,cols]
        for a in range(2):
            counts[a,:,cols] = np.where(
                ((yes==a)&(old==a)&same).T, counts[a,:,cols]+1, 0)
        current = {int(k):i for i,k in enumerate(obs[ix,1])}
        originals = {(q,tr) for _,q,tr,_ in paid_at[t]}
        for n,q,tr,view in paid_at[t]:
            if q not in eligible or all(used>=limit):
                continue
            preferred = int(used[1]<used[0])
            for a in (preferred,1-preferred):
                if used[a]>=limit:
                    continue
                pool = [k for k,j in current.items() if counts[a,q,cols[j]]>=(fps+1)//2
                        and (q,k) not in originals and (q,k) not in learned and (q,k) not in chosen]
                if pool:
                    k = min(pool,key=lambda x:(abs(float(score[q,ix[current[x]]])),x))
                    chosen.add((q,k))
                    used[a]+=1
                    outputs.append([int(n),int(t),int(q),int(tr),int(k),view,int(a)])
                    break
        learned.update(originals)
        last[cols] = t
        prior[:,cols] = base[:,ix]
    return outputs


def permutation(row):
    key = '/'.join(str(row[k]) for k in ('video','frame','query_id','track'))
    seed = int(sha256(key.encode()).hexdigest()[:8],16)
    return np.random.RandomState(seed).permutation(5)


def prompt(row, original=None):
    states = ' '.join(f'{k}. {STATES[i]}' for k,i in zip(LETTERS,permutation(row),strict=True))
    if original is None:
        context = 'Use the two views and any visible trail of the same marked target. '
    else:
        endings = ('Does this target match the description:',
                   'Does this player match the description:',
                   'Determine whether this description matches this image:')
        found = [m for m in endings if m in original]
        assert len(found)==1
        context = original.split(found[0],1)[0].rstrip()+' '
    return (context+f'Condition 1: {row["conditions"][1]} Condition 2: {row["conditions"][2]} '
            f'{states} Answer with one letter only.')


def decode(logits,row):
    return softmax(np.asarray(logits,dtype=float)[np.argsort(permutation(row))])


def contract():
    assert decompose('white cars on the left','KITTI-V2')[:2]==(
        'side','It is on the left side of the scene in the first image.')
    assert decompose('cars on the left of people','KITTI-V2') is None
    assert decompose('The libero of the left-side team.','SportsMOT')[0]=='team'
    assert decompose('dancing person with white Tshirt and blue pants','Dance')[0]=='garment'
    obs = np.array([(f,k) for f in range(8) for k in range(1,5)])
    score = np.tile([1.,.6,-.3,-.8],8)[None,:]
    base = score>0
    calls = [(1,0,1,'CROP',.5),(3,0,1,'CROP',.1),(5,0,1,'CROP',.7)]
    selected = nominate(obs,score,base,calls,{0},2,2)
    assert [r[4] for r in selected]==[3,2,4]
    cut = obs[:,0]<=4
    assert nominate(obs[cut],score[:,cut],base[:,cut],calls[:2],{0},2,2)==selected[:2]
    row = dict(video='0005',frame=8,query_id='x',track=3)
    p = np.arange(1,6)/15
    np.testing.assert_allclose(decode(np.log(p[permutation(row)]),row),p)
    print('PASS explicit conditions, fixed causal agreement, old-address exclusion and letter probabilities')


def plan_unit(item, original_pins):
    guard = gaze.generation_guard()
    source,pin = item
    f = Path(source)
    assert sha(f)==pin
    z = read(f)
    assert not z['GT_open_attempts']
    d,v,_,target,md,obs,base,score = clock.bank(z['unit'])
    queries = md['episodes']
    variants = {i:split for i,q in enumerate(queries) if (split:=decompose(q['query_text'],target))}
    paid = z['paid']
    limit = 16 if target=='KITTI-V2' else 3
    future = z['cut']
    candidates = nominate(obs,score,base,paid,variants,limit,clock.FPS[target])
    prefix = obs[:,0]<=future
    short = nominate(obs[prefix],score[:,prefix],base[:,prefix],[r for r in paid if r[0]<=future],
                    variants,limit,clock.FPS[target])
    assert short==[x for x in candidates if x[1]<=future]
    ledger = clock.full.independent.OUT/'units'/d/v
    seal = ledger/'sealed.json'
    assert sha(seal)==original_pins[str(ledger)]
    book = Path(read(seal)['book'])
    assert sha(book)==read(seal)['answers_sha']
    replies = read(book)
    rows = []
    for n,t,q,old,new,view,state in candidates:
        entry = replies[n]
        assert entry['query_id']==queries[q]['expression_id']
        assert (entry['frame_id'],entry['track_id'],entry['view'])==(t,old,view)
        rows.append(dict(video=v,target=target,frame=t,query_id=entry['query_id'],text=entry['query_text'],
            old=old,track=new,view=view,state=state,conditions=variants[q],
            original_key=entry['key'],original_causal=entry['causal_frames']))
    assert not guard
    return f'{d}/{v}',rows,dict(input=pin,source_book=sha(book),eligible_queries=len(variants),
                              total_expressions=len(queries),original_slots=len(replies))


def prepare():
    from itertools import repeat

    guard = gaze.generation_guard()
    contract()
    source = clock.OUT/'before_GT.json'
    z=read(source)
    assert len(z['plans'])==148 and not z['GT_open_attempts']
    refs = clock.full.independent.OUT/'before_GT.json'
    original = read(refs)
    assert not original['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in z['margin_hashes'].items())
    with ProcessPoolExecutor(10) as pool:
        all_units = list(pool.map(plan_unit,z['plans'].items(),repeat(original['units'])))
    assert not guard
    units = {k:v for k,v,_ in all_units if v}
    write(OUT/'plan.json',dict(units=units,all_units={k:z for k,_,z in all_units},source=sha(source),
                              ledger=sha(refs),GT_open_attempts=0))
    print('SEALED PLAN',len(units),sum(map(len,units.values())),flush=True)


def score_unit(key, rows, plan_pin, teacher, token_ids, *, output=OUT, reference=None):
    guard = gaze.generation_guard()
    d,v = key.split('/')
    root = output/'answers'/d/v
    seal = root/'sealed.json'
    scores = root/'scores.json'
    if seal.is_file():
        old = read(seal)
        assert old['plan']==plan_pin and old['scores']==sha(scores) and not old['GT_open_attempts']
        return str(seal),sha(seal)
    target = rows[0]['target']
    md = gaze.subset_metadata(target,v)['videos'][v]
    obs = np.array(md['observations'])
    boxes = np.array([r.split(',')[2:6] for r in md['lines']],float)
    history = []
    spec = dict(target=target,video_id=v,image_root=md['image_root'],observations=history,
                image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',delta=1)
    old = 0
    render = []
    arms = ('CONTEXT',) if reference is not None else ARMS
    flags = Counter()

    def request(row,track):
        return dict(target=target,video_id=v,frame_id=row['frame'],track_id=track,view=row['view'],
                    query_id=row['query_id'],query_text=row['text'])

    for row in rows:
        t = row['frame']
        end = int(np.searchsorted(obs[:,0],t,side='right'))
        history.extend(dict(frame_id=int(f),track_id=int(k),bbox_xywh=b.tolist())
                       for (f,k),b in zip(obs[old:end],boxes[old:end],strict=True))
        old = end
        teacher.set_videos([spec])
        stem,og,_,oi = teacher.prepare(request(row,row['old']))
        new,imgs,p,info = teacher.prepare(request(row,row['track']))
        cf = info['clip']['causal_frames']
        assert max(cf)<=t and max(oi['clip']['causal_frames'])<=t
        if stem!=row['original_key'] or oi['clip']['causal_frames']!=row['original_causal']:
            flags['original_input_mismatch']+=1
        elif [x.size for x in og]!=[x.size for x in imgs]:
            flags['different_visual_grid']+=1
        else:
            shown = dict(row,new_key=new,causal=cf,view_sha=images_sha(imgs))
            if reference is not None:
                anchor = (row['frame'],row['query_id'],row['track'])
                expect = reference[anchor]
                for k in ('new_key','causal','view_sha'):
                    assert expect[k]==shown[k]
                shown['reference_tokens'] = expect['readout']['JOINT']['visual_tokens']
                assert expect['readout']['JOINT']['prompt_sha']==sha256(p.encode()).hexdigest()
            render.append((shown,imgs,p))
    flags['accepted'] = len(render)
    outputs = []
    cost = {a:Counter() for a in arms}
    model = teacher.backend
    for begin in range(0,len(render),4):
        chunk = render[begin:begin+4]
        data = [dict(r,readout={}) for r,_,_ in chunk]
        images = [i for _,i,_ in chunk]
        observed_tokens = None
        for a in (arms if (begin//4)%2==0 else arms[::-1]):
            stamp = perf_counter()
            captured = []
            options = ([p for r,i,p in chunk] if a=='JOINT' else
                       [prompt(r,p if a=='CONTEXT' else None) for r,i,p in chunk])

            def hook(_,args,kwargs,result):
                captured.extend(result.logits[:,-1,token_ids].detach().float().cpu().tolist())

            handle = model.model.register_forward_hook(hook,with_kwargs=True) if a!='JOINT' else None
            try:
                answer = model.forward(images,options)
            finally:
                if handle is not None:
                    handle.remove()
            tokens=[x['visual_tokens'] for x in answer]
            assert len(answer)==len(chunk) and (observed_tokens is None or tokens==observed_tokens)
            if a=='CONTEXT':
                assert tokens==[r['reference_tokens'] for r,_,_ in chunk]
            observed_tokens=tokens
            assert all(x['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for x in answer)
            c=cost[a]
            c.update(calls=len(answer),visual=sum(tokens),language=sum(r['language_tokens'] for r in answer),
                     forward=answer[0]['batch_forward_seconds'],wall=perf_counter()-stamp)
            c['peak']=max(c['peak'],answer[0]['allocated_peak_bytes'])
            for i,(r,x,p) in enumerate(zip(data,answer,options,strict=True)):
                value = dict(x,prompt_sha=sha256(p.encode()).hexdigest())
                if a!='JOINT':
                    probs=decode(captured[i],r)
                    value.update(states=probs.tolist(),logits=captured[i],answer_order=permutation(r).tolist(),
                                 match=float(probs[0]+.5*probs[-1]),abstain=bool(np.argmax(probs)==4))
                else:
                    value.update(match=x['yes_probability'],abstain=False)
                r['readout'][a]=value
        outputs.extend(data)
    assert not guard and len(outputs)==len(render)
    write(scores,outputs)
    write(seal,dict(plan=plan_pin,scores=sha(scores),budget=dict(flags),cost=cost,GT_open_attempts=0,
                    cache_hits=0,device=os.environ['CUDA_VISIBLE_DEVICES']))
    return str(seal),sha(seal)


def worker(index):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    plan = OUT/'plan.json'
    book = read(plan)['units']
    pin = sha(plan)
    run = read(OUT/'admission.json')
    assert run['plan']==pin
    home = OUT/f'worker_{index}'
    home.mkdir(parents=True,exist_ok=True)
    teacher = raw.IncrementalTeacher(pilot.ROOT,[],home/'unused.sqlite',pf_mode='FACE_V6')
    tokenized = [teacher.backend.processor.tokenizer.encode(a,add_special_tokens=False) for a in LETTERS]
    assert all(len(x)==1 for x in tokenized) and len({x[0] for x in tokenized})==5
    ids = [x[0] for x in tokenized]
    units = dict(score_unit(k,book[k],pin,teacher,ids) for k in run['groups'][index])
    frozen = teacher.backend.seal_frozen()
    teacher.close()
    assert frozen['frozen_parameters_unchanged'] and frozen['final_parameter_sha256']==EXPECTED_WEIGHT_SHA
    assert not guard
    write(home/'receipt.json',dict(units=units,weights=frozen,GT_open_attempts=0))


def assess(rows, arm):
    stats = Counter()
    for r in rows:
        p = r['readout'][arm]['match']
        before = bool(r['state'])
        pred = before if r['readout'][arm]['abstain'] else p>.5
        y = bool(r['gt'])
        stats.update(n=1,keep=before,positive=y,tp=pred and y,fp=pred and not y,tn=not pred and not y,
                     corrected=before!=y and pred==y,broken=before==y and pred!=y,
                     drop_good=before and not pred and not y,drop_bad=before and not pred and y,
                     brier=(p-y)**2,net=int(pred==y)-int(before==y),unknown=r['readout'][arm]['abstain'])
    return Counter({k:int(v) if k!='brier' else v for k,v in stats.items()})


def read_result(args):
    from scripts.a800_face_proxy_risk import truth

    p,h,plan = args
    f=Path(p)
    assert sha(f)==h
    z=read(f)
    assert z['plan']==plan and not z['GT_open_attempts'] and not z['cache_hits']
    s=f.with_name('scores.json')
    assert sha(s)==z['scores']
    rows=read(s)
    d,v=f.parts[-3:-1]
    if not rows:
        return d,v,rows,z
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    qids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    physical={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    y=truth(md,target,v)
    for a in rows:
        a['gt']=bool(y[qids[a['query_id']],physical[a['frame'],a['track']]])
    return d,v,rows,z


def bootstrap(videos):
    totals=np.array([[assess(rows,'CLAUSE')['net']-assess(rows,'JOINT')['net'],len(rows)]
                     for rows in videos.values() if rows])
    if not len(totals):
        return None
    draws=np.random.RandomState(0).randint(len(totals),size=(2000,len(totals)))
    vals=totals[draws].sum(1)
    return np.quantile(vals[:,0]/vals[:,1],[.025,.975]).tolist()


def report():
    source=OUT/'plan.json'
    seal=OUT/'before_GT.json'
    root=read(seal)
    plan=read(source)
    assert root['plan']==sha(source) and not root['GT_open_attempts'] and not plan['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in root['workers'].items())
    with ProcessPoolExecutor(8) as pool:
        records=list(pool.map(read_result,[(p,h,root['plan']) for p,h in root['units'].items()]))
    fees, rows, decisions, budgets, tests = [], [], [], [], {}
    artifact={}
    for d in gaze.PAIRS:
        part=[(v,r,z) for dd,v,r,z in records if dd==d]
        data=[x for _,r,_ in part for x in r]
        each=Counter()
        for _,_,a in part:
            each.update(a['budget'])
        proposed=sum(len(v) for k,v in plan['units'].items() if k.startswith(d+'/'))
        assert sum(each.values())==proposed
        budgets.append([d,sum(z['eligible_queries'] for k,z in plan['all_units'].items() if k.startswith(d+'/')),
                        len(part),proposed,each['accepted'],each['original_input_mismatch'],each['different_visual_grid']])
        artifact[d]=dict(counts=dict(each),records=data)
        for a in ARMS:
            c=Counter()
            for _,_,receipt in part:
                c.update({k:w for k,w in receipt['cost'][a].items() if k!='peak'})
            assert c['calls']==len(data)
            fees.append([d,a,*[c[k] for k in ('calls','visual','language','forward','wall')]])
            for scope,subset in [('入选',[x for x in data if x['state']]),('未选',[x for x in data if not x['state']])]:
                q=assess(subset,a)
                rows.append([d,a,scope,*[q[k] for k in ('n','positive','tp','fp','corrected','broken','unknown')],
                             q['brier']/q['n'] if q['n'] else None])
    for target in ('Dance','KITTI-V2','SportsMOT'):
        videos=defaultdict(list)
        for d,v,r,_ in records:
            if gaze.PAIRS[d][1]==target:
                videos[pilot.recording(v) if target=='SportsMOT' else v].extend(r)
        data=[r for v in videos.values() for r in v]
        a,b=(assess(data,key) for key in ARMS)
        delta=(b['net']-a['net'])/max(1,len(data))
        d_good=b['drop_good']-a['drop_good']
        d_bad=b['drop_bad']-a['drop_bad']
        passed=bool(delta>=.03 and a['keep']>=12 and d_good>d_bad)
        ci=bootstrap(videos) if target!='KITTI-V2' else None
        tests[target]=dict(passed=passed,delta=delta,cluster=ci,counts=[dict(a),dict(b)],
                           extra_good=d_good,extra_bad=d_bad)
        decisions.append([target,len(data),a['keep'],delta,str(ci),d_good,d_bad,passed])
    promoted=all(tests[t]['passed'] for t in ('KITTI-V2','SportsMOT'))
    dest=pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(directions=artifact,cost=fees,tests=tests,promoted=promoted,
                                       wall=root['wall'],seal=sha(seal),plan=sha(source)))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 持续一致名单的逐条件视觉核验',
        '六向 148 个原账本仅提名，真实两臂只用通过原请求 key 与同视觉网格审计的新址。'
        '候选和回答在 GT 读取前封存，生成 GT 打开和缓存命中均为零。',
        table(['方向','可解析表达','提名录像','提名','接受','原 key 不符','网格不同'],budgets),
        table(['方向','问法','一致组','地址','真匹配','TP','FP','改对','改错','未知','Brier'],rows),
        table(['目标','地址','原入选','净正确率差','95%区间','增加正确删','增加错误删','晋级'],decisions),
        table(['方向','问法','实际调用','视觉 token','语言 token','前向秒','前向墙钟秒'],fees),
        f'{len(root["workers"])} 张 A800，进程组墙钟 {root["wall"]:.3f} 秒，含权重载入。'
        f'共同晋级 {promoted}。这里没有生成新的跟踪名单，不计作原图端到端测量。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print({k:(v['delta'],v['passed']) for k,v in tests.items()},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','prepare','launch','worker','report'))
    p.add_argument('--index',type=int)
    args=p.parse_args()
    if args.phase=='launch':
        pilot.launch(OUT,__spec__.name,lambda gpu:'A800' in gpu['name'] and int(gpu['memory.free'])>=24*1024)
    elif args.phase=='worker':
        worker(args.index)
    else:
        globals()[args.phase]()
