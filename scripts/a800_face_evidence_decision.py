"""Separate affirmative match, visual conflict, and insufficient evidence."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from scipy.special import expit, softmax

from scripts import a800_face_verdict_code as parent
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

NAME = 'face_evidence_decision_20261203'
OUT = parent.OUT.with_name(NAME)
gaze, read, sha, write, pilot = parent.gaze, parent.read, parent.sha, parent.write, parent.pilot
ARMS = ('JOINT','DIRECT2','DIRECT3')
MATCH = 'Match = the candidate matches the whole description.'
CONFLICT = 'Conflict = the images show a detail that contradicts the description.'
UNCERTAIN = 'Unknown = the images do not provide enough evidence to determine a match.'
TOKENS = ('Match','Conflict','Unknown')


def prompts(original, expression):
    ends = [original.index(marker) for marker in parent.SUFFIXES if marker in original]
    assert len(ends)==1 and expression in original[ends[0]:]
    stem = original[:ends[0]].rstrip()+f' Check this description for the marked candidate: "{expression}".'
    common = f'{stem} {MATCH} {CONFLICT}'
    return dict(JOINT=original,DIRECT2=f'{common} Answer with one word: Match or Conflict.',
                DIRECT3=f'{common} {UNCERTAIN} Answer with one word: Match, Conflict, or Unknown.')


def decode(logits,state):
    if len(logits)==2:
        p = float(expit(logits[0]-logits[1]))
        return p,p>.5,False
    p = softmax(logits)
    unknown = int(np.argmax(p))==2
    accept = bool(state) if unknown else bool(p[0]>p[1])
    return float(p[0]+p[2]*state),accept,unknown


def contract():
    p = 'Shown at center. Does this target match the description: "a moving car"? Answer Yes or No.'
    options = prompts(p,'a moving car')
    assert options['JOINT']==p and all(s.startswith('Shown at center.') for s in options.values())
    assert MATCH in options['DIRECT2'] and CONFLICT in options['DIRECT2'] and UNCERTAIN in options['DIRECT3']
    assert decode([2.,1.],False)[1:]==(True,False)
    assert decode([1.,2.],True)[1:]==(False,False)
    assert decode([1.,2.,8.],True)[1:]==(True,True)
    assert decode([2.,1.,8.],False)[1:]==(False,True)
    print('PASS unchanged scene cue, exact binary decoding and unknown fallback',flush=True)


def prepare():
    guard = gaze.generation_guard()
    contract()
    source = parent.OUT/'plan.json'
    old = parent.OUT/'before_GT.json'
    manifest,seal = read(source),read(old)
    assert not manifest['GT_open_attempts'] and not seal['GT_open_attempts'] and seal['plan']==sha(source)
    assert sum(map(len,manifest['units'].values()))==685
    write(OUT/'plan.json',dict(manifest,code_study_plan=sha(source),code_study_receipt=sha(old)))
    assert not guard


def unit(name,rows,refs,teacher,token_ids,signature):
    guard = gaze.generation_guard()
    dest = OUT/'answers'/name
    receipt = dest/'sealed.json'
    scores = dest/'scores.json'
    if receipt.exists():
        old = read(receipt)
        assert old['plan']==signature and old['scores']==sha(scores) and not old['GT_open_attempts']
        return str(receipt),sha(receipt)
    begin = perf_counter()
    rendered = parent.render_unit(name,rows,refs,teacher,prompts)
    render_time = perf_counter()-begin
    output = []
    model = teacher.backend
    cost = {a:Counter() for a in ARMS}
    offset = sha256(name.encode()).digest()[0]%len(ARMS)
    expected = dict(JOINT=(model.yes_id,model.no_id),DIRECT2=token_ids[:2],DIRECT3=token_ids)
    for start in range(0,len(rendered),4):
        batch = rendered[start:start+4]
        data = [dict(r,readout={}) for r,_,_ in batch]
        images = [im for _,im,_ in batch]
        j = (offset + start//4)%len(ARMS)
        for arm in (*ARMS[j:],*ARMS[:j]):
            questions = [p[arm] for _,_,p in batch]
            raw = []
            ids = expected[arm]

            def observe(_,args,kwargs,z):
                raw.extend(z.logits[:,-1,list(ids)].detach().float().cpu().tolist())

            tic = perf_counter()
            hook = model.model.register_forward_hook(observe,with_kwargs=True)
            try:
                replies = model.forward(images,questions)
            finally:
                hook.remove()
            assert len(raw)==len(replies)==len(batch) and np.isfinite(raw).all()
            assert [r['visual_tokens'] for r in replies]==[r['tokens'] for r in data]
            assert all(r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for r in replies)
            c = cost[arm]
            c.update(calls=len(replies),visual=sum(z['visual_tokens'] for z in replies),
                     language=sum(z['language_tokens'] for z in replies),batches=1,wall=perf_counter()-tic,
                     forward=replies[0]['batch_forward_seconds'])
            c['peak'] = max(replies[0]['allocated_peak_bytes'],c['peak'])
            for r,response,logits,prompt in zip(data,replies,raw,questions,strict=True):
                p,choice,abstained = decode(logits,r['state'])
                r['readout'][arm] = dict(response,logits=logits,token_ids=list(ids),p=p,decision=choice,
                                         abstain=abstained,prompt_sha=sha256(prompt.encode()).hexdigest(),
                                         valid_top=response['top_token_id'] in ids)
        output.extend(data)
    assert not guard and len(output)==len(rows)
    write(scores,output)
    write(receipt,dict(scores=sha(scores),plan=signature,cost=cost,device=os.environ['CUDA_VISIBLE_DEVICES'],
                       rows=len(output),cache_hits=0,GT_open_attempts=len(guard),render=render_time))
    return str(receipt),sha(receipt)


def worker(index):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    source = OUT/'plan.json'
    plan = read(source)
    h = sha(source)
    admission = read(OUT/'admission.json')
    assert admission['plan']==h and not plan['GT_open_attempts']
    root = OUT/f'worker_{index}'
    root.mkdir(parents=True,exist_ok=True)
    teacher = parent.parent.main.raw.IncrementalTeacher(pilot.ROOT,[],root/'unused.sqlite',pf_mode='FACE_V6')
    codes = [teacher.backend.processor.tokenizer.encode(w,add_special_tokens=False) for w in TOKENS]
    assert all(len(c)==1 for c in codes) and len({c[0] for c in codes})==len(codes)
    ids = tuple(c[0] for c in codes)
    result = {}
    for key in admission['groups'][index]:
        source_rows = parent.parent.indexed(plan['refs'][key])
        p,fp = unit(key,plan['units'][key],source_rows,teacher,ids,h)
        result[p] = fp
    check = teacher.backend.seal_frozen()
    teacher.close()
    assert check['frozen_parameters_unchanged'] and check['final_parameter_sha256']==EXPECTED_WEIGHT_SHA and not guard
    write(root/'receipt.json',dict(units=result,weights=check,GT_open_attempts=len(guard)))


def attach_gt(item):
    from scripts.a800_face_proxy_risk import truth

    p,h,plan = item
    path = Path(p)
    assert sha(path)==h
    r = read(path)
    f = path.with_name('scores.json')
    assert not r['GT_open_attempts'] and not r['cache_hits'] and r['scores']==sha(f) and r['plan']==plan
    d,v = path.parts[-3:-1]
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    qcols = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    cols = {tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    y = truth(md,target,v)
    labeled = []
    for row in read(f):
        k = parent.parent.key(row)
        probs = {a:z['p'] for a,z in row['readout'].items()}
        decisions = {a:z['decision'] for a,z in row['readout'].items()}
        tops = {a:z['valid_top'] for a,z in row['readout'].items()}
        abstained = row['readout']['DIRECT3']['abstain']
        assert not row['readout']['JOINT']['abstain'] and not row['readout']['DIRECT2']['abstain']
        joint = row['readout']['JOINT']
        old = list(row['previous_logit'])
        assert old==[joint['yes_logit'],joint['no_logit']]
        labeled.append(dict(key=(d,v,*k),p=probs,decision=decisions,truth=bool(y[qcols[row['query_id']],
                            cols[row['frame'],row['track']]]),state=bool(row['state']),valid_top=tops,
                            unknown=abstained,recording=pilot.recording(v) if target=='SportsMOT' else v))
    return d,labeled,r


def matched_coverage(rows):
    n = sum(r['unknown'] for r in rows)
    order = sorted(rows,key=lambda r:(abs(r['p']['JOINT']-.5),r['key']))
    abstain = {r['key'] for r in order[:n]}
    for r in rows:
        skip = r['key'] in abstain
        r['decision']['MATCHED_COVERAGE'] = r['state'] if skip else r['decision']['JOINT']
        r['valid_top']['MATCHED_COVERAGE'] = r['valid_top']['JOINT']
        r['p']['MATCHED_COVERAGE'] = float(r['state']) if skip else r['p']['JOINT']


def measure(rows,arm):
    y = np.asarray([r['truth'] for r in rows],bool)
    pred = np.asarray([r['decision'][arm] for r in rows])
    p = np.asarray([r['p'][arm] for r in rows])
    tp = int((pred&y).sum())
    return dict(n=len(rows),positive=int(y.sum()),tp=tp,fp=int((pred&~y).sum()),
                correct=int((pred==y).sum()),recall=tp/max(1,int(y.sum())),
                brier=float(np.square(p-y).mean()),top=int(sum(r['valid_top'][arm] for r in rows)))


def report():
    plan,seal = OUT/'plan.json',OUT/'before_GT.json'
    s = read(seal)
    assert not s['GT_open_attempts'] and s['plan']==sha(plan) and s['admission']==sha(OUT/'admission.json')
    assert all(sha(Path(p))==h for p,h in s['workers'].items())
    with ProcessPoolExecutor(10) as pool:
        work = list(pool.map(attach_gt,[(p,h,s['plan']) for p,h in s['units'].items()]))
    assert sum(len(rows) for _,rows,_ in work)==685
    summary, results, costs = {},[],[]
    for target in ('Dance','KITTI-V2','SportsMOT'):
        rows = [r for d,b,_ in work if gaze.PAIRS[d][1]==target for r in b]
        budget = parent.cost_summary([r for d,_,r in work if gaze.PAIRS[d][1]==target])
        matched_coverage(rows)
        unknown = [r for r in rows if r['unknown']]
        all_arms = {}
        for arm in (*ARMS,'MATCHED_COVERAGE'):
            detail = measure(rows,arm)
            proxies = [dict(r,p={a:float(v) for a,v in r['decision'].items()}) for r in rows]
            gap,ci = parent.pair_delta(proxies,arm,target)
            detail.update(delta=gap,ci=ci)
            all_arms[arm]=detail
            results.append([target,arm,*[detail[k] for k in ('n','positive','tp','fp','recall','brier','top')],
                            f'{gap:+.4f}',str(ci)])
        for arm,x in budget.items():
            costs.append([target,arm,*[x[k] for k in ('calls','visual','language','forward','wall')],x['peak']/2**30])
        a,b,c = (all_arms[m] for m in ('DIRECT3','JOINT','MATCHED_COVERAGE'))
        rules = dict(accuracy=a['delta']>=.03,brier=a['brier']<=b['brier'],
                     recall=a['recall']>=b['recall'],matched=a['correct']>c['correct'],
                     time=budget['DIRECT3']['forward']<=1.05*budget['JOINT']['forward'],
                     interval=target!='SportsMOT' or a['ci'][0]>0)
        unknown_fallback = int(sum(r['state']==r['truth'] for r in unknown))
        summary[target] = dict(arms=all_arms,budget=budget,unknown=len(unknown),unknown_fallback=unknown_fallback,
                               unknown_positive=int(sum(r['truth'] for r in unknown)),gates=rules)
    advance = all(all(summary[t]['gates'].values()) for t in ('KITTI-V2','SportsMOT'))
    fn = pilot.PUBLIC/NAME
    write(fn.with_suffix('.json'),dict(summary=summary,advance=advance,source=sha(seal),wall=s['wall'],
                                      calls=2055,GPUs=read(OUT/'admission.json')['devices'],GT_open_attempts=0))
    fn.with_suffix('.md').write_text('\n\n'.join((
        '# 视觉矛盾与证据不足的分离',
        f'固定 685 个持续候选地址、3 种问法，共 2,055 次真实前向，GPU 采集墙钟 {s["wall"]:.3f} 秒。'
        f'原问法逐址原始 logits 与留档完全相同。晋级：{advance}。裁决封存后读 GT，生成 GT 打开 0。',
        pilot.table(['目标','读出','地址','真目标','TP','FP','正召回','Brier','限定词为首选','准确率差','95%区间'],results),
        pilot.table(['目标','Unknown地址','其中真目标','保留旧状态正确'],
                    [[t,q['unknown'],q['unknown_positive'],q['unknown_fallback']] for t,q in summary.items()]),
        pilot.table(['目标','问法','真实调用','视觉token','语言token','前向秒','墙钟秒','峰值GiB'],costs),
        '词表首选统计使用未经过选项归一化的全词表，三态决策只用三个指定原生 logits。'
        '等覆盖率参照在封存后按目标排序，作为诊断。整集正式 HOTA 保持原 TrackEval 结果。',
        f'[预登记]({NAME}_PROTOCOL.md) · [原裁决编码](face_verdict_code_20261203.md)',
    ))+'\n',encoding='utf-8')
    print({t:{'counts':r['arms']['DIRECT3'],'unknown':r['unknown'],'gates':r['gates']}
           for t,r in summary.items()},flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','prepare','worker','launch','report'))
    ap.add_argument('--index',type=int)
    args = ap.parse_args()
    if args.phase=='launch':
        pilot.launch(OUT,__spec__.name,lambda s:'A800' in s['name'] and int(s['memory.free'])>=24*1024)
    elif args.phase=='worker':
        worker(args.index)
    else:
        globals()[args.phase]()
