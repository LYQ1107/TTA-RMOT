"""Test response-code sensitivity on sealed, continuously visible candidates."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_agreement_clauses_context as parent

NAME = 'face_verdict_code_20261203'
OUT = parent.OUT.with_name(NAME)
gaze, read, sha, write, pilot = parent.gaze, parent.read, parent.sha, parent.write, parent.pilot
ARMS = ('JOINT','MATCH_CODE','REVERSE_CODE')
MODES = (*ARMS,'ADDRESS_CODE','TWO_FORWARD_DIAG')
SUFFIXES = ('Does this target object match the description:',
            'Does this target match the description:',
            'Does this player match the description:',
            'Determine whether this description matches this image:')


def prompts(original, expression):
    offsets = [original.index(end) for end in SUFFIXES if end in original]
    assert len(offsets)==1 and expression in original[offsets[0]:]
    context = original[:offsets[0]].rstrip()
    stem = f'{context} Evaluate the marked candidate against this description: "{expression}".'
    return dict(JOINT=original,
                MATCH_CODE=f'{stem} Yes = matches the description. No = does not match the description. Output one code only.',
                REVERSE_CODE=f'{stem} No = matches the description. Yes = does not match the description. Output one code only.')


def readouts(row):
    score = {a:r['yes_logit']-r['no_logit'] for a,r in row['readout'].items()}
    positive,negative = score['MATCH_CODE'],score['REVERSE_CODE']
    serial = '/'.join(map(str,(row['video'],row['frame'],row['query_id'],row['track'])))
    address = positive if sha256(serial.encode()).digest()[0]%2==0 else -negative
    return {k:float(expit(z)) for k,z in zip(MODES,(score['JOINT'],positive,-negative,address,
                                                  (positive-negative)*.5),strict=True)}


def contract():
    raw = 'Position cue: left. Does this target match the description: "blue car"? Answer Yes or No.'
    p = prompts(raw,'blue car')
    assert p['JOINT']==raw
    assert all(v.startswith('Position cue: left.') and 'blue car' in v for v in p.values())
    assert p['MATCH_CODE'].replace('Yes','TMP').replace('No','Yes').replace('TMP','No')==p['REVERSE_CODE']
    row = dict(video='a',frame=1,query_id='v',track=2,
               readout={a:dict(yes_logit=z,no_logit=0.) for a,z in zip(ARMS,(.25,3.,-3.))})
    probs = readouts(row)
    assert probs['MATCH_CODE']==probs['REVERSE_CODE']==probs['ADDRESS_CODE']==probs['TWO_FORWARD_DIAG']
    assert probs['JOINT']<probs['MATCH_CODE']
    print('PASS original context, exact swapped codes, reverse-probability and symmetric-logit decode',flush=True)


def prepare():
    guard = gaze.generation_guard()
    contract()
    previous = parent.OUT/'before_GT.json'
    record = read(previous)
    path = parent.OUT/'plan.json'
    z = read(path)
    assert not record['GT_open_attempts'] and not z['GT_open_attempts'] and record['plan']==sha(path)
    assert sorted(z['units'])==sorted(z['refs'])
    assert sum(map(len,z['units'].values()))==685
    assert all(sha(Path(p))==h for p,h in z['refs'].values())
    write(OUT/'plan.json',dict(parent=sha(path),parent_receipt=sha(previous),units=z['units'],refs=z['refs'],
                              GT_open_attempts=len(guard)))
    assert not guard
    print('SEALED',len(z['units']),'units, 685 exact image addresses',flush=True)


def render_unit(name, rows, reference, teacher, compile_prompt, *, crop_geometry=False):
    d,v = name.split('/')
    target = gaze.PAIRS[d][1]
    bank = gaze.subset_metadata(target,v)['videos'][v]
    obs = np.asarray(bank['observations'],int)
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']],float)
    history = []
    spec = dict(target=target,video_id=v,image_root=bank['image_root'],observations=history,
                image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',delta=1)
    previous = 0
    render = []
    for r in rows:
        t = r['frame']
        end = int(np.searchsorted(obs[:,0],t,side='right'))
        history.extend(dict(frame_id=int(f),track_id=int(k),bbox_xywh=b.tolist())
                       for (f,k),b in zip(obs[previous:end],boxes[previous:end],strict=True))
        previous = end
        teacher.set_videos([spec])
        k,images,p,info = teacher.prepare(dict(target=target,video_id=v,frame_id=t,track_id=r['track'],
                                                view=r['view'],query_id=r['query_id'],query_text=r['text']))
        frames = info['clip']['causal_frames']
        visual = images_sha(images)
        assert max(frames)<=t
        if r.get('cohort')=='F25_HIGH':
            assert crop_geometry and k==r['original_key'] and frames==r['original_causal']
            record = dict(r,causal_frames=frames,source_key=k,visual_sha=visual,route=info['clip']['route'])
        else:
            previous_result = reference[parent.key(r)]
            joint = previous_result['readout']['JOINT']
            assert frames==previous_result['causal'] and k==previous_result['new_key']
            assert visual==previous_result['view_sha'] and sha256(p.encode()).hexdigest()==joint['prompt_sha']
            record = dict(r,causal_frames=frames,source_key=k,visual_sha=visual,tokens=joint['visual_tokens'],
                          route=info['clip']['route'],previous_logit=[joint['yes_logit'],joint['no_logit']])
        if crop_geometry:
            x1,y1,x2,y2 = info['input']['bbox']
            whole = teacher.views.frame((target,v),t)[0]
            box = (x1,y1,x2-x1,y2-y1)
            bounds = teacher.backend.upstream['xywh_to_xyxy_with_margin'](box,whole.size,.20,None,8)
            render_crop = whole.crop(bounds).resize(images[-1].size,Image.Resampling.BICUBIC)
            assert images_sha([render_crop])==images_sha([images[-1]])
            record['crop_geometry'] = [list(bounds),list(info['input']['bbox'])]
        render.append((record,images,compile_prompt(p,r['text'])))
    return render


def score_unit(name,rows,reference,plan_pin,teacher):
    guard = gaze.generation_guard()
    d,v = name.split('/')
    root = OUT/'answers'/d/v
    result = root/'scores.json'
    manifest = root/'sealed.json'
    if manifest.exists():
        old = read(manifest)
        assert not old['GT_open_attempts'] and old['plan']==plan_pin and old['scores']==sha(result)
        return str(manifest),sha(manifest)
    begin = perf_counter()
    render = render_unit(name,rows,reference,teacher,prompts)
    render_seconds = perf_counter()-begin

    output = []
    cost = {a:Counter() for a in ARMS}
    for start in range(0,len(render),4):
        batch = render[start:start+4]
        data = [dict(row,readout={}) for row,_,_ in batch]
        images = [v for _,v,_ in batch]
        n = (start//4)%len(ARMS)
        for arm in (*ARMS[n:],*ARMS[:n]):
            questions = [p[arm] for _,_,p in batch]
            stamp = perf_counter()
            answers = teacher.backend.forward(images,questions)
            first = answers[0]
            assert len(answers)==len(batch)
            assert all(r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for r in answers)
            assert [r['visual_tokens'] for r in answers]==[r['tokens'] for r in data]
            cost[arm].update(calls=len(answers),batches=1,visual=sum(r['visual_tokens'] for r in answers),
                             language=sum(r['language_tokens'] for r in answers),
                             forward=first['batch_forward_seconds'],wall=perf_counter()-stamp)
            cost[arm]['peak'] = max(first['allocated_peak_bytes'],cost[arm]['peak'])
            for row,r,prompt in zip(data,answers,questions,strict=True):
                row['readout'][arm] = dict(r,prompt_sha=sha256(prompt.encode()).hexdigest())
        output.extend(data)
    assert not guard and len(output)==len(rows)
    write(result,output)
    write(manifest,dict(plan=plan_pin,scores=sha(result),cost=cost,rows=len(output),render=render_seconds,
                        device=os.environ['CUDA_VISIBLE_DEVICES'],cache_hits=0,GT_open_attempts=len(guard)))
    return str(manifest),sha(manifest)


def worker(index):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    m = OUT/'plan.json'
    plan = read(m)
    h = sha(m)
    admission = read(OUT/'admission.json')
    assert admission['plan']==h and not plan['GT_open_attempts']
    root = OUT/f'worker_{index}'
    root.mkdir(parents=True,exist_ok=True)
    teacher = parent.main.raw.IncrementalTeacher(pilot.ROOT,[],root/'unused.sqlite',pf_mode='FACE_V6')
    result = {}
    for name in admission['groups'][index]:
        prior = parent.indexed(plan['refs'][name])
        f,pin = score_unit(name,plan['units'][name],prior,h,teacher)
        result[f] = pin
    proof = teacher.backend.seal_frozen()
    teacher.close()
    assert proof['frozen_parameters_unchanged'] and proof['final_parameter_sha256']==EXPECTED_WEIGHT_SHA and not guard
    write(root/'receipt.json',dict(weights=proof,units=result,GT_open_attempts=len(guard)))


def evaluate_item(item):
    from scripts.a800_face_proxy_risk import truth

    file,digest,plan = item
    path = Path(file)
    assert sha(path)==digest
    v = read(path)
    values = path.with_name('scores.json')
    assert sha(values)==v['scores'] and not v['GT_open_attempts'] and not v['cache_hits'] and v['plan']==plan
    d,video = path.parts[-3:-1]
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,video)
    y = truth(md,target,video)
    lookup_q = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
    lookup_obs = {tuple(r):i for i,r in enumerate(md['videos'][video]['observations'])}
    result = []
    for r in read(values):
        y1 = bool(y[lookup_q[r['query_id']],lookup_obs[r['frame'],r['track']]])
        p = readouts(r)
        current = r['readout']['JOINT']
        result.append(dict(target=target,recording=pilot.recording(video) if target=='SportsMOT' else video,
                           state=bool(r['state']),truth=y1,p=p,route=r['route'],
                           top_code={a:bool(r['readout'][a]['top1_is_yes_no']) for a in ARMS},
                           replay_logit_delta=max(abs(x-z) for x,z in
                                                  zip((current['yes_logit'],current['no_logit']),r['previous_logit'])),
                           code_bias=.5*sum(r['readout'][arm]['yes_logit']-r['readout'][arm]['no_logit']
                                            for arm in ARMS[1:])))
    return d,video,result,v


def counts(rows,arm):
    y = np.asarray([r['truth'] for r in rows],bool)
    previous = np.asarray([r['state'] for r in rows],bool)
    probability = np.asarray([r['p'][arm] for r in rows])
    pred = probability>.5
    tp = int((y&pred).sum())
    positives = int(y.sum())
    return dict(n=len(y),positive=positives,tp=tp,fp=int((pred&~y).sum()),
                correct=int((y==pred).sum()),good_drop=int((previous&~pred&~y).sum()),
                bad_drop=int((previous&~pred&y).sum()),recall=tp/positives if positives else None,
                brier=float(np.square(probability-y).mean()) if len(y) else None)


def cost_summary(receipts):
    totals = defaultdict(Counter)
    for r in receipts:
        for arm,x in r['cost'].items():
            current = totals[arm]
            current.update({k:v for k,v in x.items() if k!='peak'})
            current['peak'] = max(current['peak'],x['peak'])
    assert len({(x['calls'],x['visual']) for x in totals.values()})==1
    return {a:dict(c) for a,c in totals.items()}


def pair_delta(rows,arm,target):
    grouped = defaultdict(list)
    for r in rows:
        a = (r['p'][arm]>.5)==r['truth']
        b = (r['p']['JOINT']>.5)==r['truth']
        grouped[r['recording']].append(int(a)-int(b))
    x = np.array([[sum(r),len(r)] for _,r in sorted(grouped.items())],float)
    point = x[:,0].sum()/x[:,1].sum()
    if target=='KITTI-V2':
        return float(point),None
    draws = np.random.RandomState(0).randint(len(x),size=(2000,len(x)))
    s = x[draws].sum(1)
    return float(point),np.quantile(s[:,0]/s[:,1],[.025,.975]).tolist()


def report():
    source = OUT/'before_GT.json'
    z = read(source)
    plan = OUT/'plan.json'
    assert not z['GT_open_attempts'] and z['plan']==sha(plan) and z['admission']==sha(OUT/'admission.json')
    assert all(sha(Path(p))==h for p,h in z['workers'].items())
    all_items = [(p,h,z['plan']) for p,h in z['units'].items()]
    with ProcessPoolExecutor(10) as pool:
        units = list(pool.map(evaluate_item,all_items))
    assert sum(len(rows) for _,_,rows,_ in units)==685
    data, by_direction, details = [],[],{}
    for d in gaze.PAIRS:
        records = [r for name,_,rows,_ in units if name==d for r in rows]
        for arm in MODES:
            for state in (False,True):
                s = counts([r for r in records if r['state']==state],arm)
                by_direction.append([d,arm,state,*[s[k] for k in ('n','positive','tp','fp','good_drop','bad_drop','brier')]])
        data.extend(records)
    table, sensitivity, execution = [],[],[]
    for target in ('Dance','KITTI-V2','SportsMOT'):
        rows = [r for r in data if r['target']==target]
        receipts = [u for d,_,_,u in units if gaze.PAIRS[d][1]==target]
        budget = cost_summary(receipts)
        arm_stats = {}
        for arm in MODES:
            c = counts(rows,arm)
            gap,ci = pair_delta(rows,arm,target)
            table.append([target,arm,*[c[k] for k in ('n','positive','tp','fp','good_drop','bad_drop','recall','brier')],
                          gap,str(ci)])
            arm_stats[arm] = dict(c,delta=gap,ci=ci)
        for arm,c in budget.items():
            execution.append([target,arm,*[c[k] for k in ('calls','visual','language','batches','forward','wall')],c['peak']/2**30])
        a,b = arm_stats['MATCH_CODE'],arm_stats['JOINT']
        gate = dict(accuracy=a['delta']>=.03,recall=a['recall']>=b['recall'],
                    brier=a['brier']<=b['brier'],forward=budget['MATCH_CODE']['forward']<=1.05*budget['JOINT']['forward'],
                    uncertainty=target!='SportsMOT' or a['ci'][0]>0)
        specific = {}
        for label in (False,True):
            cohort = [r for r in rows if r['truth']==label]
            comp = [((r['p']['MATCH_CODE']>.5)==(r['p']['REVERSE_CODE']>.5)) for r in cohort]
            specific[str(label)] = dict(n=len(cohort),agree=int(sum(comp)),
                                        response_bias=float(np.mean([r['code_bias'] for r in cohort])) if cohort else None)
            s = specific[str(label)]
            sensitivity.append([target,label,s['n'],s['agree'],s['response_bias']])
        vocabulary = {arm:int(sum(r['top_code'][arm] for r in rows)) for arm in ARMS}
        details[target] = dict(arms=arm_stats,budget=budget,gate=gate,sensitivity=specific,top1_code=vocabulary)
    baseline_delta = float(max(r['replay_logit_delta'] for r in data))
    eligible = all(all(details[t]['gate'].values()) for t in ('KITTI-V2','SportsMOT'))
    dest = pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(details=details,by_direction=by_direction,seal=sha(source),
                                       wall=z['wall'],GPUs=list(read(OUT/'admission.json')['devices']),
                                       n=len(data),new_calls=3*len(data),previous_joint_max_abs_logit_delta=baseline_delta,
                                       cold_teacher_cache_hits=0,eligible=eligible,GT_open_attempts=0))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 持续可见候选的裁决编码',
        f'复核全部 {len(data)} 个既有持续候选地址。三臂每址一次真实前向，固定画面、语义和冻结权重，'
        f'{len(z["workers"])} 张 A800 并行 GPU 阶段墙钟 {z["wall"]:.3f} 秒。'
        f'先封存概率再读 GT。生成 GT 打开次数为 0，教师缓存命中为 0。进入闭环验证：{eligible}。',
        pilot.table(['目标','读出','地址','GT真','TP','FP','正确删','错误删','正召回','Brier','准确率减原问法','95%区间'],table),
        pilot.table(['目标','GT真','地址','正反编码判断一致','平均回答词偏差（logit）'],sensitivity),
        pilot.table(['目标','问法','实际调用','视觉token','语言token','批数','前向秒','墙钟秒','峰值GiB'],execution),
        pilot.table(['目标','地址','原问法直接输出代码','正向编码直接输出代码','反向编码直接输出代码'],
                    [[target,stats['arms']['JOINT']['n'],*[stats['top1_code'][a] for a in ARMS]]
                     for target,stats in details.items()]),
        '两种编码表示同一判断，选项语义顺序固定。机器表的状态切面对应提名时的历史一致状态。'
        'ADDRESS_CODE 每址按 SHA 固定使用一个答案编码；TWO_FORWARD_DIAG 取两问的有符号 logit 均值，'
        '成本包含两次前向。以上为持续候选地址的配对效果，整集 HOTA 沿用正式官评。',
        f'原生产图像、提示、前缀与视觉 token 逐址复现；原问法与既往留档最大的原始 logit 差为 {baseline_delta:.6f}。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ))+'\n',encoding='utf-8')
    print({t:{'gate':r['gate'],'match':r['arms']['MATCH_CODE'],'rev':r['arms']['REVERSE_CODE'],
              'diag':r['arms']['TWO_FORWARD_DIAG']} for t,r in details.items()},flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','launch','worker','report'))
    parser.add_argument('--index',type=int)
    args = parser.parse_args()
    if args.phase=='launch':
        pilot.launch(OUT,__spec__.name,lambda s:'A800' in s['name'] and int(s['memory.free'])>=24*1024)
    elif args.phase=='worker':
        worker(args.index)
    else:
        globals()[args.phase]()
