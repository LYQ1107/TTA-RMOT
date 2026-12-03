"""Equal-token central versus peripheral feature pooling in a reused frozen Qwen encoding."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import os

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
import torch

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_verdict_code as prior
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_foveal_latent_evidence_20261203'
OUT = prior.OUT.with_name(NAME)
gaze, read, sha, write, pilot = prior.gaze, prior.read, prior.sha, prior.write, prior.pilot
ARMS = ('BASE', 'REUSE', 'CENTER', 'SHAM')
METHODS = ('BASE','CENTER','SHAM','UNTARGETED_DIFF','CONDITIONAL_DIFF')


def regions(h, w):
    row, column = np.indices((h,w), dtype=float)
    y,x = ((row+.5)/h).ravel(), ((column+.5)/w).ravel()
    center = np.flatnonzero((y>=.3)&(y<.7)&(x>=.3)&(x<.7))
    distance = (y-.5)**2+(x-.5)**2
    outer = np.argsort(-distance,kind='stable')[:len(center)]
    assert 0 < len(center) == len(outer) and not np.intersect1d(center,outer).size
    return center,outer


def pool_tokens(values, indices):
    indices = torch.as_tensor(indices,device=values.device)
    out = values.clone()
    out[indices] = values[indices].float().mean(0).to(values.dtype)
    return out


def encoded_control(features, deep, shapes, groups, merge):
    sizes = [t*(h//merge)*(w//merge) for t,h,w in shapes]
    assert sizes == [len(feat) for feat in features]
    assert all(len(d)==sum(sizes) for d in deep)
    foveal = np.cumsum(groups)-1
    labels = {a:{} for a in ('CENTER','SHAM')}
    masks=[]
    for i in foveal:
        t,h,w=shapes[i]
        assert t==1 and h%merge==0 and w%merge==0
        c,b = regions(h//merge,w//merge)
        labels['CENTER'][i],labels['SHAM'][i] = c,b
        masks.append(dict(grid=[h//merge,w//merge],center=c.tolist(),sham=b.tolist()))
    cohorts = {}
    for arm,positions in labels.items():
        result = tuple(pool_tokens(z,positions[i]) if i in positions else z for i,z in enumerate(features))
        secondary = [torch.cat(tuple(pool_tokens(z,positions[i]) if i in positions else z
                                     for i,z in enumerate(layer.split(sizes)))) for layer in deep]
        cohorts[arm] = (result,secondary)
    return cohorts,masks


def scores(values):
    raw = {k:pair[0]-pair[1] for k,pair in values.items()}
    base,center,sham = (raw[k] for k in ('BASE','CENTER','SHAM'))
    return dict(BASE=base,CENTER=center,SHAM=sham,
                UNTARGETED_DIFF=float(base+np.clip(base-center,-2,2)),
                CONDITIONAL_DIFF=float(base+np.clip(sham-center,-2,2)))


def contract():
    x = torch.arange(100*4,dtype=torch.float32).reshape(100,4)
    y = x+50
    affected,details = encoded_control((x,y),[torch.cat((x,y))+100],[(1,20,20)]*2,[2],2)
    assert len(details)==1 and len(details[0]['center'])==len(details[0]['sham'])==16
    assert set(details[0]['center']).isdisjoint(details[0]['sham'])
    for a,d in affected.items():
        idx = details[0][a.lower()]
        unaffected = np.ones(100,dtype=bool)
        unaffected[idx]=False
        assert torch.equal(d[0][0],x) and torch.equal(d[0][1][unaffected],y[unaffected])
        assert torch.equal(d[0][1][idx],y[idx].mean(0).expand(16,4))
        assert torch.equal(d[1][0],torch.cat((x,d[0][1]))+100)
    z=scores(dict(BASE=[0.,-1.],CENTER=[0.,1.],SHAM=[0.,0.]))
    assert z['CONDITIONAL_DIFF']==2. and z['UNTARGETED_DIFF']==3.
    print('PASS equal-area spatial pooling, untouched context, DeepStack and logit rules',flush=True)


def prepare():
    guard = gaze.generation_guard()
    contract()
    parent = prior.OUT/'plan.json'
    seal = prior.OUT/'before_GT.json'
    registered, earlier = read(parent), read(seal)
    assert not registered['GT_open_attempts'] and not earlier['GT_open_attempts'] and earlier['plan']==sha(parent)
    refs = registered['refs']
    units = registered['units']
    assert set(refs)==set(units) and sum(map(len,units.values()))==685
    assert all(sha(Path(p))==h for p,h in refs.values()) and not guard
    write(OUT/'plan.json',dict(units=units,refs=refs,source={str(parent):sha(parent),str(seal):sha(seal)},
          GT_open_attempts=0))
    print('SEALED existing 685 addresses',flush=True)


def run_batch(batch,backend,sham_first):
    rows,images,prompts = map(list,zip(*batch,strict=True))
    model = backend.model.model
    original_encoder = model.get_image_features
    traces = []
    def encode(pixel_values,image_grid_thw):
        original = original_encoder(pixel_values,image_grid_thw)
        traces.append((pixel_values,image_grid_thw,original))
        return original

    with patch.object(model,'get_image_features',encode):
        base = backend.forward(images,prompts)
    assert len(traces)==1 and len(base)==len(batch)
    pixels, grid, (features,deep) = traces[0]
    augmented,masks = encoded_control(features,deep,grid.tolist(),[len(x) for x in images],model.visual.spatial_merge_size)
    augmented['REUSE'] = (features,deep)
    trials = dict(BASE=base)
    # One original visual encoder run is the only source of features for these LM reads.
    order = ('REUSE','SHAM','CENTER') if sham_first else ('REUSE','CENTER','SHAM')
    for arm in order:
        reuse_hits = []
        def reuse(pixel_values,image_grid_thw):
            assert torch.equal(pixels,pixel_values) and torch.equal(grid,image_grid_thw)
            reuse_hits.append(True)
            return augmented[arm]
        with patch.object(model,'get_image_features',reuse):
            trials[arm] = backend.forward(images,prompts)
        assert len(reuse_hits)==1 and len(trials[arm])==len(batch)
    result=[]
    for i,r in enumerate(rows):
        values = {a:[trials[a][i]['yes_logit'],trials[a][i]['no_logit']] for a in ARMS}
        assert values['BASE']==values['REUSE']
        assert all(trials[a][i]['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA and
                   trials[a][i]['visual_tokens']==r['tokens'] and
                   trials[a][i]['language_tokens']==base[i]['language_tokens'] for a in ARMS)
        result.append(dict(r,logits=values,regions=masks[i]))
    stats = {}
    for arm,z in trials.items():
        stats[arm]=dict(examples=len(z),actual_encodes=len(z) if arm=='BASE' else 0,
                        vision_positions=sum(x['visual_tokens'] for x in z),
                        language_tokens=sum(x['language_tokens'] for x in z),
                        forward_seconds=z[0]['batch_forward_seconds'],peak=z[0]['allocated_peak_bytes'])
    return result,stats


def score_unit(name,rows,ref,teacher,signature):
    guard = gaze.generation_guard()
    root = OUT/'answers'/name
    seal,output = (root/k for k in ('sealed.json','scores.json'))
    if seal.exists():
        r = read(seal)
        assert not r['GT_open_attempts'] and r['plan']==signature and r['scores']==sha(output)
        return str(seal),sha(seal)
    begin = perf_counter()
    reference = prior.parent.indexed(ref)
    inputs = prior.render_unit(name,rows,reference,teacher,lambda p,_:p)
    render = perf_counter()-begin
    cost={arm:Counter() for arm in ARMS}
    records=[]
    for start in range(0,len(inputs),4):
        group = inputs[start:start+4]
        got,bill = run_batch(group,teacher.backend,(start//4)%2==1)
        records.extend(got)
        for arm,usage in bill.items():
            peak = cost[arm]['peak']
            cost[arm].update({k:v for k,v in usage.items() if k!='peak'})
            cost[arm]['peak']=max(peak,usage['peak'])
    assert len(records)==len(rows) and not guard
    write(output,records)
    write(seal,dict(scores=sha(output),plan=signature,cost=cost,render_seconds=render,
                   device=os.environ['CUDA_VISIBLE_DEVICES'],wall=perf_counter()-begin,cache_hits=0,
                   GT_open_attempts=len(guard),matching_unmodified_logits=True))
    return str(seal),sha(seal)


def worker(slot):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    path = OUT/'plan.json'
    sig = sha(path)
    plan = read(path)
    admission = read(OUT/'admission.json')
    assert admission['plan']==sig and not plan['GT_open_attempts']
    root = OUT/f'worker_{slot}'
    root.mkdir(parents=True,exist_ok=True)
    teacher = prior.parent.main.raw.IncrementalTeacher(pilot.ROOT,[],root/'unused.sqlite',pf_mode='FACE_V6')
    units = {}
    for name in admission['groups'][slot]:
        p,h = score_unit(name,plan['units'][name],plan['refs'][name],teacher,sig)
        units[p]=h
    proof = teacher.backend.seal_frozen()
    teacher.close()
    assert proof['frozen_parameters_unchanged'] and proof['final_parameter_sha256']==EXPECTED_WEIGHT_SHA and not guard
    write(root/'receipt.json',dict(weights=proof,units=units,GT_open_attempts=len(guard)))


def label_unit(item):
    from scripts.a800_face_proxy_risk import truth

    file,h,signature = item
    seal = Path(file)
    assert sha(seal)==h
    z = read(seal)
    assert not z['GT_open_attempts'] and not z['cache_hits'] and z['plan']==signature
    path = seal.with_name('scores.json')
    assert z['scores']==sha(path)
    d,v = seal.parts[-3:-1]
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    q = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
    address = {tuple(r):i for i,r in enumerate(md['videos'][v]['observations'])}
    output = []
    for r in read(path):
        logit = scores(r['logits'])
        prob = {k:float(expit(x)) for k,x in logit.items()}
        result = bool(y[q[r['query_id']],address[r['frame'],r['track']]])
        rep = max(abs(a-b) for a,b in zip(r['logits']['BASE'],r['previous_logit'],strict=True))
        group = pilot.recording(v) if target=='SportsMOT' else v
        assert r['logits']['BASE']==r['logits']['REUSE'] and max(r['causal_frames'])<=r['frame']
        output.append(dict(direction=d,video=v,recording=group,route=r['route'],target=target,
                           truth=result, state=bool(r['state']),prob=prob,logit=logit,
                           replay_gap=rep,frame=r['frame'],query=r['query_id'],track=r['track']))
    return d,output,z


def auc(y, logit):
    good = int(y.sum())
    bad = len(y)-good
    return float((rankdata(logit)[y].sum()-good*(good+1)/2)/(good*bad)) if good and bad else None


def summarize(records):
    y = np.array([x['truth'] for x in records],dtype=bool)
    high = np.array([x['prob']['BASE']>=.8 for x in records],dtype=bool)
    high_true, high_false = int((y&high).sum()), int((~y&high).sum())
    original = np.array([x['logit']['BASE'] for x in records])
    effect = np.array([x['logit']['SHAM']-x['logit']['CENTER'] for x in records])
    structure = dict(auroc_baseline=auc(y[high],original[high]),auroc_effect=auc(y[high],effect[high]))
    for kind,label in (('true',True),('false',False)):
        keep = high & (y==label)
        structure[kind] = dict(n=int(keep.sum()), within_clipped_flip_range=int((keep & (original<=2)).sum()),
                               average_effect=float(effect[keep].mean()) if keep.any() else None)
    grouped = defaultdict(list)
    for i,x in enumerate(records):
        grouped[x['recording']].append(i)
    intervals = records[0]['target']!='KITTI-V2'
    samples = np.random.RandomState(0).randint(len(grouped),size=(2000,len(grouped))) if intervals else None
    arms = {}
    for method in METHODS:
        p = np.array([x['prob'][method] for x in records])
        l = np.array([x['logit'][method] for x in records])
        selected = p>.5
        drop_true,drop_false = int((high&y&~selected).sum()),int((high&~y&~selected).sum())
        diff = (p-y)**2-(np.array([x['prob']['BASE'] for x in records])-y)**2
        bounds = None
        if intervals:
            clustered = np.array([[diff[ix].sum(),len(ix)] for _,ix in sorted(grouped.items())])
            resampled = clustered[samples].sum(1)
            bounds = np.quantile(resampled[:,0]/resampled[:,1],(.025,.975)).tolist()
        arms[method]=dict(brier=float(np.mean((p-y)**2)),brier_delta=float(diff.mean()),brier_delta_ci95=bounds,
                          auroc=auc(y,l),accuracy=float(np.mean(y==selected)),true=int((y&selected).sum()),
                          false=int((~y&selected).sum()),recall=float((y&selected).sum()/y.sum()) if y.any() else None,
                          high_true_removed=drop_true,high_false_removed=drop_false)
    return dict(n=len(y),positives=int(y.sum()),high_true=high_true,high_false=high_false,methods=arms,
                posthoc_high_confidence=structure)


def report():
    seal=OUT/'before_GT.json'
    z=read(seal)
    plan=OUT/'plan.json'
    assert z['plan']==sha(plan) and z['admission']==sha(OUT/'admission.json') and not z['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in (z['workers']|z['units']).items())
    assert all(sha(Path(p))==h for p,h in read(plan)['source'].items())
    started=perf_counter()
    with ProcessPoolExecutor(8) as ex:
        complete=list(ex.map(label_unit,[(p,h,z['plan']) for p,h in sorted(z['units'].items())]))
    rows=[r for _,part,_ in complete for r in part]
    assert len(rows)==685
    summaries={d:summarize([r for r in rows if r['direction']==d]) for d in sorted(gaze.PAIRS)}
    groups={t:summarize([r for r in rows if r['target']==t]) for t in ('Dance','KITTI-V2','SportsMOT')}
    gates,budgets,metrics,execution,saturation=[],{},{},[],[]
    for target,g in groups.items():
        recs=[r for d,_,r in complete if gaze.PAIRS[d][1]==target]
        budgets[target]={}
        g['rules']={}
        for a in ARMS:
            stats = {k:sum(r['cost'][a][k] for r in recs) for k in ('examples','actual_encodes','vision_positions',
                                                                    'language_tokens','forward_seconds')}
            stats['peak_GiB']=max(r['cost'][a]['peak'] for r in recs)/2**30
            budgets[target][a]=stats
            execution.append([target,a,*stats.values()])
        base = g['methods']['BASE']
        test = g['methods']['CONDITIONAL_DIFF']
        g['rules'] = dict(brier=test['brier_delta']<=-.01,auroc=test['auroc']>=base['auroc'],
                          retain_true=100*test['high_true_removed']<=g['high_true'],
                          remove_fp=g['high_false']>0 and 10*test['high_false_removed']>=g['high_false'])
        if target!='Dance':
            gates.append(all(g['rules'].values()))
        diagnostic = g['posthoc_high_confidence']
        for group in ('true','false'):
            s = diagnostic[group]
            saturation.append([target,group,s['n'],s['within_clipped_flip_range'],f"{s['average_effect']:+.3f}",
                               f"{diagnostic['auroc_baseline']:.3f}",f"{diagnostic['auroc_effect']:.3f}"])
    for name,g in (groups|summaries).items():
        metrics[name]=[[name,a,g['n'],g['positives'],f"{v['brier']:.4f}",f"{v['brier_delta']:+.4f}",
                    ci(v['brier_delta_ci95']),f"{v['auroc']:.3f}",f"{v['accuracy']:.3f}",
                    f"{v['recall']:.3f}",v['false'],f"{v['high_false_removed']}/{g['high_false']}",
                    f"{v['high_true_removed']}/{g['high_true']}"] for a,v in g['methods'].items()]
    gate=all(gates)
    timing=read(OUT/'admission.json')
    result=dict(seal=str(seal),seal_sha=sha(seal),groups=groups,directions=summaries,budgets=budgets,
                eligible_for_replay=gate,actual_vision_encodes=len(rows),language_examples=4*len(rows),
                gpu_seconds=z['wall'],posthoc_elapsed=perf_counter()-started,devices=timing['devices'],
                archived_raw_max_logit_difference=max(r['replay_gap'] for r in rows),
                GT_open_attempts=0,cache_hits=0,matched_reuse=True)
    write(PUBLIC/f'{NAME}.json',result)
    (PUBLIC/f'{NAME}.md').write_text('\n\n'.join((
        '# 同一次视觉编码的中央凹证据对照',
        f'固定 685 个已封存地址，使用原生产图片组和提示。两种区域池化臂共享原图一次冻结视觉编码。'
        f'全部 REUSE 的 Yes/No logits 与同批 BASE 逐位一致。进入跟踪复评的预登记门槛{"通过" if gate else "未通过"}。',
        table(['目标或方向','读出','样本','真匹配','Brier','Δ Brier','Δ 的 95% CI','AUROC','准确率','召回','误肯定',
               '高置信误肯定删除','高置信真肯定删除'],[r for m in metrics.values() for r in m]),
        '封存后在原高置信肯定中检查可纠正范围。若原 logit 差大于 2，预登记截断使该候选无法翻为否定。'
        '结构差取 SHAM 减 CENTER，这些分层数值仅用于解释覆盖和证据方向。',
        table(['目标','匹配真值','高置信地址','理论可翻转','平均结构差','原高置信排序 AUROC','结构差 AUROC'],saturation),
        table(['目标','臂','LM 样本','实际视觉编码样本','视觉位置数','语言 token','累计前向秒','峰值 GiB'],execution),
        f"同批 REUSE 为数值验证专用。池化臂不重新编码图像，额外语言前向成本单列。实际设备 {timing['devices']}，"
        f"队列墙钟 {z['wall']:.2f} 秒。当前 BASE 与历史同地址 logits 最大绝对差 {result['archived_raw_max_logit_difference']:.3f}。"
        '比较用同次编码的原始 BASE，保持相同批形状、视觉位置、权重与提示。生成 GT 打开和教师回答缓存命中均为 0。'
        '独立 GT 诊断于封存后完成。配对区间按录像 2,000 次、seed 0，KITTI 只给点估计。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果与封存]({NAME}.json)',
    ))+'\n')
    print({t:g['rules'] for t,g in groups.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('contract','prepare','launch','worker','report'))
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    if args.action=='launch':
        pilot.launch(OUT,__spec__.name,lambda s:'A800' in s['name'] and int(s['memory.free'])>=24*1024)
    elif args.action=='worker':
        worker(args.index)
    else:
        globals()[args.action]()
