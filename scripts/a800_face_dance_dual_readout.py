"""Retain exact direct answers and read an extra same-track state from the same encoded crop."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import os
import string
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

from scripts import a800_face_dance_state_live as state
from scripts import a800_face_dance_garment_live as live
from scripts import a800_face_dance_state_observation as sensor
from scripts.a800_face_kitti_numeric_motion import BrierMemory
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_dual_readout_20261203'
OUT = live.OUT.with_name(NAME)
read, sha, write, gaze = live.read, live.sha, live.write, live.gaze
parts, parent, primary = live.parts, live.parent, live.primary
ADDED = ('RAW_HELD','FIXED_ANY','RSI_ANY')


def select_images(pixels, grid, features, deep, indices, merge):
    sizes = grid.prod(-1).tolist()
    rows = pixels.split(sizes)
    tokens = [n//merge**2 for n in sizes]
    assert [len(a) for a in features]==tokens
    proj = [d.split(tokens) for d in deep]
    return (torch.cat([rows[i] for i in indices]), grid[indices], tuple(features[i] for i in indices),
            [torch.cat([layer[i] for i in indices]) for layer in proj])


class DualTeacher(live.LiveTeacher):
    def __init__(self,path):
        super().__init__(path)
        tok = self.client.backend.processor.tokenizer
        vocab = [tok.encode(a,add_special_tokens=False) for a in string.ascii_uppercase[:18]]
        assert all(len(a)==1 for a in vocab)
        self.side_ids = [a[0] for a in vocab]

    def begin(self,arm,episodes):
        self.dual = arm=='DUAL'
        super().begin('TEXT',episodes)
        if self.dual:
            self.matrix,self.menu = sensor.descriptions([r['query_text'] for r in episodes])
            assert len(self.menu)==len(self.side_ids)

    def side_indices(self,spec,requests):
        chosen = {}
        for i,r in enumerate(requests):
            if parts.description(r['query_text']) is not None:
                chosen.setdefault(r['track_id'],i)
        return list(chosen.values())

    def ask(self,spec,requests):
        if not self.dual:
            return super().ask(spec,requests)
        tick = perf_counter()
        subset = self.side_indices(spec,requests)
        if not subset:
            return super().ask(spec,requests)
        backend = self.client.backend
        model = backend.model.model
        encode = model.get_image_features
        prepare = self.client.prepare
        image_batches, tapes = [], []

        def capture_images(*args):
            z = prepare(*args)
            image_batches.append(z[1])
            return z

        def capture_encoder(pixel_values, image_grid_thw):
            original = encode(pixel_values,image_grid_thw)
            tapes.append((pixel_values,image_grid_thw,*original))
            return original

        with patch.object(model,'get_image_features',capture_encoder), patch.object(self.client,'prepare',capture_images):
            direct = super().ask(spec,requests)
        assert len(tapes)==1 and len(image_batches)==len(requests)
        px,grid,features,deep = select_images(*tapes[0],subset,model.visual.spatial_merge_size)
        serviced = []
        def reuse(pixel_values, image_grid_thw):
            assert torch.equal(px,pixel_values) and torch.equal(grid,image_grid_thw)
            serviced.append(True)
            return features,deep
        orders, prompts = [], []
        for i in subset:
            r = requests[i]
            q = self.index[r['query_id']]
            raw = f"{spec['video_id']}/{r['frame_id']}/{r['track_id']}/{q}/state"
            seed = int(sha256(raw.encode()).hexdigest()[:8],16)
            order = np.random.RandomState(seed).permutation(len(self.menu))
            variants = ' '.join(f'{letter}: {self.menu[k]}.' for letter,k in zip(string.ascii_uppercase,order))
            prompts.append('Look only at the central person. Which one outfit describes this person? '
                           +variants+' Answer with one letter only.')
            orders.append(order)
        outputs = []
        def collect(module,args,kw,z):
            outputs.extend(z.logits[:,-1,self.side_ids].detach().float().cpu().tolist())
        h = backend.model.register_forward_hook(collect,with_kwargs=True)
        try:
            with patch.object(model,'get_image_features',reuse):
                side = backend.forward([image_batches[i] for i in subset],prompts)
        finally:
            h.remove()
        assert len(serviced)==1 and len(side)==len(subset) and len(outputs)==len(subset)
        for i,order,raw,answer,prompt in zip(subset,orders,outputs,side,prompts,strict=True):
            assert answer['visual_tokens']==100 and answer['frozen_weight_sha256']==backend.weight_sha
            logits,p = sensor.report_probabilities(raw,order,self.matrix)
            direct[i].update(side_probability=p.tolist(),side_logits=logits.tolist(),
                             side_language=answer['language_tokens'],side_digest=sha256(prompt.encode()).hexdigest())
        clock = side[0]['batch_forward_seconds']
        self.usage.update(side_calls=len(side),side_forward=clock,side_language=sum(a['language_tokens'] for a in side),
                          side_lm_vision=sum(a['visual_tokens'] for a in side),dual_wall=perf_counter()-tick)
        self.usage['peak'] = max(self.usage['peak'],side[0]['allocated_peak_bytes'])
        return direct


def readouts(obs, held, baseline, observations):
    """Use only currently visible physical identities and earlier verified calibration."""
    tracks,cols = np.unique(obs[:,1],return_inverse=True)
    n = len(tracks)
    q = len(held)
    probability = np.full((q,n),np.nan)
    verdict = np.full((q,n),np.nan)
    previous = np.full(n,-2,dtype=int)
    memory = BrierMemory()
    directions = {a:baseline.copy() for a in ADDED}
    calibration = np.zeros(5)
    for frame,ix in parent.gaze.by_frame(obs).items():
        visible = cols[ix]
        ids = obs[ix,1]
        lost = visible[previous[visible]!=frame-1]
        probability[:,lost] = verdict[:,lost] = np.nan
        seen = observations.get(frame,[])
        verify = []
        if seen:
            place = {int(track):k for k,track in zip(visible,ids,strict=True)}
            for a,track,p,side in seen:
                candidate = place[track]
                old = probability[a,candidate]
                if np.isfinite(old):
                    w = memory.weight([track])[0,0]
                    verify.append((a,track,float(old),p,w))
                verdict[a,candidate] = p
            for a,track,p,side in seen:
                if side is not None:
                    probability[:,place[track]] = side
            for a,track,_,_ in seen:
                probability[a,place[track]] = np.nan
        side = probability[:,visible]
        if np.any(side>.5):
            accepted = ~(verdict[:,visible]<=.5)
            w = memory.weight(ids.tolist())[0]
            directions['RAW_HELD'][:,ix] |= (side>.5) & held[:,ix] & accepted
            directions['FIXED_ANY'][:,ix] |= (.25+.5*(side-.25)>.5) & accepted
            directions['RSI_ANY'][:,ix] |= (.25+w*(side-.25)>.5) & accepted
        for a,tr,old,p,w in verify:
            if memory.observe(a,tr,0,.25,old,p):
                calibration += [1.,(.25-p)**2,(old-p)**2,(.25+.5*(old-.25)-p)**2,
                                (.25+w*(old-.25)-p)**2]
        previous[visible] = frame
    return directions,calibration


def contract():
    sensor.contract()
    primary.contract()
    px=torch.arange(12).reshape(6,2)
    grid=torch.tensor([[1,2,1],[1,1,4]])
    fe=tuple(px.split([2,4]))
    d=[px+7]
    z,g,t,layer=select_images(px,grid,fe,d,[1,0],1)
    assert torch.equal(z,torch.cat((px[2:],px[:2]))) and torch.equal(g,grid[[1,0]])
    assert torch.equal(t[0],px[2:]) and torch.equal(layer[0],z+7)
    obs = np.array([[1,5],[1,6],[2,5],[2,6],[3,6],[4,5]])
    prior = np.zeros((2,6),dtype=bool)
    held = np.ones_like(prior)
    evidence = {1:[(0,5,.1,[.1,.9])],2:[(1,5,.2,None)],4:[(0,5,.1,[.1,.6])]}
    v, checks = readouts(obs,held,prior,evidence)
    for a in ADDED:
        assert v[a][1,:4].tolist()==[True,False,False,False]
        prefix=readouts(obs[:4],held[:,:4],prior[:,:4],{k:r for k,r in evidence.items() if k<=2})[0]
        assert np.array_equal(prefix[a],v[a][:,:4])
    assert checks[0]==1 and v['RAW_HELD'][1,-1] and not v['FIXED_ANY'][1,-1]
    print('PASS exact visual slicing, direct veto, branch LOTO, no cross-track rows and causal prefix',flush=True)


def evidence(actions,batches,qids):
    answers = {x['request_id']:x for b in batches for x in b['answers']}
    seen = defaultdict(list)
    for row in actions:
        f=row['frame_id']
        q=qids[row['query_id']]
        a=answers[row['key']]
        assert a['yes_probability']==row['probability'] and row['causal_frames']==[f] and not row['cache_hit']
        seen[f].append((q,row['track_id'],a['yes_probability'],a.get('side_probability')))
    return seen


def consume(c,root,teacher,md,*,journal=None,batches=None,cutoff=None,tag='F25',ranker_factory=None,record_order=False):
    d,v = c['pair'],c['evaluated_video']
    ranker=[]
    def make(*args):
        config=dict(reader=gaze.Reader(c),dest=root,tag=tag,mode='KEEP',video=v,record_order=record_order)
        g=primary.BudgetGaze(*args,**config) if ranker_factory is None else ranker_factory(*args,**config)
        ranker.append(g)
        return g
    extra={}
    _,actual,stats=gaze.stream(c,teacher,root,journal=journal,cutoff=cutoff,ranker_class=make,
                               extra_readouts=extra,external_budget=False,feature_root=gaze.INPUT/'student'/d)
    book=actual if journal is None else journal
    tape=teacher.batches if batches is None else batches
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    if 'width' not in bank:
        with Image.open(Path(bank['image_root'])/f'{int(obs[:,0].min()):06d}.png') as image:
            bank['width']=image.width
    held=gaze.outputs(c,extra['LEARNED']>0,ranker[0],md,limit=cutoff)['HOLD']
    if cutoff is not None:
        obs=obs[obs[:,0]<=cutoff]
        book=[x for x in book if x['frame_id']<=cutoff]
        tape=[x for x in tape if x['frame']<=cutoff]
    qids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    baseline=primary.dance_gate(held,obs,primary.events(book,qids))[0]['AFFIRMATIVE']
    outputs,fit=readouts(obs,held,baseline,evidence(book,tape,qids))
    if record_order:
        stats['order']=extra['DEPLOY_ORDER']
    return baseline,outputs,actual,stats,fit.tolist()


def mask_digest(mask):
    return sha256(np.packbits(mask.ravel()).tobytes()).hexdigest()


def run_dual(u,t,*,tag='F25',run_root=OUT,methods=ADDED,reference=True,replay=consume):
    guard=gaze.generation_guard()
    c=u['case']
    d,v=c['pair'],c['evaluated_video']
    folder=run_root/d/v
    receipt=folder/'dual_sealed.json'
    if receipt.exists():
        old=read(receipt)
        assert not old['GT_open_attempts'] and all(sha(folder/p)==h for p,h in old['files'].items())
        return str(receipt),sha(receipt)
    folder.mkdir(parents=True,exist_ok=True)
    md=gaze.subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    assert sha(Path(c['temporal_queries']))==c['temporal_queries_sha256'] and len(md['episodes'])==17
    t.begin('DUAL',md['episodes'])
    start=perf_counter()
    baseline,outputs,actions,stats,fit=replay(c,folder,t,md,tag=tag)
    wall=perf_counter()-start
    assert len(actions)==stats['actual_calls']==t.usage['calls'] and t.usage['tokens']==100*len(actions)
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    shorter,preview,*_=replay(c,folder,None,md,journal=actions,batches=t.batches,cutoff=cut,tag=tag)
    np.testing.assert_array_equal(baseline[:,obs[:,0]<=cut],shorter)
    source,exact=None,{}
    if reference:
        previous_seal=live.OUT/d/v/'TEXT'/'sealed.json'
        control=read(previous_seal)
        assert not control['GT_open_attempts']
        assert sha(previous_seal.parent/'actions.json')==control['files']['actions.json']
        previous=read(previous_seal.parent/'actions.json')
        dest=previous_seal.parent/'predictions'
        assert sha(dest/'predictions_seal.json')==control['files']['predictions/predictions_seal.json']
        old=gaze.mask_from_seal(dest,md)
        exact=dict(replies=actions==previous,output=bool(np.array_equal(old,baseline)))
        source=sha(previous_seal)
    direct_digest=mask_digest(baseline)
    write(folder/'dual_actions.json',actions)
    write(folder/'dual_batches.json',t.batches)
    tasks=[]
    files=['dual_actions.json','dual_batches.json']
    for a in methods:
        x=outputs[a]
        np.testing.assert_array_equal(x[:,obs[:,0]<=cut],preview[a])
        assert np.all(x>=baseline)
        dest=folder/a/'predictions'
        gaze.seal_mask(dest,md,x.ravel(),target='Dance',model=gaze.PAIRS[d][0],method=a,GT_open_attempts=0)
        tasks.append(dict(pair=d,video=v,method=a,folder=str(dest)))
        files.append(f'{a}/predictions/predictions_seal.json')
    assert not guard
    write(receipt,dict(tasks=tasks,source=source,exact=exact,direct_digest=direct_digest,tag=tag,fit=fit,calls=len(actions),
                       cost=dict(t.usage),wall=wall,files={p:sha(folder/p) for p in files},GT_open_attempts=0))
    print(d,v,'DUAL',len(actions),t.usage['side_calls'],fit[0],exact,round(wall,2),flush=True)
    return str(receipt),sha(receipt)


def worker(slot):
    guard=gaze.generation_guard()
    parts.configure_worker()
    cases,source=live.harness()
    plan=read(OUT/'admission.json')
    assert plan['source']==source and not plan['GT_open_attempts']
    start=perf_counter()
    teacher=DualTeacher(OUT/f'worker_{slot}.sqlite')
    pins={}
    for i in plan['shards'][slot]:
        for a in (('TEXT','DUAL') if i%2==0 else ('DUAL','TEXT')):
            if a=='TEXT':
                p,h=live.unit(cases[i],teacher,'TEXT',run_root=OUT)
            else:
                p,h=run_dual(cases[i],teacher)
            pins[p]=h
    teacher.hook.remove()
    proof=teacher.client.backend.seal_frozen()
    assert not guard and proof['frozen_parameters_unchanged'] and not teacher.client.stats['cache_hits']
    write(OUT/f'worker_{slot}.json',dict(units=pins,proof=proof,elapsed=perf_counter()-start,GT_open_attempts=0))


def launch():
    contract()
    guard=gaze.generation_guard()
    cases,source=live.harness()
    devices,inventory=parts.admit()
    assert devices
    marker=OUT/'admission.json'
    if not marker.exists():
        load=np.zeros(len(devices))
        shards=[[] for _ in devices]
        for i,r in sorted(enumerate(cases),key=lambda t:-t[1]['case']['logical_budget']):
            slot=np.argmin(load)
            shards[slot].append(i)
            load[slot]+=30+r['case']['logical_budget']
        write(marker,dict(source=source,inventory=inventory,gpus=devices,shards=shards,GT_open_attempts=0))
    plan=read(marker)
    assert plan['source']==source and not plan['GT_open_attempts']
    jobs=[(i,d) for i,d in enumerate(plan['gpus']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(g in devices for _,g in jobs)
    t=perf_counter()
    def run(job):
        slot,g=job
        with (OUT/f'worker_{slot}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_dance_dual_readout','worker',str(slot)],
                           stdout=fd,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    files,workers={},{}
    for i in range(len(plan['gpus'])):
        p=OUT/f'worker_{i}.json'
        z=read(p)
        assert not z['GT_open_attempts'] and z['proof']['frozen_parameters_unchanged']
        workers[str(p)]=sha(p)
        files.update(z['units'])
    assert not guard and len(files)==100
    write(OUT/'before_GT.json',dict(units=files,workers=workers,admission=sha(marker),gpus=plan['gpus'],
                                  wall=perf_counter()-t,GT_open_attempts=0))
    print('SEALED',len(files),'actual runs with 200 complete predictions',flush=True)


def truth_counts(job):
    from scripts.a800_face_dance_scene_switch_report import label_presence
    d,v,paths=job
    md=gaze.subset_metadata('Dance',v)
    present,_,truth=label_presence(md,v)
    base=gaze.mask_from_seal(Path(paths['TEXT']),md)
    stats={}
    for a in ADDED:
        x=gaze.mask_from_seal(Path(paths[a]),md)
        extra=x & ~base
        stats[a]=[int((extra&truth).sum()),int((extra&~truth).sum()),int(extra[~present].sum())]
    return d,v,stats


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    file=OUT/'before_GT.json'
    z=read(file)
    assert not z['GT_open_attempts'] and z['admission']==sha(OUT/'admission.json')
    assert all(sha(Path(p))==h for p,h in (z['workers']|z['units']).items())
    runs,tasks={},[]
    for p in z['units']:
        path=Path(p)
        u=read(path)
        assert not u['GT_open_attempts'] and all(sha(path.parent/k)==v for k,v in u['files'].items())
        for r in u.get('tasks',[u.get('task')]):
            gaze.verify_predictions(Path(r['folder']))
            runs[r['pair'],r['video'],r['method']]=(r,u)
            tasks.append(r)
    assert len(tasks)==len(runs)==200
    official=evaluate_many(tasks,max_workers=16,use_cache=False)
    pins={}
    for task in tasks:
        dest=Path(task['folder'])
        proof=dest/'official_completion.json'
        label=read(proof)
        assert label['status']=='PASS' and label['prediction_seal_sha256']==sha(dest/'predictions_seal.json')
        assert label['detailed_sha256']==sha(dest/'results/pedestrian_detailed.csv')
        pins[str(proof)]=sha(proof)
    write(OUT/'official_receipts.json',dict(source=sha(file),receipts=pins))
    ref=read(live.OUT/'before_GT.json')
    proof=read(live.OUT/'official_receipts.json')
    assert proof['source']==sha(live.OUT/'before_GT.json')
    assert all(sha(Path(p))==h for p,h in proof['receipts'].items())
    for p,h in ref['sets'].items():
        if Path(p).parent.name=='WHOLE':
            assert sha(Path(p))==h
            u=read(Path(p)); r=u['task']
            runs[r['pair'],r['video'],'WHOLE']=(r,u)
    assert len(runs)==250
    methods=('WHOLE','TEXT',*ADDED)
    scores,paired,cost,numerics,fit,gates,cases={},{},{},{},{},{},{}
    for d in parent.DIRECTIONS:
        clips=sorted({v for a,v,_ in runs if a==d})
        assert len(clips)==25
        by_clip=defaultdict(dict)
        scores[d],cost[d]={},{}
        for a in methods:
            block=[runs[d,v,a] for v in clips]
            scores[d][a],values,error=result([r for r,_ in block])
            assert error==0. and len(values)==25
            for v,x in values.items():
                by_clip[v][a]=x
        for a,lookup in (('TEXT','TEXT'),('DUAL','RAW_HELD')):
            block=[runs[d,v,lookup][1] for v in clips]
            sums=Counter()
            for u in block:
                sums.update(u['cost'])
                sums.update(wall=u['wall'])
            sums['peak']=max(u['cost']['peak'] for u in block)
            cost[d][a]=dict(sums)
        subsets=[('RSI_ANY','WHOLE'),('RSI_ANY','FIXED_ANY'),('RSI_ANY','TEXT'),
                 ('FIXED_ANY','TEXT'),('RAW_HELD','TEXT'),('RAW_HELD','WHOLE')]
        paired[d]={f'{a}-{b}':parent.archive.intervals(by_clip,a,b,False) for a,b in subsets}
        numerics[d]={v:runs[d,v,'RSI_ANY'][1]['exact'] for v in clips}
        fit[d]=np.sum([runs[d,v,'RSI_ANY'][1]['fit'] for v in clips],axis=0).tolist()
        equal=all(len({(u['calls'],u['cost']['tokens']) for _,u in (runs[d,v,a] for a in methods)})==1
                  for v in clips)
        gates[d]=dict(exact_direct=all(all(v.values()) for v in numerics[d].values()),equal_cost=equal,
                      positive=paired[d]['RSI_ANY-WHOLE']['ci95'][0]>0.,
                      detre=scores[d]['RSI_ANY']['DetRe']>=scores[d]['WHOLE']['DetRe']-1.,
                      above_text=paired[d]['RSI_ANY-TEXT']['delta']>=0.)
        jobs=[(d,v,{a:runs[d,v,a][0]['folder'] for a in methods}) for v in clips]
        with ProcessPoolExecutor(10) as pool:
            exact={v:z for _,v,z in pool.map(truth_counts,jobs)}
        cases[d]={a:np.sum([x[a] for x in exact.values()],axis=0).tolist() for a in ADDED}
    final=dict(scores=scores,comparisons=paired,cost=cost,numerics=numerics,calibration=fit,extra=cases,gates=gates,
               pass_gate=all(all(g.values()) for g in gates.values()),gpus=z['gpus'],wall=z['wall'],official=official,
               author=sha(file),official_author=sha(OUT/'official_receipts.json'),GT_open_attempts=0,recompute_error=0.)
    write(parts.PUBLIC/(NAME+'.json'),final)
    report(final)
    print('RESULT',{d:{a:r['HOTA'] for a,r in x.items()} for d,x in scores.items()},gates,flush=True)


def report(z):
    metrics=('HOTA','DetA','DetRe','AssA','IDF1','TP50','FP50','rows')
    fields=('calls','tokens','side_calls','language','side_language','side_lm_vision','forward','side_forward','wall')
    lines = [
        '# 同次视觉编码的直接答复与状态旁证',
        '两向各 25 个完整 DEV 录像，425 个表达。'
        + ('通过预注册精度条件。' if z['pass_gate'] else '未通过全部预注册精度条件。'),
        table(['方向','方案',*metrics],[[d,a,*[r[m] for m in metrics]] for d,x in z['scores'].items() for a,r in x.items()]),
        table(['方向','比较','HOTA 差','95% 录像区间'],
              [[d,a,r['delta'],ci(r['ci95'])] for d,x in z['comparisons'].items() for a,r in x.items()]),
        table(['方向','方案',*fields,'峰值 GiB'],
              [[d,a,*[r.get(k,0) for k in fields],r['peak']/1024**3] for d,x in z['cost'].items() for a,r in x.items()]),
        table(['方向','方案','附加真匹配','附加未匹配','其中空表达'],
              [[d,a,*r] for d,x in z['extra'].items() for a,r in x.items()]),
        table(['方向','可评分配对','空基线 Brier','状态 Brier','固定混合 Brier','LOTO 混合 Brier'],
              [[d,int(v[0]),*[x/v[0] if v[0] else '—' for x in v[1:]]] for d,v in z['calibration'].items()]),
        table(['方向','原答复及输出完全一致','费用逐录像配平','相对整句 HOTA 区间下界为正',
               'DetRe 损失 ≤1','相比 TEXT 不下降'],
              [[d,*['通过' if a else '未过' for a in g.values()]] for d,g in z['gates'].items()]),
        '200 套预测先封存再独立官评，固定前缀重放，复算差 0。附加问答仅复用当前同一编码，语言模型的新增计算按实测列出。'
        '生成 GT 打开、未来帧、跨帧缓存命中均为零。真匹配用固定 IoU 口径，2,000 次录像聚类，seed 0。',
        f'GPU {z["gpus"]}，队列时间 {z["wall"]:.2f} 秒。wall 从封存的前端特征起算，DUAL 含三个读出的解析时间。'
        '逐时刻验证状态分支未调用视觉塔。各读出的模型和视觉预算相同。',
        f'归档路径 `{OUT}`。'
    ]
    (parts.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    parser.add_argument('slot',type=int,nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.slot)
    else:
        globals()[args.phase]()
