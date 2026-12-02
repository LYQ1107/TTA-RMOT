"""Separate paid slot removal, insertion and propagation using sealed paired answers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_persistence_allocation_pilot as measured
from scripts.a800_face_measurement_tables import table

NAME = 'face_reply_mediation_20261203'
OUT = measured.OUT.with_name(NAME)
PUBLIC = measured.PUBLIC
prior, archive = measured.prior, measured.archive
gaze, read, sha, write = measured.gaze, measured.read, measured.sha, measured.write
MODES = ('DONOR','JOINT','DROP','INSERT','LOCAL','ROUTE_ID','GUARDED_ID')


def route(row):
    return classify_semantic_cortical_route(row['query_text'],row['view'])[0]


def key(row):
    return row['frame_id'],row['query_id'],row['track_id']


def intervention_cost(source, learned):
    return 2*source*(1-source)+2*learned*(1-learned)+np.abs(source-learned)


def direct_scope(obs, base, all_answers, local):
    """A local answer remains usable only within the visible run until a new answer."""
    positions = defaultdict(list)
    for i,(f,tr) in enumerate(obs):
        positions[int(tr)].append(i)
    events = defaultdict(list)
    for f,q,tr,answer in all_answers:
        events[q,tr].append((f,answer,(f,q,tr) in local))
    result = base.copy()
    for (q,tr), observations in events.items():
        if not any(r[2] for r in observations):
            continue
        ix = np.asarray(positions[tr])
        time = obs[ix,0]
        run = np.maximum.accumulate(np.r_[time[0],np.where(np.diff(time)>1,time[1:],time[0])])
        start,p,eligible = map(np.asarray,zip(*observations,strict=True))
        recent = np.searchsorted(start,time,side='right')-1
        valid = (recent>=0)&(start[recent]>=run)&eligible[recent]&((p[recent]>=.8)|(p[recent]<=.2))
        result[q,ix[valid]] = p[recent[valid]]>=.8
    return result


def contract():
    obs=np.array([(f,k) for f in (0,1,2,4,5,6) for k in (7,8)])
    base=np.zeros((2,len(obs)),bool)
    base[1]=True
    rows=[(0,0,7,.95),(2,0,7,.45),(4,0,7,.95),(5,0,7,.3),(6,0,7,.92),(0,1,8,.1)]
    local={(0,0,7),(4,0,7),(6,0,7),(0,1,8)}
    mask=direct_scope(obs,base,rows,local)
    assert np.flatnonzero(mask[0]).tolist()==[0,2,6,10]
    assert np.flatnonzero(~mask[1]).tolist()==[1,3,5]
    np.testing.assert_array_equal(mask[:,:6],direct_scope(obs[:6],base[:,:6],rows[:2]+rows[-1:],local))
    value=intervention_cost(np.array([.9,.5,.2]),np.array([.9,.5,.8]))
    assert value[-1]>value[1]>value[0]
    print('PASS answer scopes, consecutive visibility, current reply order, donor cost and prefix',flush=True)


class Packets:
    def __init__(self, original, alternate, mode, *, archived_reference=False):
        self.old = measured.batches(original)
        self.other = measured.batches(alternate)
        self.mode = mode
        self.changed = {}
        for frame,d in self.old.items():
            j = self.other[frame]
            assert len(d)==len(j)
            assert all(a['view']==b['view'] and a['frame_id']==b['frame_id'] for a,b in zip(d,j,strict=True))
            changes = [i for i,(a,b) in enumerate(zip(d,j,strict=True)) if key(a)!=key(b)]
            if changes:
                assert changes==[0] and not j[0]['cache_hit']
                assert archived_reference or not d[0]['cache_hit']
                self.changed[frame] = j[0]

    def ask(self, spec, requests):
        f = requests[0]['frame_id']
        donor = self.old[f]
        measured_slot = self.other[f]
        answers = []
        for i, req in enumerate(requests):
            choice = measured_slot[i] if self.mode=='JOINT' else donor[i]
            if self.mode!='JOINT' and key(req)!=key(choice):
                assert i==0 and key(req)==key(measured_slot[i])
                choice=measured_slot[i]
            assert measured.address(choice)==measured.address(req)
            assert max(choice['causal_frames'])<=f
            answers.append(dict(yes_probability=choice['probability'],request_id=choice['key'],
                                cache_hit=True,clip={'causal_frames':choice['causal_frames']}))
        return answers


class Controlled(measured.SlotRanker):
    def __init__(self,*args,packets,mode,device,**kwargs):
        self.schur_device = device
        book = packets.other if mode=='JOINT' else packets.old
        super().__init__(*args,arm='DONOR',original=[x for v in book.values() for x in v],**kwargs)
        self.packets = packets
        self.intervention = mode
        self.confirmed = set()
        self.rejected = set()
        self.local = set()
        self.traces = []

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        alt = self.packets.changed.get(frame)
        mode = self.intervention
        if alt is not None and mode not in ('DONOR','JOINT'):
            current=list(self.packets.old[frame])
            existing=current[0]
            new = mode in ('INSERT','LOCAL')
            data=dict(frame=int(frame),eligible_route=route(existing)==route(alt))
            if mode in ('ROUTE_ID','GUARDED_ID') and data['eligible_route']:
                new=True
                if mode=='GUARDED_ID':
                    where={int(tr):i for i,tr in enumerate(tracks)}
                    q,k=[np.array(i,dtype=int) for i in zip(*[(self.ids[r['query_id']],where[r['track_id']])
                                                     for r in (existing,alt)],strict=True)]
                    post=intervention_cost(expit(margin[q,k].astype(float)),prediction[q,k])
                    var=sum(w*s.variance(c,q,k) for w,s,c in zip(mix,self.streams,crosses,strict=True))
                    scores=post*np.sqrt(np.maximum(var,0))
                    anchored=existing['query_id'] in self.confirmed
                    new=bool(anchored and scores[1]>scores[0])
                    data.update(anchor=anchored,values=scores.tolist())
            if new:
                current[0]=alt
                self.clock[frame]=current
            shot = current[0]
            name=(int(frame),self.ids[shot['query_id']],int(shot['track_id']))
            if mode=='DROP':
                self.rejected.add(name)
            elif mode in ('LOCAL','GUARDED_ID') and new:
                self.local.add(name)
            self.traces.append(dict(data,replaced=new))
        self.modify_clock(frame,tracks,logits,prediction,crosses,mix,batch,descriptors)
        return super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)

    def modify_clock(self,frame,tracks,logits,prediction,crosses,mix,batch,descriptors):
        pass

    def local_evidence(self,frame,tracks,q,k,y):
        asked=[(int(frame),int(a),int(tracks[b])) for a,b in zip(q,k,strict=True)]
        keep=[i for i,r in enumerate(asked) if r not in self.rejected and r not in self.local]
        if len(keep)<len(q):
            assert frame in self.times and not self.routes and not self.tested and not self.selected_pairs
            self.pending=[self.pending[i] for i in keep]
            self.measured=[self.measured[i] for i in keep]
        reverse={n:name for name,n in self.ids.items()}
        for i,(_,a,tr) in enumerate(asked):
            if (int(frame),a,tr) not in self.rejected and y[i]>=.8:
                self.confirmed.add(reverse[a])
        selected=np.asarray(keep,dtype=int)
        return super().local_evidence(frame,tracks,q[selected],k[selected],y[selected])


def prepare():
    guard=gaze.generation_guard()
    stamp=measured.OUT/'before_GT.json'
    plan=measured.OUT/'plan.json'
    old=read(stamp)
    base=read(plan)
    assert old['input']==sha(plan) and not old['GT_open_attempts'] and not base['GT_open_attempts']
    endpoints=defaultdict(dict)
    for file,h in old['all_units'].items():
        p=Path(file)
        rec=read(p)
        assert sha(p)==h and not rec['GT_open_attempts']
        t=rec['task']
        endpoints[t['pair'],t['video']][t['method']]=[str(p),h]
    items=[]
    for r in base['units']:
        c=r['case']
        d,v=c['pair'],c['evaluated_video']
        m=endpoints[d,v]
        assert set(m)==set(measured.ARMS)
        items.append(dict(r,refs={k:m[k] for k in ('DONOR','JOINT','ID')}))
    assert len(items)==12 and not guard
    write(OUT/'plan.json',dict(source=sha(stamp),measured_plan=sha(plan),units=items,GT_open_attempts=0))
    print('Matched input panel pinned, 12 units',flush=True)


def validated(plan,arm):
    file,pin=plan['refs'][arm]
    p=Path(file)
    rec=read(p)
    assert sha(p)==pin and not rec['GT_open_attempts']
    assert all(sha(p.parent/f)==h for f,h in rec['files'].items())
    return rec,read(p.parent/'actions.json')


def stream(plan, mode, device, root, packets, *, journal=None, cutoff=None, ranker=Controlled):
    root.mkdir(parents=True,exist_ok=True)
    c=plan['case']
    d,t,v=c['pair'],c['target'],c['evaluated_video']
    md=gaze.subset_metadata(t,v)
    bank=md['videos'][v]
    values=read(Path(c['temporal_queries']))['queries']
    names=[q['query_id'] for q in values]
    assert names==[q['expression_id'] for q in md['episodes']]
    types = prior.typed_candidates(bank)[0] if t=='KITTI-V2' else None
    classes = dict(zip((int(o[1]) for o in bank['observations']),map(int,types))) if types is not None else {}
    kinds = [prior.intent(q['query_text'])[0] if types is not None else 0 for q in values]
    models=[]
    def factory(*args):
        r=ranker(*args,case=c,times=plan['times'],ids=names,views=[x['view'] for x in values],
                 kinds=kinds,classes=classes,root=root,packets=packets,mode=mode,device=device)
        models.append(r)
        return r
    output={}
    _,actions,state=gaze.stream(c,packets,root,cutoff=cutoff,journal=journal,ranker_class=factory,
                               feature_root=gaze.INPUT/'student'/d,extra_readouts=output,external_budget=False)
    paid=actions if journal is None else [r for r in journal if cutoff is None or r['frame_id']<=cutoff]
    model,=models
    def addr(a):
        return int(a['frame_id']),model.ids[a['query_id']],int(a['track_id'])
    deployed=[a for a in paid if addr(a) not in model.rejected and addr(a) not in model.local]
    mask=prior.masks(c,md,deployed,output,model,cutoff)
    obs=np.asarray(bank['observations'])
    if cutoff is not None:
        obs=obs[obs[:,0]<=cutoff]
    if model.local:
        mask=direct_scope(obs,mask,[(*addr(a),a['probability']) for a in paid],model.local)
    return md,mask,actions,state,model


def one(plan,mode,device):
    guard=gaze.generation_guard()
    c=plan['case']
    d,t,v=c['pair'],c['target'],c['evaluated_video']
    root=OUT/mode/d/v
    sealed=root/'sealed.json'
    if sealed.exists():
        rec=read(sealed)
        assert rec['input']==sha(OUT/'plan.json') and not rec['GT_open_attempts']
        assert all(sha(root/name)==h for name,h in rec['files'].items())
        return str(sealed),sha(sealed)
    base,donor=validated(plan,'DONOR')
    opposite='ID' if mode in ('ROUTE_ID','GUARDED_ID') else 'JOINT'
    side,other=validated(plan,opposite)
    packets=Packets(donor,other,mode)
    common=sum(a['probability']!=b['probability'] for a,b in zip(donor,other,strict=True) if key(a)==key(b))
    start=perf_counter()
    md,mask,actions,stats,model=stream(plan,mode,device,root,packets)
    seconds=perf_counter()-start
    assert len(actions)==plan['logical']==stats['actual_calls']==len(donor)
    assert [(a['frame_id'],a['view']) for a in actions]==[(r['frame_id'],r['view']) for r in donor]
    obs=np.asarray(md['videos'][v]['observations'])
    cut=int((obs[0,0]+obs[-1,0])//2)
    if mode in ('DONOR','JOINT'):
        ref=base if mode=='DONOR' else side
        expected=gaze.mask_from_seal(Path(ref['task']['folder']),md)
        if not np.array_equal(mask,expected) and device!='cpu':
            print('CPU REPLAY FALLBACK',d,v,mode,int((mask!=expected).sum()),flush=True)
            md,mask,actions,stats,model=stream(plan,mode,'cpu',root/'fallback',packets)
            device='cpu'
        np.testing.assert_array_equal(mask,expected)
        for a,b in zip(donor if mode=='DONOR' else other,actions,strict=True):
            assert measured.address(a)==measured.address(b) and a['probability']==b['probability']
        task=dict(ref['task'])
    else:
        output=root/'prediction'
        gaze.seal_mask(output,md,mask.ravel(),target=t,model=gaze.PAIRS[d][0],method=mode,
                       GT_open_attempts=len(guard))
        gaze.verify_predictions(output)
        task=dict(pair=d,video=v,method=mode,folder=str(output))
    _,prefix,_,_,hist=stream(plan,mode,device,root/'prefix',packets,journal=actions,cutoff=cut)
    np.testing.assert_array_equal(mask[:,obs[:,0]<=cut],prefix)
    assert hist.traces==[r for r in model.traces if r['frame']<=cut]
    diff_route=sum(route(a)!=route(b) for a,b in zip(donor,actions,strict=True))
    if mode in ('ROUTE_ID','GUARDED_ID'):
        assert diff_route==0
    assert not guard
    if mode=='DROP':
        assert len(model.rejected)==len(packets.changed)
    for f,x in [('actions.json',actions),('traces.json',model.traces)]:
        write(root/f,x)
    pin=sha(Path(task['folder'])/'predictions_seal.json')
    write(sealed,dict(task=task,prediction=pin,input=sha(OUT/'plan.json'),device=device,
         seconds=seconds,GT_open_attempts=0,queries=len(md['episodes']),logical=len(actions),
         actual_new_calls=0,original_batch_tokens=base['cost']['tokens'],common_reply_differences=common,
         address_changes=sum(key(a)!=key(b) for a,b in zip(donor,actions,strict=True)),
         route_changes=diff_route,discarded=len(model.rejected),local=len(model.local),
         potential_replacements=len(packets.changed),
         files={f:sha(root/f) for f in ('actions.json','traces.json')}))
    print('SEALED',d,v,mode,device,seconds,flush=True)
    return str(sealed),sha(sealed)


def worker(i):
    from scripts.a800_face_causal_pareto_kd import configure

    configure()
    guard=gaze.generation_guard()
    p=read(OUT/'admission.json')
    bank=read(OUT/'plan.json')['units']
    assert p['input']==sha(OUT/'plan.json')
    paths={}
    for j,arm in p['shards'][i]:
        r=bank[j]
        # Small fixed-clock models are faster on CPU. Larger histories use the tested FP64 path.
        device='cuda' if r['logical']>=2000 else 'cpu'
        f,h=one(r,arm,device)
        paths[f]=h
    assert not guard
    write(OUT/f'worker_{i}.json',dict(units=paths,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    ref=OUT/'plan.json'
    p=OUT/'admission.json'
    units=read(ref)['units']
    assert read(ref)['source']==sha(measured.OUT/'before_GT.json')
    cards,snapshot=gaze.admit()
    assert cards
    if not p.exists():
        shifts=[[] for _ in cards]
        load=np.zeros(len(cards))
        jobs=sorted(((n,m) for n in range(len(units)) for m in MODES),key=lambda x:-units[x[0]]['logical'])
        for n,m in jobs:
            k=int(load.argmin())
            shifts[k].append([n,m])
            load[k]+=units[n]['logical']
        write(p,dict(cards=cards,shards=shifts,input=sha(ref),audit=snapshot))
    ready=read(p)
    assert ready['input']==sha(ref)
    todo=[(n,g) for n,g in enumerate(ready['cards']) if not (OUT/f'worker_{n}.json').exists()]
    assert all(g in cards for _,g in todo)
    def run(x):
        i,g=x
        with (OUT/f'worker_{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_reply_mediation','worker','--slot',str(i)],
                 env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    t0=perf_counter()
    if todo:
        with ThreadPoolExecutor(len(todo)) as executor:
            list(executor.map(run,todo))
    found={}
    for i in range(len(ready['cards'])):
        r=read(OUT/f'worker_{i}.json')
        assert not r['GT_open_attempts']
        found.update(r['units'])
    assert len(found)==len(units)*len(MODES) and not guard
    write(OUT/'before_GT.json',dict(input=sha(ref),admission=sha(p),units=found,
               wall=perf_counter()-t0,GT_open_attempts=0,new_calls=0))
    print('All causal intervention predictions sealed',len(found),flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_proxy_risk import truth

    file=OUT/'before_GT.json'
    reg=read(file)
    assert not reg['GT_open_attempts'] and reg['input']==sha(OUT/'plan.json')
    rows=[]
    parents={}
    for f,h in reg['units'].items():
        p=Path(f)
        rec=read(p)
        assert sha(p)==h and not rec['GT_open_attempts'] and not rec['actual_new_calls']
        assert all(sha(p.parent/f)==h for f,h in rec['files'].items())
        assert sha(Path(rec['task']['folder'])/'predictions_seal.json')==rec['prediction']
        rows.append(rec)
        task=rec['task']
        parents[task['method'],task['pair'],task['video']]=p.parent
    tasks=[x['task'] for x in rows if x['task']['method'] not in ('DONOR','JOINT')]
    official_path=OUT/'official.json'
    if not official_path.exists():
        result_official=evaluate_many(tasks,max_workers=16,use_cache=False)
        assert result_official['evaluated_tasks']==60 and not result_official['cache_hits']
        write(official_path,dict(source=sha(file),official=result_official))
    proof=read(official_path)
    assert proof['source']==sha(file)
    stats, movements, data = {},[],[]
    by={(r['task']['method'],r['task']['pair'],r['task']['video']):r for r in rows}
    for d,(_,target) in gaze.PAIRS.items():
        v=sorted({a[2] for a in by if a[1]==d})
        stats[d]={}
        for arm in MODES:
            selected=[by[arm,d,n] for n in v]
            metrics,_,error=result([r['task'] for r in selected])
            assert error==0
            stats[d][arm]=metrics
            data.extend([d,x['task']['video'],arm,x['device'],x['logical'],x['address_changes'],x['route_changes'],
                         x['potential_replacements'],x['discarded'],x['local'],x['common_reply_differences'],x['seconds']]
                        for x in selected)
        for n in v:
            md=gaze.subset_metadata(target,n)
            labels=truth(md,target,n)
            masks={arm:gaze.mask_from_seal(Path(by[arm,d,n]['task']['folder']),md) for arm in MODES}
            obs=np.asarray(md['videos'][n]['observations'])
            query={e['expression_id']:i for i,e in enumerate(md['episodes'])}
            local_root=parents['LOCAL',d,n]
            book=read(local_root/'actions.json')
            changed={r['frame'] for r in read(local_root/'traces.json') if r['replaced']}
            first={t:batch[0] for t,batch in measured.batches(book).items() if t in changed}
            address=lambda a:(a['frame_id'],query[a['query_id']],a['track_id'])
            allowed={address(a) for a in first.values()}
            direct=direct_scope(obs,masks['DROP'],[(*address(a),a['probability']) for a in book],allowed)
            np.testing.assert_array_equal(masks['LOCAL'],direct)
            for arm,ref in (('DROP','DONOR'),('INSERT','DROP'),('LOCAL','DROP'),('GUARDED_ID','ROUTE_ID')):
                recovered=(masks[arm]&~masks[ref])
                lost=(masks[ref]&~masks[arm])
                movements.append([d,n,arm,ref,*[int(z.sum()) for z in
                             (recovered&labels,lost&labels,recovered&~labels,lost&~labels)]])
    macro={arm:float(np.mean([u[arm]['HOTA'] for u in stats.values()])) for arm in MODES}
    gains={d:r['GUARDED_ID']['HOTA']-r['DONOR']['HOTA'] for d,r in stats.items()}
    gate=bool(macro['GUARDED_ID']-macro['DONOR']>=.3 and sum(x>0 for x in gains.values())>=4 and min(gains.values())>=-1.)
    document=PUBLIC/NAME
    write(document.with_suffix('.json'),dict(seal=sha(file),official=proof['official'],timing=data,movements=movements,stats=stats,
        macro=macro,gains=gains,gate=gate,GT_open_attempts=0,new_calls=0))
    letter=[(m,r,r-macro['DONOR']) for m,r in macro.items()]
    pairs=[('DROP','DONOR'),('INSERT','DROP'),('INSERT','JOINT'),('LOCAL','INSERT'),
           ('ROUTE_ID','DONOR'),('GUARDED_ID','DONOR')]
    verdict='通过' if gate else '未通过'
    document.with_suffix('.md').write_text('\n\n'.join((
        '# 同时钟撤槽、新答与局部写入的受控重放',
        f'阶段晋级{verdict}。12 个方向–视频，60 套新名单官评，两套原端点在每个单元逐行复现。'
        '生成 GT 打开次数和新增教师调用均为 0。全部名单先封存，官方 HOTA 独立复算误差为 0.0。',
        table(['方案','六向面板均值','相对 DONOR'],letter),
        table(['方向','方案','HOTA','DetA','AssA','IDF1'],[[d,a,*[r[k] for k in ('HOTA','DetA','AssA','IDF1')]]
                   for d,m in stats.items() for a,r in m.items()]),
        table(['方向',*[a+' − '+b for a,b in pairs]],
                [[d,*[m[a]['HOTA']-m[b]['HOTA'] for a,b in pairs]] for d,m in stats.items()]),
        table(['方向','视频','方案','计算设备','逻辑槽','改问','换实际路由','备用地址数','屏蔽槽','局部槽','共址概率差异','重放秒'],data),
        table(['方向','视频','方案','参照','恢复匹配','损失匹配','新增未匹配','去掉未匹配'],movements),
        'ROUTE_ID 和 GUARDED_ID 逐槽原语义路由及当前图像栅格相同。改问只取已有的实测答复。'
        '这些组合证据来自两个不同的真实批次，重放时固定所有共址答复以分离单槽干预。'
        '列中的逻辑槽包括 DROP 屏蔽的槽。报告中的候选行变化来自官方一对一匹配候选标签。',
        f'[预登记]({NAME}_PROTOCOL.md) · [原付费证据]({measured.NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(macro,gains,gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','launch','evaluate','worker'))
    parser.add_argument('--slot',type=int)
    arg=parser.parse_args()
    if arg.phase=='worker':
        worker(arg.slot)
    else:
        globals()[arg.phase]()
