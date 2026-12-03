"""Same-time question replacement with causal duration and opportunity-cost estimates."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_entry_budget as clock
from scripts import a800_face_identity_edge_bound as envelope
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_predicate_ceiling import hota, matrices

NAME = 'face_survival_debit_20261203'
OUT = clock.OUT.with_name(NAME)
PUBLIC = clock.full.run.PUBLIC
gaze, read, sha, write = clock.gaze, clock.read, clock.sha, clock.write
ARMS = ('ORIGINAL','AGE','SURVIVAL')
VIEWS = ('CROP','FRAME_BOX','CLIP')


def age_bin(age, fps):
    return (age > 2).astype(np.int8) + (age > 5) + (age > fps)


def length(physical, membership, fps):
    continuation = physical[None,:] * membership
    current = np.ones_like(continuation)
    total = current.copy()
    for _ in range(2*fps-1):
        current *= continuation
        total += current
    return total


def route_choices(obs, margin, base, tape, routes, valid, fps):
    # Every stratum is computed from observations available before the current answers.
    tracks, col = np.unique(obs[:,1],return_inverse=True)
    n_queries,n_tracks = len(base),len(tracks)
    previous = np.zeros((n_queries,n_tracks),bool)
    earlier_state = np.full(previous.shape,-1,np.int8)
    ages = np.zeros(n_tracks,np.int32)
    last_time = np.full(n_tracks,-1000,np.int32)
    survived = np.zeros((2,4),float)
    tried = np.zeros_like(survived)
    teacher = np.zeros((2,4),float)
    asked = np.full(previous.shape,-1,np.int32)
    chosen = {a:asked.copy() for a in ARMS[1:]}
    address = {a:[] for a in ARMS}
    annotated = defaultdict(list)
    for i,(f,q,tr,view,p) in enumerate(tape):
        annotated[f].append((i,q,tr,view,p))
    last_frame = None
    seen_last = np.empty(0,int)
    cohort_state = Counter()

    for frame, ix in sorted(gaze.by_frame(obs).items()):
        f = int(frame)
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        columns = col[ix]
        live = last_time[columns]==f-1
        age = np.where(live,ages[columns]+1,1)
        beginning = f-age+1
        now = margin[:,ix]
        pos = now>0
        state = np.where(live,previous[:,columns],pos)
        strata = 2*state.astype(np.int8)+(state==pos)
        prior = expit(now.astype(float))
        calibrated = (prior*16.+teacher[0,strata])/(16.+teacher[1,strata])
        risk = np.where(state,1-calibrated,calibrated)
        buckets = age_bin(age,fps)
        life = (survived+9.)/(tried+10.)
        durations = length(life[0,buckets],life[1,strata],fps) if f in annotated else None

        if f in annotated:
            by_track = {int(t):i for i,t in enumerate(obs[ix,1])}
            legal = valid[:,ix].copy() & (asked[:,columns] < beginning)
            for _,q,k,_,_ in annotated[f]:
                legal[q,by_track[k]]=False
            choices = {
                'AGE': risk*np.sqrt(1+np.minimum(age,2*fps)),
                'SURVIVAL': risk*durations,
            }
            for i,q,tr,view,p in annotated[f]:
                j = by_track[tr]
                track_id = int(tr)
                old = (q,j)
                address['ORIGINAL'].append([i,f,q,track_id,view,int(state[old]),1.,float(risk[old]),1.,float(risk[old])])
                same_route = routes[view]==routes[view][q]
                for a,values in choices.items():
                    pool = (same_route[:,None] & legal & (chosen[a][:,columns]<beginning)
                            & (risk>=risk[old]+.05) & (values>1.25*values[old]))
                    if pool.any():
                        # Metadata order of the fixed columns is tracker-ID order at each frame.
                        best = np.unravel_index(np.where(pool,values,-np.inf).argmax(),pool.shape)
                        newq,newj = map(int,best)
                    else:
                        newq,newj = old
                    tk = int(obs[ix[newj],1])
                    chosen[a][newq,columns[newj]]=f
                    address[a].append([i,f,newq,tk,view,int(state[newq,newj]),float(values[newq,newj]),
                                       float(risk[newq,newj]),float(values[old]),float(risk[old])])
            for _,q,k,_,p in annotated[f]:
                j = by_track[k]
                group = strata[q,j]
                teacher[:,group] += (float(p),1.)
                asked[q,columns[j]]=f

        if last_frame is not None:
            prior_age = age_bin(ages[seen_last],fps)
            tried[0] += np.bincount(prior_age,minlength=4)
            survived[0] += np.bincount(age_bin(ages[columns[live]],fps),minlength=4)
            history = earlier_state[:,columns[live]]
            include = history>=0
            past = history[include]
            tried[1] += np.bincount(past,minlength=4)
            earlier = (history//2==state[:,live])[include]
            survived[1] += np.bincount(past,weights=earlier.astype(float),minlength=4)
        cohort_state['visible_columns']+=len(ix)
        earlier_state[:,columns] = strata
        previous[:,columns] = base[:,ix]
        ages[columns],last_time[columns] = age,f
        last_frame,seen_last = f,columns
    assert np.all(survived<=tried)
    return address,dict(survived=survived.tolist(),tried=tried.tolist(),past_answers=teacher.tolist(),
                        **cohort_state)


def spread(obs, base, paid, addresses, fps, *, hold_frames=None):
    cols={tuple(z):i for i,z in enumerate(obs)}
    served={(f,q,tr) for f,q,tr,*_ in paid}
    support=np.zeros_like(base)
    for _,t,q,k,_,state,*_ in addresses:
        for f in range(t,t+(2*fps if hold_frames is None else hold_frames)):
            j=cols.get((f,k))
            if j is None or (f>t and (f,q,k) in served) or base[q,j]!=state:
                break
            support[q,j]=True
    return support


def contract():
    n=18
    rows=np.array([(f,tr) for f in range(n) for tr in ((1,2,3) if f%5 else (1,2))])
    old=np.array([rows[:,1]==1,rows[:,1]==3])
    score=np.array([np.where(rows[:,1]==1,2.,1.),np.where(rows[:,1]==1,4.,.6)])
    paid=[(2,0,1,'CROP',.15),(3,1,2,'CLIP',.9),(6,1,1,'CROP',.85),(11,0,1,'CROP',.9)]
    routes={v:np.array(['0','0']) for v in VIEWS}
    valid=np.ones_like(old)
    full,reliability=route_choices(rows,score,old,paid,routes,valid,5)
    assert reliability['tried'][0][0]>0 and reliability['survived'][0][0]>0
    for a,actions in full.items():
        assert len(actions)==len(paid)
        assert max(sum(x[1]==f for x in actions) for f in range(n))==1
        if a!='ORIGINAL':
            assert any(new[2:4]!=p[2:4] for new,p in zip(actions,full['ORIGINAL'],strict=True))
    keep=rows[:,0]<=8
    part,x=route_choices(rows[keep],score[:,keep],old[:,keep],paid[:3],routes,valid[:,keep],5)
    assert all(part[a]==[t for t in actions if t[1]<=8] for a,actions in full.items())
    for a in ARMS:
        old_scope=spread(rows,old,paid,full[a],5)
        prefix=spread(rows[keep],old[:,keep],paid[:3],part[a],5)
        np.testing.assert_array_equal(old_scope[:,keep],prefix)
    assert length(np.array([.5]),np.array([[.5]]),5)[0,0] < length(np.array([.9]),np.array([[.9]]),5)[0,0]
    missing=np.array([[0,2],[2,2]])
    empty=np.zeros((1,2),bool)
    _,gap=route_choices(missing,empty,empty,[],{},~empty,5)
    assert sum(gap['tried'][0])==1 and sum(gap['survived'][0])==0
    print('PASS identity age and ending accounting, original-slot fidelity, finite horizon and exact prefix')


def build(item):
    guard=gaze.generation_guard()
    p,h=item
    f=Path(p)
    assert sha(f)==h
    z=read(f)
    d,v,_,target,md,obs,base,score=clock.bank(z['unit'])
    paid=z['paid']
    texts=[q['query_text'] for q in md['episodes']]
    routes={v:np.asarray([classify_semantic_cortical_route(t,v)[0] for t in texts]) for v in VIEWS}
    valid=np.ones_like(base)
    if target=='KITTI-V2':
        types=typed_candidates(md['videos'][v])[0]
        q=np.asarray([intent(t)[0] for t in texts])
        valid=(q[:,None]==0)|(q[:,None]==types)
    fps=clock.FPS[target]
    full,fit=route_choices(obs,score,base,paid,routes,valid,fps)
    keep=obs[:,0]<=z['cut']
    prefix_tape=[r for r in paid if r[0]<=z['cut']]
    prefix,_=route_choices(obs[keep],score[:,keep],base[:,keep],prefix_tape,routes,valid[:,keep],fps)
    path=OUT/d/v
    path.mkdir(parents=True,exist_ok=True)
    scopes={}
    for a,anchors in full.items():
        assert prefix[a]==[x for x in anchors if x[1]<=z['cut']]
        assert len(anchors)==len(paid) and len({tuple(x[1:4]) for x in anchors})==len(paid)
        for new,old in zip(anchors,full['ORIGINAL'],strict=True):
            assert new[:2]==old[:2] and new[4]==old[4] and routes[new[4]][new[2]]==routes[old[4]][old[2]]
        arr=spread(obs,base,paid,anchors,fps)
        np.testing.assert_array_equal(arr[:,keep],spread(obs[keep],base[:,keep],prefix_tape,prefix[a],fps))
        scopes[a]=np.packbits(arr, axis=1)
    np.savez_compressed(path/'scope.npz',**scopes)
    assert not guard and not z['GT_open_attempts']
    dest=path/'unit.json'
    write(dest,dict(anchors=full,scope=sha(path/'scope.npz'),fit=fit,source=p,source_sha=h,
                    totals={k:z['unit'][k] for k in ('episodes','calls','tokens')},GT_open_attempts=0))
    return str(dest),sha(dest)


def generate():
    source=clock.OUT/'before_GT.json'
    z=read(source)
    assert not z['GT_open_attempts'] and len(z['plans'])==148
    assert all(sha(Path(p))==h for p,h in {**z['source'],**z['margin_hashes']}.items())
    begin=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(build,z['plans'].items()))
    assert len(units)==148
    write(OUT/'before_GT.json',dict(units=units,source=sha(source),wall=perf_counter()-begin,GT_open_attempts=0))
    print('SEALED 148 same-slot coverage masks',flush=True)


def audit(item, footprint=None):
    from scripts.a800_face_proxy_risk import truth

    p,h=item
    f=Path(p)
    assert sha(f)==h
    x=read(f)
    parent=Path(x['source'])
    assert sha(parent)==x['source_sha'] and not x['GT_open_attempts']
    origin=read(parent)
    d,v,_,target,md,obs,base,_=clock.bank(origin['unit'])
    support_file,support_pin=(f.with_name('scope.npz'),x['scope']) if footprint is None else footprint
    assert sha(support_file)==support_pin
    with np.load(support_file) as support:
        masks={a:np.unpackbits(support[a],axis=1,count=base.shape[1]).astype(bool) for a in ARMS}
    y=truth(md,target,v)
    addresses={tuple(r):j for j,r in enumerate(obs)}
    parent_folder=Path(origin['unit']['task']['folder'])
    base_tables=matrices(parent_folder)
    adjusted={a:np.zeros((2,19)) for a in ARMS}
    frozen=np.zeros((2,19))
    data=np.asarray([r.split(',')[:6] for r in md['videos'][v]['lines']],float)
    fs=data[:,0].astype(int)
    assert np.array_equal(fs,obs[:,0]+(target=='KITTI-V2')) and np.array_equal(data[:,1],obs[:,1])
    ids=np.unique(data[:,1],return_inverse=True)[1]
    boxes=np.vstack((data[:,2:6],np.zeros(4)))
    nf=max(int(fs.max()),max(q['frame_count'] for q in md['episodes']))+1
    pad=np.full((nf,np.bincount(fs).max()),len(fs),int)
    for t,ix in gaze.by_frame(np.column_stack((fs,ids))).items():
        pad[t,:len(ix)]=ix
    gold=envelope.gt_root(target)/'gt_template'/v
    for i,q in enumerate(md['episodes']):
        expr=q['expression_id']
        original=base_tables[v+'+'+expr]
        frozen+=original
        gt=None
        for a,mask in masks.items():
            if mask[i].any():
                if gt is None:
                    gt=np.asarray([r.split(',')[:8] for r in (gold/expr/'gt.txt').read_text().splitlines()
                                   if r.strip()],dtype=float).reshape(-1,8)
                result,_=envelope.episode(gt,fs,ids,boxes,pad,base[i],mask[i])
                value=result[1]
                assert np.all(value[0]+1e-7>=original[0]) and np.all(value[1]<=original[1]+1e-7),(d,v,i,a)
                adjusted[a]+=value
            else:
                adjusted[a]+=original
    assert abs(hota(frozen)-read(parent_folder/'official_completion.json')['HOTA_unrounded'])<1e-8
    rows={}
    for a,mask in masks.items():
        reach=Counter(support=int(mask.sum()),adds=int((mask&y&~base).sum()),drops=int((mask&~y&base).sum()))
        for proposed,old in zip(x['anchors'][a],x['anchors']['ORIGINAL'],strict=True):
            _,t,q,tr,_,s,value,risk,withdrawn,_=proposed
            truth_now=bool(y[q,addresses[t,tr]])
            reach['all_true']+=truth_now
            if proposed[2:4]==old[2:4]:
                continue
            truth_old=bool(y[old[2],addresses[t,old[3]]])
            reach.update(replaced=1,old_true=truth_old,new_true=truth_now,
                         old_error=truth_old!=old[5],new_error=truth_now!=s,
                         predicted_net=value-withdrawn)
        rows[a] = dict(upper=adjusted[a].tolist(),reach=dict(reach))
    return d,v,dict(rows=rows,base=frozen.tolist(),totals=x['totals'])


def evaluate():
    f=OUT/'before_GT.json'
    seal=read(f)
    assert not seal['GT_open_attempts'] and seal['source']==sha(clock.OUT/'before_GT.json')
    envelope.contract()
    start=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        values=list(pool.map(audit,seal['units'].items()))
    results={}
    reference=read(PUBLIC/'face_latest_count_identity_20261203.json')
    tables,fee=[],[]
    for d in gaze.PAIRS:
        sub=[x for name,_,x in values if name==d]
        base=hota(np.sum([x['base'] for x in sub],axis=0))
        single=reference['single_box_reference'][d]['single']
        assert abs(base-reference['metrics'][d]['BASE']['HOTA'])<1e-8
        total={k:sum(x['totals'][k] for x in sub) for k in ('episodes','calls','tokens')}
        fee.append([d,*total.values()])
        row={}
        for a in ARMS:
            upper=hota(np.sum([x['rows'][a]['upper'] for x in sub],axis=0))
            assert upper>=base-1e-8
            reach=Counter()
            for x in sub:
                reach.update(x['rows'][a]['reach'])
            row[a]=dict(base=base,upper=upper,relative=upper-single,reach=dict(reach))
            tables.append([d,a,*[reach[k] for k in ('replaced','support','adds','drops','old_true','new_true','old_error',
                                                   'new_error')],base,upper,upper-single])
        results[d]=row
    assert sum(x[1] for x in fee)==3506 and sum(x[2] for x in fee)==14038 and sum(x[3] for x in fee)==2422554
    macro={a:mean(r[a]['relative'] for r in results.values()) for a in ARMS}
    good={a:sum(sum(r[a]['reach'][k] for k in ('adds','drops')) for r in results.values()) for a in ARMS}
    checks=dict(macro=macro['SURVIVAL']>=15,
                difficult=all(results[d]['SURVIVAL']['relative']>=15 for d in ('C2','C3','C5')),
                coverage=good['SURVIVAL']>=1.1*good['AGE'])
    gap=good['SURVIVAL']/max(1,good['AGE'])-1
    dest=PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(results=results,source=sha(f),macro=macro,good=good,gates=checks,
                promoted=all(checks.values()),wall=[seal['wall'],perf_counter()-start],units=values,
                oracle_only=True,teacher=0,GPU=0))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 同时钟预算下的有效时长与撤问价值',
        '【ORACLE，仅诊断】全 148 单元与 3,506 条表达。两个前缀方法保持同一原时钟、请求看法和生产语义路线。'
        '原问题保底。封存后独立读取 GT，从官方统计验证范围上界；未运行新的老师或 GPU。',
        f'基于存续模型的六向上界相对历史满预算单框 {macro["SURVIVAL"]:+.6f}。'
        f'固定年龄对照 {macro["AGE"]:+.6f}。存续模型实际可修行数相对年龄权重 {100*gap:+.2f}%。'
        f'真实闭环准入为 {all(checks.values())}。',
        table(['方向','计划','改址','可改行','真补','真删','撤址真','新址真','撤址可订正','新址可订正',
               '正式HOTA','局部上界','上界减满额单框'],tables),
        table(['方向','原表达','原调用','原视觉token'],fee),
        f'封存用时 {seal["wall"]:.3f} 秒，从已保存的前端和原答复起算。'
        '两个替换计划的视觉 token 匹配依赖现场渲染核验。上界额外保留旧方法其它输出，'
        '没有减去失去原答案造成的传播代价，也不能当成正式追踪结果。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print(macro,good,checks,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
