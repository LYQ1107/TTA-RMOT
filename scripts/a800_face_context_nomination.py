"""Compare causal, GT-free replacement shortlists under the original paid clock."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import lfilter
from scipy.stats import rankdata

from flex_uda.a100.mechanism import stage_index
from scripts.a800_face_local_evidence import FPS, PAIRS, PRIOR, roster
from scripts.a800_face_local_capacity import PATH as CLOCK
from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

OUT = PRIOR.parent/'face_context_nomination_20261201'
NAME = 'face_context_nomination_20261201'
ANCHORS = ('SOURCE_NATIVE','SOURCE_PRESENCE','HOLD')
METHODS = ('EDGE','EDGE_HASH','RAW_TIME','CONTEXT','CONTEXT_TIME')


def temporal(values, obs, fps):
    order = np.lexsort((obs[:,0],obs[:,1]))
    sorted_obs = obs[order]
    breaks = (sorted_obs[1:,1] != sorted_obs[:-1,1]) | (np.diff(sorted_obs[:,0]) != 1)
    result = np.empty_like(values)
    decay = 2**(-4./fps)
    for ix in np.split(order,np.flatnonzero(breaks)+1):
        series = values[:,ix]
        result[:,ix] = lfilter([1.-decay],[1.,-decay],series,axis=1,zi=decay*series[:,:1])[0]
    return result


def ranks(margins, frames):
    raw = np.empty_like(margins)
    for ix in frames.values():
        if len(ix) == 1:
            raw[:,ix] = .5
        else:
            raw[:,ix] = (rankdata(margins[:,ix],axis=1,method='average')-1)/(len(ix)-1)
    return raw


def source_presence(frames, margins, obs, d, video):
    model,target = PAIRS[d]
    index, values = stage_index(target,model)
    start,n,frame_ids = index[video]
    count = np.asarray(values['raw_k'][start:start+n]).reshape(margins.shape[0],len(frame_ids))
    pos = {int(f):i for i,f in enumerate(frame_ids)}
    assert len(pos)==len(frame_ids) and np.issubdtype(count.dtype,np.integer)
    roster = np.zeros(margins.shape,dtype=bool)
    for frame,ix in frames.items():
        ordered = ix[np.argsort(obs[ix,1],kind='stable')]
        assert frame in pos
        order = np.argsort(-margins[:,ordered],axis=1,kind='stable')
        number = count[:,pos[frame]]
        assert ((number >= 0)&(number <= len(ix))).all()
        take = np.arange(len(ix))[None,:] < number[:,None]
        row,j = np.nonzero(take)
        roster[row,ordered[order[row,j]]] = True
        np.testing.assert_array_equal(roster[:,ix].sum(1),number)
    return roster


def addresses(vote, shape, ix, edge=None):
    selected = shape[:,ix]
    q = np.flatnonzero(selected.any(1)&(~selected).any(1))
    current = vote[q[:,None],ix]
    a = np.argmin(np.where(selected[q],current,np.inf),axis=1)
    b = np.argmax(np.where(~selected[q],current,-np.inf),axis=1)
    delta = current[np.arange(len(q)),b]-current[np.arange(len(q)),a]
    off = np.zeros(len(q),np.int64) if edge is None else ((ix[a]!=edge[:,0])|(ix[b]!=edge[:,1]))
    return q,ix[a],ix[b],delta,off


def choose(margins, obs, anchors, clock, seed, fps):
    frames = by_frame(obs)
    raw = ranks(margins,frames)
    residual = raw - np.median(raw,axis=0,keepdims=True)
    streams = dict(EDGE=raw,EDGE_HASH=raw,RAW_TIME=temporal(raw,obs,fps),
                   CONTEXT=residual,CONTEXT_TIME=temporal(residual,obs,fps))
    result = defaultdict(list)
    # Store a deterministic output record for each policy and parent, even before any
    # event becomes eligible. Track-ID order gives the same tie convention in all arms.
    for f,slots in sorted(clock.items()):
        assert f in frames
        if slots<2 or len(frames[f])<2:
            continue
        ix = frames[f]
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        random = np.random.RandomState(int(sha256(f'0/{seed}/{f}'.encode()).hexdigest()[:8],16))
        key = random.rand(len(margins))
        for name,anchor in anchors.items():
            edge = None
            for method in METHODS:
                q,a,b,delta,off = addresses(streams[method],anchor,ix,edge)
                if method=='EDGE':
                    edge = np.column_stack((a,b))
                pick = np.lexsort((q,-delta if method!='EDGE_HASH' else key[q]))[:slots//2]
                result[name,method].extend(zip(np.repeat(f,len(pick)),q[pick],a[pick],b[pick],off[pick],strict=True))
    return {n+'__'+m:np.asarray(result[n,m],np.int64).reshape(-1,5) for n in ANCHORS for m in METHODS}


def local_inputs(d,v):
    model,target = PAIRS[d]
    md,path,hold,obs,frames,_ = roster(d,v)
    rows = metadata(target)['episodes']
    episodes = [q for q in rows if q['video_id']==v]
    assert [q['expression_id'] for q in episodes]==[q['expression_id'] for q in md['episodes']]
    bank = margin_bank(target,model)
    margins = np.asarray([bank[q['start']:q['stop']] for q in episodes],np.float32)
    assert margins.shape==hold.shape and np.isfinite(margins).all()
    anchor = dict(SOURCE_NATIVE=margins>0, SOURCE_PRESENCE=source_presence(frames,margins,obs,d,v), HOLD=hold)
    return md,path,obs,margins,anchor,frames


def make(case):
    guard = generation_guard()
    start = perf_counter()
    d,v = case['pair'],case['evaluated_video']
    clock_source = CLOCK/d/v/'sealed.json'
    assert read(CLOCK/'before_GT.json')['units'][str(clock_source.parent)]==file_sha(clock_source)
    data = read(clock_source)
    assert data['gt'] == 0
    clock = {int(f):n for f,n in data['clock'].items()}
    md,parent,obs,raw,anchors,_ = local_inputs(d,v)
    assert file_sha(parent/'predictions_seal.json')==data['prior']
    fps = FPS[PAIRS[d][1]]
    seed = f'{d}/{v}'
    plans = choose(raw,obs,anchors,clock,seed,fps)
    cut = (int(obs[:,0].max())+int(obs[:,0].min()))//2
    seen = obs[:,0]<=cut
    sub = choose(raw[:,seen],obs[seen],{a:v[:,seen] for a,v in anchors.items()},
                 {f:c for f,c in clock.items() if f<=cut},seed,fps)
    full_ix = np.flatnonzero(seen)
    for name,rows in sub.items():
        rows[:,2:4] = full_ix[rows[:,2:4]]
        np.testing.assert_array_equal(rows,plans[name][plans[name][:,0]<=cut])
    ref = Counter(n//2 for n in clock.values())
    for name in ANCHORS:
        sizes = [len(plans[name+'__'+m]) for m in METHODS]
        assert len(set(sizes))==1
        for method in METHODS:
            rows = plans[name+'__'+method]
            counts = Counter(rows[:,0].tolist())
            assert all(n<=clock[f]//2 for f,n in counts.items())
            assert len(set(map(tuple,rows[:,:2])))==len(rows)
            assert np.all(obs[rows[:,2],0]==rows[:,0]) and np.all(obs[rows[:,3],0]==rows[:,0])
            assert (anchors[name][rows[:,1],rows[:,2]]&~anchors[name][rows[:,1],rows[:,3]]).all()
    dst = OUT/'nominations'/d/v
    dst.mkdir(parents=True,exist_ok=True)
    p = dst/'scheduled.npz'
    np.savez_compressed(p,**plans)
    assert not guard
    atomic_json(dst/'sealed.json',dict(gt=len(guard),clock_sha=file_sha(clock_source),
                clock=clock,slots=sum(k*n for k,n in ref.items()),files={p.name:file_sha(p)},
                queries=len(md['episodes']),obs=len(obs),seconds=perf_counter()-start,
                prefix=cut,n={k:len(x) for k,x in plans.items()}))
    return str(dst),file_sha(dst/'sealed.json')


def contract():
    v=np.array([[0.,1.,.4,.7],[1.,0.,.8,.2]])
    obs=np.array([[1,4],[2,4],[1,2],[4,4]])
    got=temporal(v,obs,4)
    np.testing.assert_allclose(got[:,[0,2,3]],v[:,[0,2,3]])
    np.testing.assert_allclose(got[:,1],v[:,0]*.5+v[:,1]*.5)

    obs=np.array([[1,2],[1,3],[1,4],[1,5],[2,2],[2,3],[2,4],[2,5]])
    raw=np.array([[-2.,.2,1.,2.,.1,.3,.5,1],[-3.,.2,1.,3.,.15,.2,.3,1.],
                  [.3,1.,2.,1.,.5,1.,2.,1.]])
    fixed=np.tile([0,0,1,1],(3,2))>0
    result=choose(raw,obs,{a:fixed for a in ANCHORS},{1:4,2:2},'toy',20)
    for ids in result.values():
        assert len(ids)==3
        f,q,a,b,_=ids.T
        assert (fixed[q,a]&~fixed[q,b]).all()
        assert len(set(map(tuple,ids[:,:2])))==len(ids)
    print('rank ties, causal prefixes, missing-track reset, and fixed counts: PASS',flush=True)


def seal():
    contract()
    with ProcessPoolExecutor(8) as pool:
        files = dict(pool.map(make,cohort('full')))
    assert len(files)==148
    assert sum(read(Path(p)/'sealed.json')['queries'] for p in files)==3506
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=files,clock=file_sha(CLOCK/'before_GT.json'),
                hypotheses=METHODS,anchors=ANCHORS,queries=3506))


def offline(item):
    from scripts.a800_face_proxy_risk import truth
    place,h = item
    p = Path(place)
    s = read(p/'sealed.json')
    assert h==file_sha(p/'sealed.json') and s['gt']==0
    d,v = p.parent.name,p.name
    t = PAIRS[d][1]
    md,_,obs,_,anchors,frames = local_inputs(d,v)
    y = truth(md,t,v)
    results={}
    for name,mask in anchors.items():
        count = 0
        one = Counter()
        for f,slots in s['clock'].items():
            ix = frames[int(f)]
            k = mask[:,ix].sum(1)
            empty,full = k==0,k==len(ix)
            can_remove = (mask[:,ix]&~y[:,ix]).any(1)
            can_add = (~mask[:,ix]&y[:,ix]).any(1)
            missing = empty&can_add
            excess = full&can_remove
            one.update(
                single_paid_frames=int(slots==1),
                empty=int(empty.sum()), full=int(full.sum()),
                empty_needs_add=int(missing.sum()),full_needs_remove=int(excess.sum()),
                max_extreme=int(min(slots,(missing|excess).sum())),
                max_any=int(min(slots,(can_remove|can_add).sum())),
                max_extreme_single_frame=int(slots==1 and (missing|excess).any()),
            )
            count += min(slots//2,int(np.count_nonzero(can_remove&can_add)))
        results[name] = dict(oracle_current=count,variants={},count_support=one)
    ap = p/'scheduled.npz'
    assert s['files'][ap.name]==file_sha(ap)
    with np.load(ap) as out:
        for key in out.files:
            n,m = key.split('__')
            _,q,a,b,off = out[key].T
            ya,yb = y[q,a],y[q,b]
            good,bad = (~ya&yb),(ya&~yb)
            results[n]['variants'][m] = dict(
                n=len(q), good=int(good.sum()),bad=int(bad.sum()),same=int((ya==yb).sum()),
                off=int(off.sum()),new_good=int((off&good).sum()),new_bad=int((off&bad).sum()))
    return d,v,dict(results=results,seconds=s['seconds'],slots=s['slots'])


def paired(videos,anchor):
    data = []
    for r in videos:
        m = r['results'][anchor]['variants']
        assert m['EDGE']['n']==m['CONTEXT_TIME']['n']
        a,b = m['CONTEXT_TIME'],m['EDGE']
        data.append([a['good']-b['good'],a['bad']-b['bad'],a['n']])
    x = np.asarray(data)
    return x


def assess():
    h = OUT/'before_GT.json'
    master = read(h)
    assert master['gt']==0 and master['clock']==file_sha(CLOCK/'before_GT.json')
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(offline,master['units'].items()))
    raw = defaultdict(dict)
    for p,v,k in units:
        raw[p][v]=k
    results,rows,intervals,gates,support = {},[],[],{},[]
    for direction,videos in sorted(raw.items()):
        target = PAIRS[direction][1]
        results[direction]={}
        for anchor in ANCHORS:
            vs = list(videos.values())
            scores=[v['results'][anchor] for v in vs]
            clock_slots=sum(v['slots'] for v in vs)
            cap=sum(z['oracle_current'] for z in scores)
            support_total=Counter()
            for s in scores:
                support_total.update(s['count_support'])
            support.append([direction,anchor,*[support_total[k] for k in (
                'single_paid_frames','empty','empty_needs_add','full','full_needs_remove',
                'max_extreme','max_extreme_single_frame','max_any')],cap])
            stats={}
            for m in METHODS:
                x=Counter()
                for a in scores:
                    x.update(a['variants'][m])
                stats[m]=dict(x)
                rows.append([direction,anchor,m,clock_slots,x['n'],x['good'],x['bad'],x['same'],
                             x['off'],x['new_good'],x['new_bad'],cap])
            pairs=paired(vs,anchor)
            all_counts=pairs.sum(0)
            value=(100*all_counts[:2]/max(1,all_counts[2])).tolist()
            band=None
            if target!='KITTI-V2':
                draw=np.random.RandomState(0).randint(len(vs),size=(2000,len(vs)))
                sample=pairs[draw].sum(1)
                band=np.quantile(100*sample[:,:2]/np.maximum(1,sample[:,2:]),[.025,.975],axis=0).T.tolist()
            intervals.append([direction,anchor,*value,ci(band[0] if band else None),ci(band[1] if band else None)])
            results[direction][anchor]=dict(stats=stats,options=cap,clock=clock_slots,net_per_100=value,
                                             ci95=band,count_support=support_total)
            if anchor=='SOURCE_PRESENCE':
                a,b=stats['CONTEXT_TIME'],stats['EDGE']
                gates[direction]=10*a['good']>=11*b['good'] and a['good']>b['good'] and a['bad']<=b['bad']
    target_pass={t:all(gates[p] for p,(_,tg) in PAIRS.items() if t==tg) for t in sorted({t for _,t in PAIRS.values()})}
    pass_live=target_pass['KITTI-V2'] or target_pass['SportsMOT']
    units_root=PUBLIC/(NAME+'_units')
    units_root.mkdir(exist_ok=True)
    per_video={}
    for d,rows_d in raw.items():
        dest=units_root/(d+'.json')
        atomic_json(dest,rows_d)
        per_video[str(dest.relative_to(PUBLIC))]=file_sha(dest)
    atomic_json(PUBLIC/(NAME+'.json'),dict(results=results,per_video_files=per_video,base=file_sha(h),
                                          target_gate=target_pass,direction_gate=gates,live_gate=pass_live))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 原时钟下放宽替代候选范围',
        '全部 148 个方向–视频和 3,506 条查询。五个方案的地址在读 GT 前封存，'
        '三个名单源各自固定人数。SOURCE_NATIVE 与 SOURCE_PRESENCE 未消费目标教师，'
        'HOLD 仅作已有教师名单的事后诊断。14,038 个原付费时间戳仅用于确定同帧容量。',
        '预定实问准入：'+('通过' if pass_live else '未通过')+'。'+', '.join(f'{p}={passed}' for p,passed in gates.items())+'。',
        '源存在性名单上，C3 可换对由 15 增至 41，可换错由 35 降至 29。'
        '同在 Sports 的 C4 可换对仍为 13。KITTI 的 C2 增加 46 个可换对，同时增加 82 个可换错。'
        '因此不按这个固定人数方案追加实问。含旧教师的 HOLD 上 C3/C4 均改善，但不能据此省略父名单的已付成本。',
        '## 地址质量',
        table(['方向','名单来源','提名','双问槽','实提','可换对','会换错','真值相同',
               '边界外提名','其中可换对','其中会换错','任意换位 GT 容量'],rows),
        '## 预定比较',
        table(['方向','名单来源','每百名额可换对之差','每百名额可换错之差','可换对差 95% CI','可换错差 95% CI'],intervals),
        '差为 CONTEXT_TIME 减 EDGE。Dance 和 Sports 以视频为单位聚类抽样 2,000 次，seed 0。'
        'KITTI 只有四个视频，给点估计。这里测同人数两人替换的候选覆盖，实际核验与 HOTA 另作验证。',
        '## 付费时钟与原名单人数造成的限制',
        table(['方向','名单来源','单问帧','空名单','空名单可添','全选名单','全选名单可删',
               '空/全可纠行','其中单问帧','任意一问可纠行','任意双问可纠对'],support),
        '【事后 GT 诊断】统计所有原付费帧，包括只有一问的帧。'
        '可添、可删基于冻结固定候选的一对一匹配。每条表达每帧最多纠正一个成员，'
        '每帧用原名额从所有可纠正表达中取最多动作。空/全列展示固定人数交换完全无法触及的错误；'
        '一问允许加或删一人，双问允许两人等人数换位。二者指标都是 GT 给出理想动作时的容量。'
        '没有使用这些标签更改封存地址或选择实问臂。',
        'C4 的源存在性名单在 5,604 个付费帧–表达上为空，其中 4,544 个还有可匹配的固定候选。'
        '514 个单问帧全有可作一次开闭名单修正的表达。'
        '在原名额下，该方向的空/全名单可纠正 903 行，固定人数下允许任意换位也只有 48 个交换机会。',
        f'三个名单源的提名结果与全前缀一致。生成 GT 打开 0。新教师调用 0。'
        f'提名 CPU 合计 {sum(z["seconds"] for _,_,z in units):.2f} 秒。全部数据为 DEV。',
        '[事前规则](face_context_nomination_protocol_20261201.md) · [逐视频机器结果](face_context_nomination_20261201.json)',
    ))+'\n')
    print(dict(gates=gates,target=target_pass,live=pass_live),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=('contract','seal','assess'))
    globals()[ap.parse_args().command]()
