"""Keep separated ego-compensated motion witnesses when association is intact."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_camera_relay as relay
from scripts import a800_face_track_handoff as handoff
from scripts.a800_face_kitti_paraphrase_pool import frame_ranks, pick
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows

NAME='face_kitti_motion_memory_20261203'
OUT=relay.OUT.with_name(NAME)
PUBLIC=relay.common.PUBLIC
gaze,archive,read,write,sha=relay.gaze,relay.archive,relay.read,relay.write,relay.sha
common=relay.common
MODES=('HOLD','CHECKED','BRIDGE','ADAPT')
ARMS=('RELAY_STATE',*MODES,'BRIDGE_AT_RELAY','RELAY_AT_BRIDGE')
MAX_AGE=32
WINDOW=12


def observe(old, f, signal):
    recent=tuple((t,s) for t,s in old if f-t<=MAX_AGE)
    if not signal:
        return recent
    if not recent or signal!=recent[-1][1]:
        return ((f,signal),)
    if f-recent[-1][0]>=WINDOW:
        return (*recent[-1:],(f,signal))
    return recent


def consistent(current, previous, centers, sizes, velocity, appearance):
    scale=np.maximum((sizes[current]+sizes[previous])/2,4)
    distance=np.linalg.norm((centers[current]-centers[previous]-velocity[previous])/scale)
    ratio=np.abs(np.log(sizes[current]/sizes[previous])).max()
    if distance>.4 or ratio>np.log(1.5):
        return False
    a,b=appearance[current],appearance[previous]
    valid=np.isfinite(a[:,0]) & np.isfinite(b[:,0])
    return not valid.any() or float(np.square(a[valid]-b[valid]).sum(1).mean()/2)<=.35


class Reliability:
    def __init__(self):
        self.counts={k:np.array([0.,0.]) for k in (1,2)}
        self.per_actor={}

    def weight(self,k,*omit):
        hits,n=self.counts[k].copy()
        for t in set(omit):
            if (k,t) in self.per_actor:
                hits-=self.per_actor[k,t]
                n-=1
        return (4+hits)/(5+n) if n>=4 else .8

    def update(self,k,actor,p):
        if (k,actor) not in self.per_actor:
            self.per_actor[k,actor]=p
            self.counts[k]+=np.array([p,1.])


def decode(obs,boxes,hist,types,base,initial,margin,signals,routes,paid,bridges):
    locks=lock_rows(obs,base.shape,[r[:3] for r in paid])
    journal=defaultdict(list)
    for f,q,tr,_,p in paid:
        journal[f].append((q,tr,p))
    linking=defaultdict(list)
    for row in bridges:
        linking[row['frame']].append(row)

    size=np.maximum(boxes[:,2:4],1.)
    center=boxes[:,:2]+size/2
    velocity=np.zeros_like(center)
    count=hist[:,:3,10:11]
    appearance=np.where(count>=20,np.sqrt(hist[:,:3,:9]/np.maximum(1,count)),np.nan)
    speed,error=signals[2:]
    usable=np.isfinite(signals).all(0)
    instant=np.zeros(len(obs),np.int8)
    instant[usable & (speed-error>.45)]=1
    instant[usable & (speed+error<.12)]=-1
    last={}
    history={k:{} for k in MODES[:3]}
    inherited={}
    outputs={k:initial.copy() for k in ARMS[1:]}
    passed={k:np.zeros(len(obs),np.int8) for k in MODES}
    stats,calibration=Counter(),[]
    trust=Reliability()

    for f,ix in gaze.by_frame(obs).items():
        ids=obs[ix,1]
        visible=set(map(int,ids))
        new={int(obs[j,1]):e for e in linking[f] for j in [e['new']]
             if e['cost']<=.35 and 0<f-int(obs[e['old'],0])<=5}
        for dst,donor in list(inherited.items()):
            if donor in visible:
                history['BRIDGE'][dst]=history['CHECKED'].get(dst,())
                del inherited[dst]
                stats['source_return']+=1
        checked_before=history['CHECKED'].copy()
        for j,t in zip(ix,ids,strict=True):
            t=int(t)
            older=last.get(t)
            prior=f-1
            legal=older is not None and int(obs[older,0])==prior and consistent(
                j,older,center,size,velocity,appearance)
            if not legal:
                for a in ('CHECKED','BRIDGE'):
                    history[a].pop(t,None)
                inherited.pop(t,None)
                if older is not None:
                    stats['checked_clears']+=1
            edge=new.get(t)
            if edge is not None and older is None:
                source=int(obs[edge['old'],1])
                past=checked_before.get(source,())
                if len(past)==2 and f-past[0][0]<=MAX_AGE and source not in visible:
                    history['BRIDGE'][t]=past
                    inherited[t]=source
                    stats['admitted_links']+=1
            for a in MODES[:3]:
                before=history[a].get(t,())
                history[a][t]=observe(before,f,int(instant[j]))
                if not instant[j] and len(history[a][t])==2:
                    passed[a][j]=history[a][t][-1][1]
                    stats[a+'_candidate_frames']+=1
            if passed['BRIDGE'][j]:
                k=int(types[j])
                w=trust.weight(k,t,inherited.get(t,t))
                if w>=.65:
                    passed['ADAPT'][j]=passed['BRIDGE'][j]
                    stats['ADAPT_candidate_frames']+=1
                else:
                    stats['feedback_abstentions']+=1
                stats['bridged_candidate_frames']+=int(t in inherited)

        changed_rows={}
        for q,(motion,kind,siblings,pure) in routes.items():
            allowed=(types[ix]==kind)&~locks[q,ix]
            if siblings:
                allowed &= base[np.ix_(siblings,ix)].all(0)
            if not allowed.any():
                continue
            direction=1 if motion=='moving' else -1
            for a in MODES:
                support=allowed & (passed[a][ix]!=0)
                if support.any():
                    edits=ix[support]
                    desired=passed[a][edits]==direction
                    stats[a+'_adds']+=int((desired & ~initial[q,edits]).sum())
                    stats[a+'_drops']+=int((~desired & initial[q,edits]).sum())
                    outputs[a][q,edits]=desired
                    if a=='BRIDGE' and np.any(desired!=initial[q,edits]):
                        changed_rows.setdefault(kind,[]).append(q)
        for kind,rows in changed_rows.items():
            sel=np.ix_(rows,ix[types[ix]==kind])
            ranks=frame_ranks(margin[sel])
            a,b=initial[sel],outputs['BRIDGE'][sel]
            outputs['BRIDGE_AT_RELAY'][sel]=pick(2.*b+ranks,a,locks[sel])
            outputs['RELAY_AT_BRIDGE'][sel]=pick(2.*a+ranks,b,locks[sel])
            np.testing.assert_array_equal(outputs['BRIDGE_AT_RELAY'][sel].sum(1),a.sum(1))
            np.testing.assert_array_equal(outputs['RELAY_AT_BRIDGE'][sel].sum(1),b.sum(1))

        frame_pos={int(t):int(j) for t,j in zip(ids,ix,strict=True)}
        pending=[]
        for q,t,p in journal.get(f,()):
            if q not in routes:
                continue
            motion,k,_,pure=routes[q]
            j=frame_pos[t]
            if not pure or types[j]!=k or not passed['BRIDGE'][j]:
                continue
            target=p if (motion=='moving')==(passed['BRIDGE'][j]>0) else 1-p
            w=trust.weight(k,t,inherited.get(t,t))
            calibration.append([int(f),int(t),int(q),float(w),float(target)])
            pending.append((k,t,target))
        for k,t,p in pending:
            trust.update(k,t,p)
        for j,t in zip(ix,ids,strict=True):
            t=int(t)
            prior=last.get(t)
            if prior is not None and int(obs[prior,0])==f-1:
                velocity[j]=center[j]-center[prior]
            last[t]=int(j)
    for p in outputs.values():
        np.testing.assert_array_equal(p[locks],initial[locks])
    return outputs,passed,dict(stats),calibration


def contract():
    assert observe((),1,1)==((1,1),)
    assert observe(((1,1),),12,1)==((1,1),)
    assert observe(((1,1),),13,1)==((1,1),(13,1))
    assert observe(((1,1),(13,1)),14,-1)==((14,-1),)
    assert observe(((1,1),(13,1)),34,0)==((13,1),)
    a=Reliability()
    for j in (1,2,3,4,5):
        a.update(1,j,0.)
    assert a.weight(1,1)==4/9
    assert a.weight(1,1,2)==.8
    a.update(1,5,1.)
    assert a.weight(1,1)==4/9
    print('PASS cadence, contradiction reset, exact paid leave-ID-out and abstention prior',flush=True)


def old_bridges(video, m, obs):
    out=[]
    for d in ('C2','C5'):
        root=handoff.OUT/'units'/d/video
        assert m['units'][str(root)]==sha(root/'sealed.json')
        rr=read(root/'sealed.json')
        payload=root/'events.json'
        assert sha(payload)==rr['events_sha'] and not rr['gt']
        edges=[{k:r[k] for k in ('old','new','frame','cost')} for r in read(payload)['edges'] if r['mode']=='FIXED']
        for r in edges:
            assert int(obs[r['new'],0])==r['frame'] and int(obs[r['old'],0])<r['frame']
        out.append(edges)
    assert out[0]==out[1]
    return out[0]


def one(item):
    guard=gaze.generation_guard()
    start=perf_counter()
    seed,seed_sha,reference,ref_sha,sensor,sensor_sha,link_manifest=item
    docs=[read(Path(f)) for f in (seed,reference,sensor)]
    assert [sha(Path(f)) for f in (seed,reference,sensor)]==[seed_sha,ref_sha,sensor_sha]
    assert all(not r['GT_open_attempts'] for r in docs)
    original,old,physical=docs
    d,v,_,_,md,obs,base,margins=archive.bank(original['unit'])
    labels=[e['query_text'] for e in md['episodes']]
    routes,_=relay.query_routes(labels)
    case=archive.full.independent.primary.case_table()[d,v]
    p=Path(sensor).with_name('motion.npz')
    assert sha(p)==physical['data']
    with np.load(p) as z:
        np.testing.assert_array_equal(z['obs'],obs)
        signals,types=z['signals'][1],z['types']
    reader=handoff.Reader(case)
    np.testing.assert_array_equal(reader.obs,obs)
    assert np.all(reader.times[reader.index]<=obs[:,0])
    hist=reader.hist[reader.index]
    boxes=np.array([line.split(',')[2:6] for line in md['videos'][v]['lines']],float)
    base_task=original['unit']['task']
    relay_task=old['tasks']['RELAY_STATE']
    initial=common.fair.source_mask(relay_task,old['pins']['RELAY_STATE'],md)
    links=old_bridges(v,link_manifest,obs)
    paid=original['paid']
    args=(obs,boxes,hist,types,base,initial,margins,signals,routes,paid,links)
    masks,states,stats,checks=decode(*args)
    cut=physical['prefix']
    keep=obs[:,0]<=cut
    prefix,pstates,_,seen=decode(obs[keep],boxes[keep],hist[keep],types[keep],base[:,keep],initial[:,keep],
        margins[:,keep],signals[:,keep],routes,[a for a in paid if a[0]<=cut],[e for e in links if e['frame']<=cut])
    assert seen==[r for r in checks if r[0]<=cut]
    for k,prefix_states in pstates.items():
        np.testing.assert_array_equal(prefix_states,states[k][keep])
    tasks=dict(BASE=base_task,RELAY_STATE=relay_task)
    root=OUT/'native'/d/v
    root.mkdir(parents=True,exist_ok=True)
    card=dict(unit=dict(case=case),baseline_sha=original['unit']['seal_sha256'])
    cache={sha256(np.packbits(mask).tobytes()).digest():task
           for mask,task in ((base,base_task),(initial,relay_task))}
    for a,z in masks.items():
        np.testing.assert_array_equal(z[:,keep],prefix[a])
        h=sha256(np.packbits(z).tobytes()).digest()
        if h not in cache:
            cache[h]=common.compact.save_mask(root/a,md,z.ravel(),card,a,base_task)
        tasks[a]=cache[h]
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={seed:seed_sha,reference:ref_sha,sensor:sensor_sha},
        appearance=reader.sha,audit=dict(counts=stats,checks=checks,paid=original['unit']['calls'],
        tokens=original['unit']['tokens'],kinematic_support=int(np.isfinite(signals).all(0).sum()),
        routes=len(routes),seconds=perf_counter()-start)))


def generate():
    guard=gaze.generation_guard()
    contract()
    start=perf_counter()
    source=common.oracle_archive.OUT/'before_GT.json'
    camera=relay.OUT/'before_GT.json'
    previous=handoff.OUT/'before_GT.json'
    a,b,c=read(source),read(camera),read(previous)
    assert not (a['GT_open_attempts'] or b['GT_open_attempts'] or c['gt'])
    refs={read(Path(p))['key']:(p,h) for p,h in b['units'].items()}
    sensors={Path(p).parent.name:(p,h) for p,h in b['sensors'].items()}
    jobs=[(f,h,*refs[f'{Path(f).parent.name}/{Path(f).stem}'],*sensors[Path(f).stem],c)
          for f,h in a['plans'].items() if Path(f).parent.name in ('C2','C5')]
    assert len(jobs)==8
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(one,jobs))
    doc=PUBLIC/(NAME+'_PROTOCOL.md')
    assert not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(f):sha(f) for f in (source,camera,previous,doc)},
                                  totals=b['totals'],GT_open_attempts=0,seconds=perf_counter()-start))
    print('SEALED',len(units),flush=True)


def edits_relative(item):
    from scripts.a800_face_proxy_risk import truth

    f,h=item
    p=Path(f)
    assert sha(p)==h
    u=read(p)
    d,v=u['key'].split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    y=truth(md,'KITTI-V2',v)
    old=common.fair.source_mask(u['tasks']['RELAY_STATE'],u['pins']['RELAY_STATE'],md)
    result={}
    for a in ARMS[1:]:
        new=common.fair.source_mask(u['tasks'][a],u['pins'][a],md)
        gain,drop=new&~old,old&~new
        result[a]=[int(z.sum()) for z in (gain&y,gain&~y,drop&y,drop&~y)]
    return u['key'],result


def evaluate():
    r=common.evaluate(OUT,methods=ARMS,expected_units=8,slice_report=relay.prior.motion_slices)
    units=read(OUT/'before_GT.json')['units']
    with ProcessPoolExecutor(8) as pool:
        delta=dict(pool.map(edits_relative,units.items()))
    rows,cuts,support,check_rows=[],[],[],[]
    by_dir=r['metrics']['native']
    gates={}
    for d,data in by_dir.items():
        ref=data['RELAY_STATE']
        for a,v in data.items():
            edit=np.sum([rr[a] for k,rr in delta.items() if k.startswith(d+'/')],axis=0).tolist() if a in ARMS[1:] else [None]*4
            rows.append([d,a,v['HOTA'],v['HOTA']-ref['HOTA'],v['DetA'],v['DetRe'],v['AssA'],v['IDF1'],v['rows'],*edit])
            for s,cut in v['slices'].items():
                cuts.append([d,a,s,cut['HOTA']])
        for a in ('BRIDGE','ADAPT'):
            gates[f'{d}/{a}']=data[a]['HOTA']-ref['HOTA']>=.2 and data[a]['DetRe']>=ref['DetRe'] and data['BRIDGE_AT_RELAY']['HOTA']>ref['HOTA']
    for k,a in r['audits'].items():
        c=a['counts']
        c.setdefault('ADAPT_candidate_frames',c.get('BRIDGE_candidate_frames',0)-c.get('feedback_abstentions',0))
        support.append([k,a['kinematic_support'],c.get('checked_clears',0),c.get('admitted_links',0),
                        *[c.get(m+'_candidate_frames',0) for m in MODES],c.get('bridged_candidate_frames',0),
                        c.get('feedback_abstentions',0),a['paid'],a['tokens']])
        q=np.array(a['checks'])
        if len(q):
            check_rows.append([k,len(q),float(np.square(.8-q[:,4]).mean()),float(np.square(q[:,3]-q[:,4]).mean())])
        a.pop('checks')
    r.update(gate=gates,edits_relative_relay=delta)
    write(PUBLIC/(NAME+'.json'),r)
    report=[
        '# KITTI 双时距状态、关联检查与分段继承',
        f'晋级 {gates}。四段 KITTI、两个方向、1,724 条方向–表达。'
        '原完整预测和已付费答案复用，生成 GT 打开、未来帧和新增 GPU 或教师调用均为 0。'
        '全部预测封存后独立官评，精确复算误差为 0.0。',
        table(['方向','策略','HOTA','相对 RELAY','DetA','DetRe','AssA','IDF1','行数',
               '较 RELAY 增真','增假','减真','减假'],rows),
        table(['方向','诊断读出','范围','HOTA'],cuts),
        table(['单元','当帧几何覆盖','连续拒绝','获准交接','HOLD 覆盖','CHECKED 覆盖','BRIDGE 覆盖',
               'ADAPT 覆盖','继承边覆盖','递归放弃','原调用','视觉 token'],support),
        table(['单元','问前续持证据','固定 .8 Brier','递归 Brier'],check_rows),
        f'生成与前缀复验 {r["generated_seconds"]:.2f} s，独立官评阶段 {r["eval_seconds"]:.2f} s。'
        '判断的是固定框下的状态补记收益，四视频全部为 DEV。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print(gates,[(x[0],x[1],x[3]) for x in rows],flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().phase]()
