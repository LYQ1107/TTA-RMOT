"""Test the reach of paid first- and returning-identity addresses at fixed counts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from flex_uda.a100.runtime import ROOT, relocate
from scripts import a800_face_kitti_matched_identity as parent
from scripts.a800_face_budget_retime import FPS, intervals
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_paired_live import recording

NAME = 'face_entry_budget_20261203'
OUT = parent.OUT.with_name(NAME)
full, gaze, read, sha, write = parent.full, parent.gaze, parent.read, parent.sha, parent.write
ARMS = ('ORIGINAL', 'ENTRY', 'MATCHED')
STATES = ('FIRST', 'RETURN', 'CONTINUOUS')


def actions(obs, base, scores, paid, video):
    """Propose from the frozen current score and the completed previous frame."""
    frames = gaze.by_frame(obs)
    requests = defaultdict(list)
    for entry in paid:
        requests[entry[0]].append(entry)
    track_ids, indices = np.unique(obs[:,1], return_inverse=True)
    ever = np.zeros((len(base), len(track_ids)), bool)
    seen = np.zeros_like(ever)
    last = np.full(len(track_ids), -1, dtype=int)
    plans = []
    for t, ix in frames.items():
        t = int(t)
        tracks = indices[ix]
        if t in requests:
            old = last[tracks]
            readable = (old >= 0) & (obs[np.maximum(old,0),0] == t-1)
            before = base[:,np.maximum(old,0)] & readable
            visible = {int(obs[i,1]):col for col,i in enumerate(ix)}
            reserved = {(q,k) for _,q,k,*_ in requests[t]}
            changes = []
            for f,q,k,view,_ in requests[t]:
                active = scores[q,ix] > 0
                kind = np.where(active & ~before[q], np.where(ever[q,tracks],1,0),
                                np.where(~active & before[q],2,3))
                valid = np.array([(q,int(obs[i,1])) not in reserved for i in ix])
                options = np.flatnonzero(valid & (kind < 3))
                chosen = k
                classification = 3
                if len(options):
                    order = np.lexsort((obs[ix[options],1],np.abs(scores[q,ix[options]]),
                                        seen[q,tracks[options]],kind[options]))
                    j = options[order[0]]
                    chosen = int(obs[ix[j],1])
                    classification = int(kind[j])
                    reserved.add((q,chosen))
                assert k in visible
                changes.append((f,q,k,view,chosen,classification,[int(obs[ix[i],1]) for i in options]))
            reserved = {(q,k) for _,q,k,*_ in requests[t]} | {(r[1],r[4]) for r in changes}
            used = set()
            for f,q,k,view,selected,state,options in changes:
                eligible = [h for h in options if (q,h) not in reserved and (q,h) not in used]
                if eligible:
                    control = min(eligible,key=lambda h: sha256(f'0/{video}/{f}/{q}/{k}/{h}'.encode()).digest())
                else:
                    control = selected
                used.add((q,control))
                plans.append([f,q,k,view,selected,control,state])
            for _,q,k,*_ in requests[t]:
                seen[q,tracks[visible[k]]] = True
        last[tracks] = ix
        ever[:,tracks] |= base[:,ix]
    return plans


def bank(plan):
    d,v = plan['task']['pair'],plan['task']['video']
    source,target = gaze.PAIRS[d]
    path = Path(plan['task']['folder'])
    assert sha(path/'predictions_seal.json')==plan['seal_sha256']
    md = gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    base = gaze.mask_from_seal(path,md)
    data = gaze.margin_bank(target,source)
    episodes = [x for x in gaze.metadata(target)['episodes'] if x['video_id']==v]
    assert [q['expression_id'] for q in episodes]==[q['expression_id'] for q in md['episodes']]
    scores = np.stack([data[e['start']:e['stop']] for e in episodes])
    assert base.shape==scores.shape
    return d,v,source,target,md,obs,base,scores


def original_book(d,v,md,n,pins):
    path = full.independent.OUT/'units'/d/v
    assert sha(path/'sealed.json')==pins[str(path)]
    receipt = read(path/'sealed.json')
    book = Path(receipt['book'])
    assert sha(book)==receipt['answers_sha'] and not receipt['GT_open_attempts']
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    seen = read(book)
    assert len(seen)==receipt['calls']==n and all(max(r['causal_frames'])<=r['frame_id'] for r in seen)
    paid = [(r['frame_id'],ids[r['query_id']],r['track_id'],r['view'],float(r['probability'])) for r in seen]
    assert paid==sorted(paid,key=lambda a:a[0]) and len(set(r[:3] for r in paid))==n
    return paid


def prepare_one(args):
    u,pins = args
    guard = gaze.generation_guard()
    d,v,_,_,md,obs,base,scores = bank(u)
    paid = original_book(d,v,md,u['calls'],pins)
    cut = int((obs[0,0]+obs[-1,0])//2)
    visible = obs[:,0]<=cut
    choices = actions(obs,base,scores,paid,v)
    prefix = actions(obs[visible],base[:,visible],scores[:,visible],[r for r in paid if r[0]<=cut],v)
    assert prefix==[r for r in choices if r[0]<=cut]
    assert all(len(set((r[0],r[1],r[k]) for r in choices))==len(choices)==u['calls'] for k in (2,4,5))
    assert sum(r[2]!=r[4] for r in choices)==sum(r[2]!=r[5] for r in choices)
    assert all((r[2]==r[4]) == (r[2]==r[5]) for r in choices)
    assert not guard
    path = OUT/'plan'/d/(v+'.json')
    write(path,dict(unit=u,choices=choices,paid=paid,cut=cut,GT_open_attempts=0))
    return str(path),sha(path)


def prepare():
    guard = gaze.generation_guard()
    t = perf_counter()
    p = parent.OUT/'before_GT.json'
    pub = full.run.PUBLIC/(parent.NAME+'.json')
    z = read(p)
    source = read(pub)
    assert source['source']==sha(p) and source['passed'] and not z['GT_open_attempts']
    p_book = full.independent.OUT/'before_GT.json'
    old = read(p_book)
    assert not old['GT_open_attempts']
    q = ROOT/'results/multidomain_generality/margin_paths.json'
    chosen = {(m,t) for m,t in gaze.PAIRS.values()}
    hashes = {}
    for row in read(q)['files']:
        if (row['model'],row['target']) in chosen and row['coverage']=='complete':
            f=relocate(row['path'])
            assert sha(f)==row['sha256']
            hashes[str(f)] = row['sha256']
    assert len(hashes)==6 and not guard
    units = z['composition']
    expected = {(c['pair'],c['evaluated_video']) for c in gaze.cohort('full')}
    assert {(u['task']['pair'],u['task']['video']) for u in units}==expected
    assert len(units)==148 and sum(u['episodes'] for u in units)==3506 and sum(u['calls'] for u in units)==14038
    with ProcessPoolExecutor(12) as pool:
        receipts = dict(pool.map(prepare_one,[(u,old['units']) for u in units]))
    assert len(receipts)==148 and not guard
    write(OUT/'before_GT.json',dict(plans=receipts,margin_hashes=hashes,seconds=perf_counter()-t,
                                    source={str(f):sha(f) for f in (p,pub,p_book,q)},GT_open_attempts=0))
    print('SEALED 148 address plans, 14,038 slots per arm',flush=True)


def hold_answers(obs, base, scores, starts, ends, ttl):
    """Use only the focal answer and preserve the original per-frame membership count."""
    result = base.copy()
    held = {}
    known = set()
    previous = None
    swaps = 0
    for f,ix in gaze.by_frame(obs).items():
        where = {int(obs[i,1]):int(i) for i in ix}
        held = {k:r for k,r in held.items() if previous==f-1 and f<r[0]+ttl and k[1] in where}
        for q,tr,truth in starts.get(f,()):
            held[q,tr] = (f,truth)
        for q,tr,p in ends.get(f,()):
            known.add((q,tr))
            r=held.get((q,tr))
            if r and r[0]<f and ((r[1] and p<=.1) or (not r[1] and p>=.9)):
                del held[q,tr]
        blocked = known | set(held)
        for (q,tr),(_,answer) in held.items():
            i = where[tr]
            if result[q,i]==answer:
                continue
            alternatives = [j for k,j in where.items() if (q,k) not in blocked and result[q,j]==answer]
            if alternatives:
                j = min(alternatives,key=lambda k:((1 if answer else -1)*scores[q,k],k))
                result[q,i],result[q,j] = answer,not answer
                blocked.add((q,int(obs[j,1])))
                swaps += 1
        np.testing.assert_array_equal(result[:,ix].sum(1),base[:,ix].sum(1))
        previous=f
    return result,swaps


def contract():
    obs = np.array([(f,k) for f in range(4) for k in (10,20,30)])
    base = np.array([[True,False,False]*4])
    score = np.tile([.7,.2,.3],(1,4))
    paid = [(1,0,10,'CROP',.95),(2,0,10,'CROP',.99)]
    choices = actions(obs,base,score,paid,'test')
    assert [r[4:6] for r in choices] == [[20,30],[20,30]]
    assert actions(obs[:6],base[:,:6],score[:,:6],paid[:1],'test')==choices[:1]
    edited,n = hold_answers(obs,base,score,{1:[(0,10,False)]},{1:[(0,10,.95)],2:[(0,10,.99)]},3)
    target = base.copy()
    target[:,3:6] = [False,False,True]
    np.testing.assert_array_equal(edited,target)
    assert n==1
    locked,n = hold_answers(obs,base,score,{1:[(0,20,True)]},{0:[(0,10,.95)]},3)
    np.testing.assert_array_equal(locked,base)
    assert n==0
    print('PASS matched address slots, causal prefixes, delayed veto and fixed counts',flush=True)


def entry_counts(obs,base,y,paid):
    tracks,idx = np.unique(obs[:,1],return_inverse=True)
    elapsed = np.full(len(tracks),-1,dtype=int)
    ever = np.zeros((len(base),len(tracks)),bool)
    known = np.zeros_like(ever)
    by_frame = defaultdict(list)
    for f,q,k,*_ in paid:
        by_frame[f].append((q,int(np.searchsorted(tracks,k))))
    n = np.zeros((3,5),dtype=np.int64)
    for f,ix in gaze.by_frame(obs).items():
        ids = idx[ix]
        last = elapsed[ids]
        contiguous = (last>=0) & (obs[np.maximum(last,0),0]==f-1)
        now = base[:,ix]
        before = base[:,np.maximum(last,0)] & contiguous
        flags = (now&~ever[:,ids],now&ever[:,ids]&~before,now&before)
        has_any = np.sum(~now,axis=1) > 0
        just = np.zeros_like(now)
        positions = {int(k):i for i,k in enumerate(ids)}
        for q,k in by_frame[f]:
            just[q,positions[k]] = True
        for i,a in enumerate(flags):
            n[i] += [a.sum(),(a&y[:,ix]).sum(),(a&known[:,ids]).sum(),(a&just).sum(),(a&has_any[:,None]).sum()]
        ever[:,ids] |= now
        for q,k in by_frame[f]:
            known[q,k] = True
        elapsed[ids]=ix
    assert n[:,0].sum()==base.sum() and n[:,1].sum()==(base&y).sum()
    return n.tolist()


def run_exposure(obs, base, y, paid):
    """Attribute contiguous selected runs to their first frame, for offline diagnosis."""
    asked = defaultdict(list)
    for f,q,tr,*_ in paid:
        asked[q,tr].append(f)
    stats = np.zeros((3,2,4,3),np.int64)
    for tr in np.unique(obs[:,1]):
        ix = np.flatnonzero(obs[:,1]==tr)
        frames = obs[ix,0]
        continuity = np.diff(frames)==1
        bits = base[:,ix]
        labels = y[:,ix]
        available = np.zeros_like(bits)
        available[:,1:] = bits[:,:-1]&continuity
        start_q,start_i = np.nonzero(bits&~available)
        available.fill(False)
        available[:,:-1] = bits[:,1:]&continuity
        end_q,end_i = np.nonzero(bits&~available)
        np.testing.assert_array_equal(start_q,end_q)
        correct = np.cumsum(np.pad(labels,((0,0),(1,0))),axis=1)
        seen = set()
        for q,i,j in zip(start_q,start_i,end_i,strict=True):
            first = int(frames[i])
            last = int(frames[j])
            stage = 0 if q not in seen else 1 if i>0 and continuity[i-1] else 2
            seen.add(q)
            clock = asked[q,tr]
            if clock and clock[0]<first:
                access = 0
            elif clock and clock[0]==first:
                access = 1
            elif clock and clock[0]<=last:
                access = 2
            else:
                access = 3
            length = j-i+1
            tp = correct[q,j+1]-correct[q,i]
            stats[stage,int(labels[q,i]),access] += (1,length,tp)
    assert stats[...,1].sum()==base.sum() and stats[...,2].sum()==(base&y).sum()
    return stats


def exposure_one(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin = item
    f = Path(path)
    assert sha(f)==pin
    p = read(f)
    assert not p['GT_open_attempts']
    d,v,_,target,md,obs,base,_ = bank(p['unit'])
    stats = run_exposure(obs,base,truth(md,target,v),p['paid'])
    return d,v,stats.tolist()


def exposure():
    """Describe run length and evidence coverage without changing any prediction."""
    path = OUT/'before_GT.json'
    z = read(path)
    assert not z['GT_open_attempts'] and len(z['plans'])==148
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = list(pool.map(exposure_one,z['plans'].items()))
    result = {}
    exposure_rows, error_rows = [],[]
    for d in gaze.PAIRS:
        totals = np.asarray([a for p,_,a in units if d==p]).sum(0)
        result[d] = totals.tolist()
        for state,counts in zip(('首次','连续可见后重新入选','断帧后重新入选'),totals,strict=True):
            summary = counts.sum(1)
            for label,(runs,observations,matched) in zip(('首帧误选','首帧真匹配'),summary.tolist(),strict=True):
                exposure_rows.append([d,state,label,runs,observations,matched,observations-matched,observations/max(1,runs)])
            n = counts[0,:,:].T
            errors = n[1]-n[2]
            error_rows.append([d,state,*counts[0,:,0].tolist(),*errors.tolist()])
    dest = full.run.PUBLIC/'face_entry_run_exposure_20261203'
    secs = perf_counter()-start
    write(dest.with_suffix('.json'),dict(source=sha(path),seconds=secs,results=result,units=units,oracle=True))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 首次错误入选在连续名单中的持续时间',
        '事后描述。六方向 148 个单元，按当前已封存的原生名单和固定匹配，统计连续可见且持续入选的每个句子–轨迹段。'
        '首帧匹配决定分组。原预测未参与重新生成，GT 只进入此离线统计。',
        table(['方向','选中段起点','首帧标签','段数','观测行','真匹配行','误选行','平均每段帧数'],exposure_rows),
        table(['方向','选中段起点','此前已问段','首帧问段','段内才问段','直到段尾没问段',
               '此前已问误选行','首帧问误选行','段内才问误选行','直到段尾没问误选行'],error_rows),
        '最后一表只统计首帧误选的段。段内才问是离线覆盖统计，在线选择不能预知此类问答。'
        f'本次 CPU 诊断用时 {secs:.3f} 秒，新增教师和 GPU 均为零。',
        f'[预算试验]({NAME}.md)'
    ))+'\n',encoding='utf-8')
    print('Six-direction run exposure tallied',flush=True)


def diagnose_one(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin = item
    p = Path(path)
    assert sha(p)==pin
    z = read(p)
    assert not z['GT_open_attempts']
    d,v,source,target,md,obs,base,scores = bank(z['unit'])
    y = truth(md,target,v)
    filters = defaultdict(list)
    for f,q,k,_,p in z['paid']:
        filters[f].append((q,k,p))
    addr = {(int(f),int(k)):i for i,(f,k) in enumerate(obs)}
    tasks = [dict(z['unit']['task'],method='BASE')]
    stats = {}
    root = OUT/'oracle'/d/v
    visible = obs[:,0]<=z['cut']
    for label,key in zip(ARMS,(2,4,5),strict=True):
        offers = defaultdict(list)
        selected = []
        for row in z['choices']:
            f,q,k = row[0],row[1],row[key]
            i = addr[f,k]
            offers[f].append((q,k,bool(y[q,i])))
            selected.append((q,i))
        result,swaps = hold_answers(obs,base,scores,offers,filters,round(FPS[target]))
        early,_ = hold_answers(obs[visible],base[:,visible],scores[:,visible],offers,filters,round(FPS[target]))
        np.testing.assert_array_equal(result[:,visible],early)
        q,i = np.asarray(selected,dtype=int).reshape(-1,2).T
        add,drop = result & ~base,base & ~result
        stats[label] = dict(slots=len(q),changed=sum(r[key]!=r[2] for r in z['choices']),
                            true_asked=int(y[q,i].sum()), disagree=int((base[q,i]!=y[q,i]).sum()), swaps=swaps,
                            found=int((add&y).sum()), lost=int((drop&y).sum()))
        folder = root/label
        gaze.seal_mask(folder,md,result.ravel(),target=target,model=source,method=label+'_ORACLE',
                       GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                       extra=dict(offline_oracle_uses_GT=True,plan_sha256=pin))
        tasks.append(dict(pair=d,video=v,method=label,folder=str(folder)))
    pinfile = root/'sealed.json'
    states = entry_counts(obs,base,y,z['paid'])
    write(pinfile,dict(tasks=tasks,stats=stats,entry=states,source=pin,oracle=True))
    return str(pinfile),sha(pinfile)


def oracle():
    start = perf_counter()
    p = OUT/'before_GT.json'
    z = read(p)
    assert len(z['plans'])==148 and not z['GT_open_attempts'] and all(sha(Path(f))==h for f,h in z['source'].items())
    assert all(sha(Path(f))==h for f,h in z['margin_hashes'].items())
    with ProcessPoolExecutor(14) as pool:
        paths=dict(pool.map(diagnose_one,z['plans'].items()))
    write(OUT/'before_eval.json',dict(units=paths,seal=sha(p),seconds=perf_counter()-start))
    print('SEALED 444 count-preserving oracle predictions',flush=True)


def evaluate():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start = perf_counter()
    p = OUT/'before_eval.json'
    z = read(p)
    assert z['seal']==sha(OUT/'before_GT.json') and len(z['units'])==148
    data = []
    for f,h in z['units'].items():
        assert sha(Path(f))==h
        data.append(read(Path(f)))
    tasks = [t for row in data for t in row['tasks'] if t['method']!='BASE']
    assert len(tasks)==444 and all(u['oracle'] for u in data)
    with ProcessPoolExecutor(20) as pool:
        keys = list(pool.map(oracle_evaluate,tasks))
    elapsed = perf_counter()-start
    coverage = {f:sha(Path(f)/'official_completion.json') for f in keys}
    write(OUT/'official.json',dict(receipts=coverage,source=sha(p),seconds=elapsed))
    report = {}
    entry_rows=[]
    metrics=[]
    rates=[]
    for d,(_,target) in gaze.PAIRS.items():
        group=[u for u in data if u['tasks'][0]['pair']==d]
        scores = {}
        contrasts = defaultdict(dict)
        count = np.asarray([u['entry'] for u in group]).sum(0)
        for state,(n,y,h,a,s) in zip(STATES,count.tolist(),strict=True):
            entry_rows.append([d,state,n,y,100*y/max(n,1),h,a,s])
        for label in ('BASE',*ARMS):
            refs=[t for u in group for t in u['tasks'] if t['method']==label]
            value,stat,err = full.run.cold.result(refs)
            assert len(refs)==len(group) and err==0
            scores[label] = value
            metrics.append([d,label,*[value[k] for k in ('HOTA','AssA','DetA','TP50','FP50')]])
            if label in ARMS:
                a=Counter()
                for u in group:
                    a.update(u['stats'][label])
                rates.append([d,label,*[a[k] for k in ('slots','changed','true_asked','disagree','swaps','found','lost')]])
            for video,score in stat.items():
                old = contrasts[recording(video) if target=='SportsMOT' else video]
                old[label]=old.get(label,0)+score
        report[d]=dict(scores=scores,entry=count.tolist(),differences={k:intervals(contrasts,'ENTRY',k,target=='KITTI-V2')
                                                                       for k in ('BASE','ORIGINAL','MATCHED')})
    macro = {a:mean(u['scores'][a]['HOTA'] for u in report.values()) for a in ('BASE',*ARMS)}
    diffs = {a:macro['ENTRY']-macro[a] for a in ('ORIGINAL','MATCHED')}
    wins = sum(min(v['differences'][a]['delta'] for a in diffs)>0 for v in report.values())
    passed = min(diffs.values())>=.3 and wins>=4
    dest = full.run.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(oracle=True,count_locked=True,new_GPU=0,new_teacher=0,GT_open_attempts=0,
                                         results=report,macro=macro,contrasts=diffs,win_count=wins,passed=passed,
                                         source=sha(p),official=sha(OUT/'official.json'),rates=rates))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 首次身份与重新入选在原预算时钟的覆盖',
        '覆盖全 148 个方向–视频和 3,506 条表达。每臂 14,038 个旧询问时刻和查询，选址先封存再读取 GT。'
        '六向 444 个完美答复预测先封存后独立官方评测，HOTA 聚合复算误差为 0.0。GPU 和新教师均为 0。',
        table(['规则','宏平均 HOTA'],list(macro.items())),
        f"ENTRY 相对原地址 {diffs['ORIGINAL']:+.6f}，相对同改问对照 {diffs['MATCHED']:+.6f}。"
        f"同时提高 {wins}/6 个方向。实际冻结教师换地址门槛{'通过' if passed else '未通过'}。",
        '以下 ORIGINAL、ENTRY、MATCHED 都使用完美当前二值答复，并包含原父名单的旧答知识。'
        '原人数始终保持，因此仅衡量附加地址覆盖，不能作为实际换走旧问后的部署成绩。',
        table(['方向','规则','HOTA','AssA','DetA','TP50','FP50'],metrics),
        table(['方向','原名单阶段','候选行','真匹配','真匹配率 %','此前问过','同帧直接问','同场有未选候选'],entry_rows),
        table(['方向','规则','原槽','改地址','问到真匹配','完美答复与父名单冲突','替换次数','换入真匹配','退出真匹配'],rates),
        table(['方向','ENTRY 减去','HOTA 差','95% 视频聚类区间'],
              [[d,k,r['delta'],r['ci95']] for d,u in report.items() for k,r in u['differences'].items()]),
        f"独立官方阶段 {elapsed:.3f} 秒，可复用既有预测字节相同的官方 episode 充分统计量。全部为 DEV。",
        f'[事前登记]({NAME}_PROTOCOL.md) · [当前正式组合]({parent.NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(macro,diffs,wins,passed,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','prepare','oracle','evaluate','exposure'))
    globals()[cli.parse_args().phase]()
