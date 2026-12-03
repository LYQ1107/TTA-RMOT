"""Replay causal conjunction proofs from the original paid F25 answers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np

from flex_uda.active.query_entailment import describe
from scripts import a800_face_entry_budget as clock
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_composed_answers_20261203'
OUT = clock.OUT.with_name(NAME)
gaze, read, sha, write = clock.gaze, clock.read, clock.sha, clock.write


def compile_tags(texts, target):
    tags = []
    for text in texts:
        properties = (predicate if target == 'KITTI-V2' else describe)(text)
        if properties and 'tshirt' in properties and not re.search(r'(?<![\w-])shirt\b', text.lower()):
            properties = {a for a in properties if a != 'shirt' and not a.startswith('shirt:')}
        tags.append(properties)
    bits = {p: 1 << i for i,p in enumerate(sorted(set().union(*(t or set() for t in tags))))}
    return {i:sum(bits[p] for p in t) for i,t in enumerate(tags) if t}


def entails(queries, answers):
    """Return each sign and the minimum kind of proof, or abstain on conflicts."""
    yes = {attrs for attrs, sign in answers if sign > 0}
    no = {attrs for attrs, sign in answers if sign < 0}
    known = 0
    for attrs in yes:
        known |= attrs
    if any(negative & known == negative for negative in no):
        return {}, True
    proofs = {}
    for q,wanted in queries.items():
        if wanted & known == wanted:
            proofs[q] = (1, any(wanted & attrs == wanted for attrs in yes))
        elif any(negative & (known | wanted) == negative for negative in no):
            proofs[q] = (-1, any(negative & wanted == negative for negative in no))
    return proofs, False


def replay(obs, queries, paid, fps, nquery):
    """Return pre-answer and after-answer signed maps; ±2 denotes a composite proof."""
    pre = np.zeros((nquery,len(obs)),dtype=np.int8)
    final = np.zeros_like(pre)
    arrivals = defaultdict(dict)
    for t,q,tr,_,p in paid:
        arrivals[t].setdefault(tr, {})[q] = p
    states = {}
    tally = Counter()
    for t,columns in gaze.by_frame(obs).items():
        visible = {int(obs[j,1]):int(j) for j in columns}
        current = arrivals.get(t,{})
        assert current.keys() <= visible.keys()
        states = {tr:memory for tr,memory in states.items() if tr in visible and memory[0]==t-1}
        for tr,j in visible.items():
            here = current.get(tr,{})
            if tr not in states and not here:
                continue
            _, evidence, protected = states.get(tr,(t,[],set()))
            evidence = [r for r in evidence if t-r[0]<=fps]
            if evidence:
                before, _ = entails(queries, [r[1:] for r in evidence])
                for q,(sign,single) in before.items():
                    if q not in protected:
                        pre[q,j] = sign*(1 if single else 2)
            protected.update(here)
            for q,p in here.items():
                if q in queries and (p>=.9 or p<=.1):
                    evidence.append((t,queries[q],1 if p>=.9 else -1))
                    tally['eligible_replies'] += 1
            if evidence:
                after, conflict = entails(queries,[r[1:] for r in evidence])
                tally['conflicts'] += conflict
                for q,(sign,single) in after.items():
                    if q not in protected:
                        final[q,j] = sign*(1 if single else 2)
            states[tr] = (t,evidence,protected)
    return pre,final,tally


def contract():
    q = {0:1,1:2,2:3,3:5,4:4}
    assert entails(q,[(1,1),(2,1)])[0][2] == (1,False)
    assert entails(q,[(1,1),(5,-1)])[0][4] == (-1,False)
    assert entails(q,[(1,1),(2,1),(3,-1)]) == ({},True)
    assert entails(q,[(3,1)])[0][0] == (1,True)
    obs = np.array([[1,7],[2,7],[3,7],[5,7],[6,7]])
    tape = [(1,0,7,'view',.99),(2,1,7,'view',.99),(6,2,7,'view',.01)]
    previous, result, _ = replay(obs,q,tape,2,len(q))
    assert result[2].tolist()==[0,2,2,0,0]
    assert previous[2].tolist()==[0,0,2,0,0]
    assert not np.any(result[0]) and not np.any(result[1])
    for k in (1,2,3,4):
        prefix = replay(obs[:k],q,[r for r in tape if r[0]<=obs[k-1,0]],2,len(q))
        np.testing.assert_array_equal(previous[:,:k],prefix[0])
        np.testing.assert_array_equal(result[:,:k],prefix[1])
    assert compile_tags(['person in red tshirt','person in red shirt'],'Dance')[0] != compile_tags(
        ['person in red tshirt','person in red shirt'],'Dance')[1]
    print('PASS positive and negative composition, contradiction, causal prefix and identity gaps',flush=True)


def unit(item):
    guard = gaze.generation_guard()
    filename,pin = item
    source = Path(filename)
    assert sha(source)==pin
    z = read(source)
    assert not z['GT_open_attempts']
    d,v,_,target,md,obs,base,_ = clock.bank(z['unit'])
    queries = compile_tags([q['query_text'] for q in md['episodes']],target)
    pre,post,tally = replay(obs,queries,z['paid'],clock.FPS[target],len(base))
    keep = obs[:,0] <= z['cut']
    short = replay(obs[keep],queries,[r for r in z['paid'] if r[0]<=z['cut']],clock.FPS[target],len(base))
    np.testing.assert_array_equal(pre[:,keep],short[0])
    np.testing.assert_array_equal(post[:,keep],short[1])
    pred = np.where(abs(post)==2,post>0,base)
    folder = OUT/d/v
    folder.mkdir(parents=True,exist_ok=True)
    coverage = folder/'coverage.npz'
    sparse = {}
    for label,data in (('pre',pre),('post',post)):
        rows,columns = np.nonzero(data)
        sparse[label] = np.vstack((rows,columns,data[rows,columns])).astype(np.int32)
    np.savez_compressed(coverage,**sparse)
    reference = dict(z['unit']['task'],method='BASE')
    changed = bool(np.any(pred!=base))
    task = (clock.full.publish_prediction(folder/'COMPOSE',md,pred,d,'COMPOSE') if changed else
            dict(reference,method='COMPOSE'))
    dest = folder/'sealed.json'
    assert not guard
    write(dest,dict(source=filename,source_sha=pin,coverage_sha=sha(coverage),tasks={'BASE':reference,'COMPOSE':task},
                    tasks_sha={a:sha(Path(t['folder'])/'predictions_seal.json') for a,t in
                               [('BASE',reference),('COMPOSE',task)]},changed=changed,parsed=len(queries),
                    total={k:z['unit'][k] for k in ('episodes','calls','tokens')},stats=dict(tally),GT_open_attempts=0))
    return str(dest),sha(dest)


def generate():
    contract()
    guard = gaze.generation_guard()
    source = clock.OUT/'before_GT.json'
    z = read(source)
    assert not z['GT_open_attempts'] and len(z['plans'])==148
    assert all(sha(Path(p))==h for p,h in {**z['source'],**z['margin_hashes']}.items())
    started = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(unit,z['plans'].items()))
    assert not guard and len(units)==148
    write(OUT/'before_GT.json',dict(units=units,source=sha(source),wall=perf_counter()-started,GT_open_attempts=0))
    print('SEALED 148 full predictions and proof supports',flush=True)


def audit(job):
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_posterior_roster_transfer import uniform_unit
    from scripts.a800_face_predicate_ceiling import matrices
    from scripts import a800_face_identity_edge_bound as bound
    from scripts.a800_face_stream25_report import hota

    filename,x,uniform_pin = job
    source = Path(x['source'])
    assert sha(source)==x['source_sha']
    orig = read(source)
    d,v,_,target,md,obs,base,_ = clock.bank(orig['unit'])
    path = Path(filename).with_name('coverage.npz')
    assert sha(path)==x['coverage_sha']
    with np.load(path) as tape:
        pre={(q,j):p for q,j,p in tape['pre'].T}
        q,j,p=tape['post']
    y = truth(md,target,v)
    data = np.asarray([r.split(',')[:6] for r in md['videos'][v]['lines']],float)
    fs = data[:,0].astype(int)
    assert np.array_equal(fs,obs[:,0]+(target=='KITTI-V2')) and np.array_equal(data[:,1],obs[:,1])
    ids = np.unique(data[:,1],return_inverse=True)[1]
    boxes = np.vstack((data[:,2:6],np.zeros(4)))
    frame_count = max(int(fs.max()),max(e['frame_count'] for e in md['episodes']))+1
    pad = np.full((frame_count,np.bincount(fs).max()),len(fs),int)
    for t,ix in gaze.by_frame(np.column_stack((fs,ids))).items():
        pad[t,:len(ix)] = ix
    covered = np.zeros_like(base)
    novel = abs(p)==2
    covered[q[novel],j[novel]] = True
    pred = np.where(covered,False,base)
    pred[q[p==2],j[p==2]] = True
    source_task = Path(x['tasks']['BASE']['folder'])
    base_tables = matrices(source_task)
    parent = np.zeros((2,19))
    upper = np.zeros_like(parent)
    gtfolder = bound.gt_root(target)/'gt_template'/v
    for i,episode in enumerate(md['episodes']):
        expression = episode['expression_id']
        original = base_tables[v+'+'+expression]
        parent += original
        if not covered[i].any():
            upper += original
            continue
        lines = (gtfolder/expression/'gt.txt').read_text().splitlines()
        gt = np.asarray([r.split(',')[:8] for r in lines if r.strip()],float).reshape(-1,8)
        result,_ = bound.episode(gt,fs,ids,boxes,pad,base[i],covered[i])
        limit = result[1]
        assert np.all(limit[0]+1e-7>=original[0]) and np.all(limit[1]<=original[1]+1e-7)
        upper += limit
    assert abs(hota(parent)-read(source_task/'official_completion.json')['HOTA_unrounded'])<1e-8
    add = pred & ~base
    drop = base & ~pred
    queries={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    columns={tuple(r):i for i,r in enumerate(obs)}
    paid={(t,q,tr) for t,q,tr,*_ in orig['paid']}
    tally=Counter(x['stats'])
    tally.update(positive=int((p==2).sum()),negative=int((p==-2).sum()),single=int((abs(p)==1).sum()),
                 true_add=int((add&y).sum()),false_add=int((add&~y).sum()),
                 true_drop=int((drop&~y).sum()),false_drop=int((drop&y).sum()))
    for entry in uniform_unit(d,v,uniform_pin):
        request = entry['request']
        t,query,tr = request['frame_id'],queries[request['query_id']],request['track_id']
        assert max(entry['causal_frames']) <= t
        if (t,query,tr) in paid:
            continue
        probability = float(entry['answer']['yes_probability'])
        j = columns[t,tr]
        vote = pre.get((query,j),0)
        if abs(vote)!=2:
            continue
        tally['teacher_holdout'] += 1
        if probability>=.9 or probability<=.1:
            tally['teacher_confident'] += 1
            tally['teacher_agree'] += int((vote>0)==(probability>=.9))
        tally['holdout_GT_agree'] += int((vote>0)==bool(y[query,j]))
    return d,v,upper,tally


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_cohort_drift import paired_macro
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_paired_live import recording
    from scripts.a800_face_posterior_roster_transfer import UNIFORM
    from scripts.a800_face_stream25_report import hota

    started = perf_counter()
    master = OUT/'before_GT.json'
    seal = read(master)
    assert not seal['GT_open_attempts'] and seal['source']==sha(clock.OUT/'before_GT.json')
    source = UNIFORM/'before_GT.json'
    archive = read(source)
    assert not archive['GT_open_attempts']
    units,new,jobs = [],[],[]
    for f,h in seal['units'].items():
        assert sha(Path(f))==h
        row = read(Path(f))
        assert not row['GT_open_attempts']
        for arm,t in row['tasks'].items():
            folder = Path(t['folder'])
            assert sha(folder/'predictions_seal.json')==row['tasks_sha'][arm]
            gaze.verify_predictions(folder)
        t = row['tasks']['COMPOSE']
        d,v = t['pair'],t['video']
        jobs.append((f,row,archive['units'][str(UNIFORM/'units'/'FULL'/d/v)]))
        units.append(row)
        if row['changed']:
            new.append(t)
    expected = dict(episodes=3506,calls=14038,tokens=2422554)
    assert len(units)==148 and {k:sum(u['total'][k] for u in units) for k in expected}==expected
    official = OUT/'official_receipts.json'
    prior = read(official) if official.exists() else None
    if prior is not None:
        assert prior['source']==sha(master)
    elif new:
        metrics = evaluate_many(new,max_workers=12,use_cache=False)
        assert metrics['evaluated_tasks']==len(new) and not metrics['cache_hits']
    pins = {}
    for t in new:
        folder = Path(t['folder'])
        f = folder/'official_completion.json'
        receipt = read(f)
        assert receipt['status']=='PASS' and receipt['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert receipt['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        pins[str(f)] = sha(f)
    if prior is None:
        write(official,dict(source=sha(master),receipts=pins))
    else:
        assert prior['receipts']==pins
    with ProcessPoolExecutor(12) as pool:
        audit_rows = list(pool.map(audit,jobs))
    reference = read(PUBLIC/'face_latest_count_identity_20261203.json')
    summary,clusters = {},{}
    for d,(_,target) in gaze.PAIRS.items():
        sub = [u for u in units if u['tasks']['BASE']['pair']==d]
        scores,films = {},{}
        for arm in ('BASE','COMPOSE'):
            scores[arm],films[arm],error = result([u['tasks'][arm] for u in sub])
            assert error==0 and len(films[arm])==len(sub)
        clusters[d] = defaultdict(lambda:defaultdict(lambda:np.zeros((2,19))))
        for v in films['BASE']:
            grouping = recording(v) if target=='SportsMOT' else v
            clusters[d][grouping]['BASE'] += films['BASE'][v]
            clusters[d][grouping]['ADAPT'] += films['COMPOSE'][v]
        single = reference['single_box_reference'][d]['single']
        base = scores['BASE']['HOTA']
        assert abs(base-reference['metrics'][d]['BASE']['HOTA'])<1e-9
        sub_audit = [(u,c) for label,_,u,c in audit_rows if d==label]
        upper = hota(np.sum([u for u,c in sub_audit],axis=0))
        assert upper+1e-7>=max(base,scores['COMPOSE']['HOTA'])
        counts = Counter()
        for _,c in sub_audit:
            counts.update(c)
        summary[d] = dict(scores=scores,relative=scores['COMPOSE']['HOTA']-single,
                          upper=upper,upper_relative=upper-single,counts=dict(counts),
                          bootstrap=clock.intervals(clusters[d],'ADAPT','BASE',target=='KITTI-V2'))
    delta = mean(r['scores']['COMPOSE']['HOTA']-r['scores']['BASE']['HOTA'] for r in summary.values())
    macro = mean(r['scores']['COMPOSE']['HOTA'] for r in summary.values())
    confidence = paired_macro(clusters)
    relative = mean(r['relative'] for r in summary.values())
    ceiling = mean(r['upper_relative'] for r in summary.values())
    promoted = bool(delta>0 and sum(summary[d]['upper_relative']>=15 for d in ('C2','C3','C5'))>=2)
    path = PUBLIC/NAME
    write(path.with_suffix('.json'),dict(summary=summary,macro=macro,delta=delta,relative=relative,
                                       ceiling=ceiling,confidence=confidence,promoted=promoted,
                                       source=sha(master),uniform_archive_sha=sha(source),totals=expected,
                                       phase_seconds=[seal['wall'],perf_counter()-started],new_tasks=len(new),
                                       new_teacher=0,GPU_hours=0,GT_open_attempts=0))
    score_rows = [[d,r['scores']['BASE']['HOTA'],*[r['scores']['COMPOSE'][k] for k in ('HOTA','DetA','AssA','IDF1')],
                   r['relative'],r['upper_relative']] for d,r in summary.items()]
    detail = ('single','positive','negative','conflicts','true_add','false_add','true_drop','false_drop',
              'teacher_holdout','teacher_confident','teacher_agree','holdout_GT_agree')
    path.with_suffix('.md').write_text('\n\n'.join((
        '# 同一轨迹的多答复组合',
        f'六方向 HOTA 均值 {macro:.6f}，相对正式 F25 {delta:+.6f}，视频聚类 95% CI {confidence}。'
        f'相对原满额单框 {relative:+.6f}。只允许修改组合证明所触及位置时，离线乐观上界为 {ceiling:+.6f}。'
        f'通过真实组合购问的准入条件：{promoted}。',
        table(['方向','正式 F25','组合 HOTA','DetA','AssA','IDF1','减满额单框','上界减满额单框'],score_rows),
        table(['方向','单答复','新增 Yes','新增 No','冲突观测','补真','误补','删假','错删',
               '留档可比','其中强答复','强答复一致','留档位置与 GT 一致'],
              [[d,*[r['counts'].get(k,0) for k in detail]] for d,r in summary.items()]),
        '覆盖 148 单元、3,506 条表达。沿用 14,038 次答复、2,422,554 视觉 token，新增教师调用和 GPU 时长均为 0。'
        f'逐视频验证因果前缀，GT 打开尝试为 0，先封存再离线 TrackEval。需新评测的 {len(new)} 个单元'
        '和直接复用的基线单元均通过精确聚合。保留原 ID 和框。',
        '教师一致性使用前帧可见证据与非原付费地址。GT 匹配只用于事后诊断。'
        '多个回答共享同一老师，其错误仍可能相关，不能将逻辑一致当作标签正确。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ))+'\n',encoding='utf-8')
    print(macro,delta,relative,ceiling,promoted,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().phase]()
