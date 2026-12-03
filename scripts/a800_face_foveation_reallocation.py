"""Reinvest exact same-frame visual reuse into new causal candidate views."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from statistics import mean
from time import perf_counter
import os

import numpy as np
from scipy.stats import rankdata
import torch

from scripts import a800_face_packed_clock_full as clock
from scripts import a800_face_packed_clock_reach as reach
from scripts.a800_face_measurement_tables import table

NAME = 'face_foveation_reallocation_20261204'
MODULE = 'scripts.a800_face_foveation_reallocation'
OUT = Path('/dev/shm') / NAME
PUBLIC = clock.PUBLIC
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
PARENT = clock.OUT
PILOT = {('C1', 'dancetrack0004'), ('C3', 'v_00HRwkvvjtQ_c001')}
N_PILOT = 10
ROLES = ('ADD', 'REMOVE')
read, write, sha = clock.read, clock.write, clock.sha
gaze, archive, packed = clock.gaze, clock.archive, clock.packed


def groups(rows):
    """Each entry contains (slot, track, rendered image digest)."""
    buckets = defaultdict(list)
    for i, track, image in rows:
        buckets[track, image].append(i)
    return [ix[j:j+4] for ix in buckets.values() for j in range(0, len(ix), 4)]


def options(tracks, scores, selected, excluded, seen, benefits):
    ranks = (rankdata(scores, method='average') - .5) / len(tracks)
    risk = np.where(selected, 1 - ranks, ranks) * benefits[selected.astype(int)]
    indices = [i for i, k in enumerate(tracks) if k not in excluded and k not in seen]
    return sorted(indices, key=lambda j: (-risk[j], tracks[j])), risk


def update(feedback, role, answer):
    p = answer if role == 0 else 1 - answer
    weight = p if p >= .9 else 0.
    feedback[role] += np.array([weight, 1 - weight])


def contract():
    clock.shared.contract()
    assert groups([(i, 7, 'same' if i < 5 else 'different') for i in range(6)]) == [[0,1,2,3],[4],[5]]
    assert groups([(0, 7, 'same'), (1, 8, 'same')]) == [[0], [1]]
    f = np.ones((2,2))
    tracks = [1,2,3,4]
    old = np.array([1,0,0,1], dtype=bool)
    score = np.array([.8,.6,.4,.2])
    order, risk = options(tracks,score,old,{3},{1},f[:,0]/f.sum(1))
    assert order == [3,1] and risk[3] > risk[1]
    update(f,1,.02)
    assert f[1,0] == 1.98 and f[0,0] == 1.
    update(f,0,.89)
    assert f[0].tolist() == [1.,2.]
    print('PASS exact visual grouping, unseen physical candidates, signed risk and frame-delayed feedback', flush=True)


def plan(pilot):
    guard = gaze.generation_guard()
    ref = PARENT / 'plan.json'
    parent = read(ref)
    assert len(parent['units']) == 148 and not parent['GT_open_attempts']
    source = archive.OUT / 'before_GT.json'
    assert parent['source'] == sha(source)
    assert all(sha(Path(f)) == h for f,h in read(source)['margin_hashes'].items())
    units, totals = {}, Counter()
    for f,h in parent['units'].items():
        path = Path(f)
        original = read(path)
        d,v = original['key'].split('/')
        if pilot and d not in ('C2','C5') and (d,v) not in PILOT:
            continue
        assert sha(path) == h and not original['GT_open_attempts']
        file = OUT / 'plans' / d / path.name
        new = {k: original[k] for k in ('key','src','mid','book','calls','tokens','queries','GT_open_attempts')}
        write(file, dict(new, prior=[f,h]))
        units[str(file)] = sha(file)
        totals.update({k:new[k] for k in ('calls','tokens','queries')})
    assert len(units) == (N_PILOT if pilot else 148) and not guard
    if not pilot:
        assert dict(totals) == parent['totals']
    write(OUT/'plan.json', dict(units=units,totals=totals,source=sha(ref),protocol=sha(PROTOCOL),GT_open_attempts=0))
    print('PHYSICAL PLAN SEALED', len(units), dict(totals), flush=True)


def acquire(file, proof, teacher, guard):
    started = perf_counter()
    assert sha(file) == proof
    p = read(file)
    d,v = p['key'].split('/')
    folder = OUT/'evidence'/d/v
    mark = folder/'sealed.json'
    scores = folder/'scores.json'
    if mark.exists():
        saved = read(mark)
        assert saved['plan'] == proof and saved['scores'] == sha(scores) and not saved['GT_open_attempts']
        return
    assert all(sha(Path(f)) == sig for f,sig in (p['src'],p['book'],p['prior'])) and not p['GT_open_attempts']
    z = read(Path(p['src'][0]))
    prior = read(Path(p['book'][0]))
    _,_,_,target,md,obs,base,raw = archive.bank(z['unit'])
    video = md['videos'][v]
    boxes = np.asarray([r.split(',')[2:6] for r in video['lines']], float)
    typed = clock.KINDS.typed_candidates(video)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    frames = gaze.by_frame(obs)
    ttl = archive.FPS[target]
    history = []
    spec = dict(target=target,video_id=v,image_root=video['image_root'],observations=history,image_offset=0,
                extension='.jpg' if target=='SportsMOT' else '.png',delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    teacher.set_videos([spec])
    backend = teacher.backend
    feedback = np.ones((2,2))
    recent = {}
    records, answers, errors = [], [], []
    cost = Counter()
    old = 0
    for t,entries in groupby(enumerate(z['paid']), key=lambda x:x[1][0]):
        started_frame = perf_counter()
        end = np.searchsorted(obs[:,0],t,side='right')
        history.extend(dict(frame_id=int(a),track_id=int(b),bbox_xywh=box.tolist())
                       for (a,b),box in zip(obs[old:end],boxes[old:end],strict=True))
        teacher.set_videos([spec])
        old = end
        ids = {}
        for i,(_,q,k,view,reference) in entries:
            key,images,prompt,info = clock.prepare_for(teacher,md,v,target,t,k,view,q)
            assert key == prior[i]['key'] and info['clip']['causal_frames'] == prior[i]['causal_frames']
            ids[i] = (q,k,view,reference,images,prompt,info['input']['visual'])
        cost.update(prepare_seconds=perf_counter()-started_frame)
        used = {x[1] for x in ids.values()}
        donors = []
        frame_ledger = Counter()
        began = perf_counter()
        for block in groups([(i,x[1],x[-1]) for i,x in ids.items()]):
            first = ids[block[0]]
            prompts = [ids[i][5] for i in block]
            probs,visual = packed.score(backend,'PACK' if len(block)>1 else 'SINGLE',first[4],prompts)
            sizes = [im.size for im in first[4]]
            errors.extend(abs(answer-ids[i][3]) for i,answer in zip(block,probs,strict=True))
            frame_ledger.update(calls=1,tokens=visual,root_calls=1,root_tokens=visual,
                                original=len(block),original_tokens=visual*len(block),
                                duplicate_credit=len(block)-1,token_credit=visual*(len(block)-1),
                                packed=int(len(block)>1))
            donors.extend((i, visual, sizes) for i in block[1:])
        cost.update(score_seconds=perf_counter()-began)
        held = feedback[:,0]/feedback.sum(1)
        ix = frames[t]
        edits = []
        for i,price,sizes in sorted(donors):
            prepared = perf_counter()
            q,k,view,_,_,_,_ = ids[i]
            kind = typed[ix[obs[ix,1]==k][0]]
            peers = ix[typed[ix]==kind]
            tracks = obs[peers,1].tolist()
            expired = {u for u in tracks if recent.get((q,u),-ttl-1)>t-ttl}
            order,risk = options(tracks,raw[q,peers],base[q,peers],used,expired,held)
            for j in order:
                other = int(tracks[j])
                key,images,prompt,info = clock.prepare_for(teacher,md,v,target,t,other,view,q)
                if [im.size for im in images] != sizes:
                    continue
                ready = perf_counter()
                prob,visual = packed.score(backend,'SINGLE',images,[prompt])
                cost.update(prepare_seconds=ready-prepared,score_seconds=perf_counter()-ready)
                assert visual == price
                role = int(base[q,peers[j]])
                edits.append((role,prob[0]))
                used.add(other)
                recent[q,other] = t
                frame_ledger.update(calls=1,tokens=visual,new_queries=1,new_tokens=visual)
                answers.append(dict(t=t,q=-1,track=other,slot=i,donor=k,roles=[[ROLES[role],float(risk[j])]],
                                    probabilities=[[q,key,prob[0]]],frames=info['clip']['causal_frames'],
                                    image=info['input']['visual'],token_debit=visual))
                break
            else:
                cost.update(prepare_seconds=perf_counter()-prepared)
        for role,probability in edits:
            update(feedback,role,probability)
        assert frame_ledger['calls'] <= len(ids) and frame_ledger['tokens'] <= frame_ledger['original_tokens']
        assert frame_ledger['duplicate_credit'] == len(donors)
        records.append(dict(frame=t,ledger=frame_ledger,prior=held.tolist(),posterior=(feedback[:,0]/feedback.sum(1)).tolist()))
        cost.update(frame_ledger)
    backend.check_versions()
    assert not guard and cost['original'] == p['calls'] and cost['original_tokens'] == p['tokens']
    assert cost['new_queries'] == len(answers) and cost['new_tokens'] <= cost['token_credit']
    folder.mkdir(parents=True, exist_ok=True)
    write(scores,answers)
    ledger = folder/'frames.json'
    write(ledger,records)
    write(mark,dict(plan=proof,scores=sha(scores),ledger=sha(ledger),errors=errors,cost=cost,
                    seconds=perf_counter()-started,peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0,
                    device=os.environ['CUDA_VISIBLE_DEVICES']))
    print('REALLOCATED',d,v,cost['duplicate_credit'],len(answers),flush=True)


def evaluate(pilot):
    sealed = read(OUT/'evidence_seal.json')
    evaluation = clock.official.evaluate(OUT,methods=clock.METHODS,expected_units=N_PILOT if pilot else 148,
                                        comparisons=[(a,'BASE') for a in clock.METHODS])
    with ProcessPoolExecutor(8) as pool:
        quality_rows = list(pool.map(clock.verify_answers,sealed['units'].items()))
    quality = defaultdict(lambda:defaultdict(Counter))
    for d,roles in quality_rows:
        for role,row in roles.items():
            quality[d][role].update(row)
    metrics = evaluation['metrics']['native']
    delta = {d:{arm:m['HOTA']-row['BASE']['HOTA'] for arm,m in row.items()} for d,row in metrics.items()}
    rank_pass = all(delta[d]['HOLD_AT_BASE']>0 for d in ('C2','C5'))
    macro = mean(r['HOLD'] for r in delta.values())
    wins = sum(r['HOLD']>0 for r in delta.values())
    passed = rank_pass and (all(delta[d]['HOLD']>=.3 for d in ('C2','C5')) if pilot else macro>=.5 and wins>=4)
    evidence = read(OUT/'plan.json')
    for f,h in sealed['units'].items():
        path = Path(f)
        assert sha(path) == h and read(path)['ledger'] == sha(path.with_name('frames.json'))
        ledger = read(path.with_name('frames.json'))
        assert ledger[0]['prior'] == [.5,.5]
        assert all(left['posterior'] == right['prior'] for left,right in zip(ledger,ledger[1:]))
    evaluation.update(delta=delta,passing=passed,pilot=pilot,hold_macro_delta=macro,hold_wins=wins,
                      quality=quality,parity=sealed['parity'],cost=sealed['cost'],elapsed=sealed['wall'],
                      source=sha(OUT/'evidence_seal.json'),future_frames=0,GT_open_attempts=0)
    report = NAME+('_PILOT' if pilot else '')
    write(PUBLIC/(report+'.json'),evaluation)
    rows = [[d,*[v[arm]['HOTA'] for arm in ('BASE',*clock.METHODS)],delta[d]['HOLD']] for d,v in metrics.items()]
    cost = [[d,v['original'],v['duplicate_credit'],v.get('new_queries',0),v['original']+v.get('new_queries',0),
             v['calls'],v['original_tokens'],v['tokens'],v['prepare_seconds'],v['score_seconds']]
            for d,v in sealed['cost'].items()]
    label = [[d,a,n['n'],n['positive'],n['high'],n['high_true'],n['low'],n['low_correct']]
             for d,types in quality.items() for a,n in types.items()]
    edits = defaultdict(lambda:np.zeros(4,int))
    for key, unit in evaluation['fixed_match_edits'].items():
        _, d, _ = key.split('/')
        edits[d] += unit['HOLD']
    lines = ['# 重复视觉预算换取新中央凹观察',
             f'覆盖 {len(evidence["units"])} 个方向–视频单元，{evidence["totals"]["queries"]:,} 条表达。'
             f'HOLD 平均变化 {macro:+.6f} HOTA，正向 {wins}/{len(metrics)}。晋级 {"通过" if passed else "未通过"}。',
             table(['方向','BASE',*clock.METHODS,'HOLD − BASE'],rows),
             table(['方向','原问题','重复观察','新物理观察','实际文字答复','教师前向','原视觉 token','实际视觉 token','准备秒','前向秒'],cost),
             table(['方向','提名','候选','GT 正','高置信肯定','真肯定','高置信否定','真否定'],label),
             table(['方向','新增匹配','删去匹配','新增误选','删去误选'],
                   [[d,*changes.tolist()] for d,changes in sorted(edits.items())]),
             f'已加载教师的实测调度壁钟 {sealed["wall"]:.2f} 秒。视觉费用逐帧不超过原账本。'
             '原问题全部重新计算并核对，实际名单原焦点使用原封存证据。生成无 GT 和未来帧，'
             '实际官评在独立进程进行。该计时从已有账本起算，不含原图端到端前端。',
             '修复了共用回放函数对证据时效参数的读取。本次按视频 FPS 使用一秒时效。'
             '旧脚本显式保留此前实际执行的十帧时效，已封存历史指标按原运行口径引用。',
             f'[预登记]({PROTOCOL.name}) · [逐方向指标与预算]({report}.json)']
    (PUBLIC/(report+'.md')).write_text('\n\n'.join(lines)+'\n')
    print('PHYSICAL REALLOCATION',delta,'passed',passed,flush=True)


def diagnose(stage, pilot):
    """Post-hoc capacity of the already acquired, causally available observations."""
    reach.NAME = NAME+('_PILOT' if pilot else '')+'_REACH'
    reach.ROOT, reach.PROTOCOL = OUT/'reach', PROTOCOL
    expected = N_PILOT if pilot else 148
    if stage=='prepare_scope':
        reach.prepare(expected_units=expected)
    elif stage=='oracle_scope':
        reach.oracle()
    else:
        reach.evaluate(title='实际新增中央凹观察的事后容量',
                       observation='实际新增物理观察', expected_units=expected)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','plan','launch','worker','predict','evaluate',
                                     'prepare_scope','oracle_scope','evaluate_scope'))
    cli.add_argument('gpu',nargs='?')
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    if args.stage in ('launch','predict','evaluate','worker') and not args.pilot:
        args.pilot = bool(os.environ.get('FACE_REALLOCATION_PILOT'))
    if args.pilot:
        os.environ['FACE_REALLOCATION_PILOT'] = '1'
        OUT = OUT.with_name(OUT.name+'_pilot')
    clock.NAME,clock.MODULE,clock.OUT,clock.PROTOCOL = NAME,MODULE,OUT,PROTOCOL
    clock.acquire = acquire
    expected = N_PILOT if args.pilot else 148
    if args.stage=='worker':
        clock.worker(args.gpu)
    elif args.stage=='launch':
        clock.launch(expected_units=expected,exact_budget=False)
    elif args.stage=='predict':
        clock.predict(expected_units=expected,use_video_ttl=True)
    elif args.stage=='plan':
        contract()
        plan(args.pilot)
    elif args.stage=='evaluate':
        evaluate(args.pilot)
    elif args.stage.endswith('_scope'):
        diagnose(args.stage,args.pilot)
    else:
        contract()
