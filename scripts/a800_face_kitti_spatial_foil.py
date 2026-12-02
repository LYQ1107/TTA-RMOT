"""Compare camera-side false controls with equally paid repeat and residual queries."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit, logit

from scripts import a800_face_kitti_clause_probe as clause
from scripts import a800_face_kitti_compound_halfspace as geometry
from scripts import a800_face_active_witness_full as official_parent
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_spatial_factor import PATTERN

NAME = 'face_kitti_spatial_foil_20261203'
OUT = clause.OUT.with_name(NAME)
MODULE = 'scripts.a800_face_kitti_spatial_foil'
probe = clause.probe
gaze, read, sha, write = clause.gaze, clause.read, clause.sha, clause.write
PUBLIC = official_parent.pilot.PUBLIC
ASK = ('ORIG', 'REPEAT', 'RESIDUAL', 'FOIL')
MODES = ('ORIGINAL_ONE', 'REPEAT_TWO', 'RESIDUAL_ONE', 'RESIDUAL_TWO', 'PAIRED', 'ROTATED')


def contrast(text, desired):
    old_side = 'left' if desired < 0 else 'right'
    new_side = 'right' if desired < 0 else 'left'
    matches = [m for m in PATTERN.finditer(text) if m['loc']]
    if len(matches) != 1 or matches[0]['loc'].lower() != old_side:
        return None
    start, end = matches[0].span('loc')
    swapped = text[:start]+new_side+text[end:]
    before, after = predicate(text), predicate(swapped)
    other = clause.residual(text)
    if before and other and after == (before-{'position:'+old_side}) | {'position:'+new_side}:
        return swapped, other
    return None


def readout(raw):
    original = np.asarray(raw['ORIG'])
    foil = np.asarray(raw['FOIL'])
    ref = np.clip(original, .001, .999)
    def pair(opp):
        score = expit(logit(ref)-logit(np.clip(opp, .001, .999)))
        return np.where((original < .5) & (opp < .5), original, score)
    return dict(ORIGINAL_ONE=original, REPEAT_TWO=(original+raw['REPEAT'])/2,
                RESIDUAL_ONE=raw['RESIDUAL'], RESIDUAL_TWO=(original+raw['RESIDUAL'])/2,
                PAIRED=pair(foil), ROTATED=pair(np.roll(foil, 1)))


def variant(arm, row, images, prompt):
    if arm in ('ORIG', 'REPEAT'):
        return images, prompt
    text = row['query']['query_text']
    assert prompt.count(text) == 1
    return images, prompt.replace(text, row['foil' if arm=='FOIL' else 'residual'], 1)


def contract():
    assert contrast('white cars on the left', -1)==('white cars on the right', 'white cars')
    assert contrast('cars left of people', -1) is None
    assert contrast('people on the right', -1) is None
    assert contrast('cars on the left or on the right', -1) is None
    p = np.array([.8,.8,.02])
    y = readout(dict(ORIG=p,REPEAT=p,RESIDUAL=p,FOIL=np.array([.9,.1,.001])))
    assert y['PAIRED'][0] < .5 < y['PAIRED'][1] and y['PAIRED'][2]==.02
    images = ('wide', 'fovea')
    row = dict(query=dict(query_text='white cars on the left'),foil='white cars on the right')
    assert variant('FOIL',row,images,'Does it show white cars on the left?') == (
        images,'Does it show white cars on the right?')
    print('PASS one literal side edit, exact residual, same images and paired-readout abstention',flush=True)


def choose(video, md, q, used):
    bank = md['videos'][video]
    obs = np.asarray(bank['observations'])
    types, _ = typed_candidates(bank)
    xywh = np.asarray([r.split(',')[2:6] for r in bank['lines']],dtype=float)
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as im:
        middle = im.width/2
    side = np.where(xywh[:,0]+xywh[:,2] <= middle,-1,np.where(xywh[:,0]>=middle,1,0))
    groups = defaultdict(list)
    for n,(kind,desired,*_) in geometry.clauses([z['query_text'] for z in q]).items():
        query = q[n]
        altered = contrast(query['query_text'],desired)
        if altered is not None and official_parent.route(query) in ('DORSAL_SPATIAL', 'DORSAL_EGO_KINEMATIC'):
            groups[desired,kind].append((query,*altered))
    intervals = np.linspace(0, md['episodes'][0]['frame_count'], 7, dtype=int)
    accepted = set()
    selected = []
    seen = Counter()
    for f,ix in gaze.by_frame(obs).items():
        cell = np.searchsorted(intervals, f, side='right') - 1
        assert 0<=cell<6
        for (s,k),qs in sorted(groups.items()):
            if (s,k,cell) in accepted:
                continue
            hits = ix[(side[ix]==s) & (types[ix]==k)]
            if len(hits)<2:
                continue
            available = [(r,flip,residual) for r,flip,residual in qs if (f,r['query_id']) not in used]
            if not available:
                continue
            r,flip,residual = min(available, key=lambda t:(seen[t[2]],probe.digest(video,f,t[0]['query_id'])))
            selected.append(dict(frame=f,tracks=sorted(map(int,obs[hits,1])),query=r,foil=flip,residual=residual,
                                 side='left' if s<0 else 'right',kind='car' if k==1 else 'pedestrian',
                                 motion=bool({'moving','stationary'} & predicate(r['query_text'])),bin=int(cell)))
            seen[residual]+=1
            accepted.add((s,k,cell))
    assert selected and len({(r['frame'],r['query']['query_id']) for r in selected})==len(selected)
    return selected, {f'{s}/{k}':len(z) for (s,k),z in sorted(groups.items())}


def prepare():
    guard = gaze.generation_guard()
    source=official_parent.OUT/'comparison_plan.json'
    upstream=read(source)
    assert not upstream['GT_open_attempts']
    old_files=(clause.OUT/'plan.json',probe.OUT/'plan.json')
    seen=defaultdict(set)
    for path in old_files:
        for video,ros in read(path)['cases'].items():
            seen[video].update((x['frame'],x['query']['query_id']) for x in ros['lists'])
    parents=defaultdict(dict)
    cases={}
    for job in upstream['rows']:
        c=job['case']
        d,v=c['pair'],c['evaluated_video']
        if d not in ('C2','C5'):
            continue
        parents[v][d]=dict(task=job['formal'],sha256=job['formal_sha'])
        if d != 'C2':
            continue
        q=Path(c['temporal_queries'])
        assert sha(q)==c['temporal_queries_sha256']
        entries=read(q)['queries']
        md=gaze.subset_metadata('KITTI-V2',v)
        assert [r['query_id'] for r in entries]==[r['expression_id'] for r in md['episodes']]
        rows,scope=choose(v,md,entries,seen[v])
        cases[v]=dict(lists=rows,scope=scope,queries_sha=sha(q))
    assert len(cases)==4 and all(set(p)=={'C2','C5'} for p in parents.values()) and not guard
    p=OUT/'plan.json'
    data=dict(cases=cases,parents=parents,source=sha(source),excluded=[sha(k) for k in old_files],
              protocol=sha(PUBLIC/(NAME+'_PROTOCOL.md')),GT_open_attempts=0)
    if p.exists():
        assert read(p)==data
    else:
        write(p,data)
    print({v:(len(a['lists']),sum(len(x['tracks']) for x in a['lists']),a['scope']) for v,a in cases.items()},flush=True)


def worker(video):
    probe.worker(video,output=OUT,arms=ASK,variant=variant)


def launch():
    probe.launch(output=OUT,module=MODULE)
    print('SEALED four official KITTI videos',flush=True)


def scope_capacity(md, video, labels, parents):
    """Offline candidate counts that a perfect eligible ranking could affect."""
    bank=md['videos'][video]
    obs=np.asarray(bank['observations'])
    xywh=np.asarray([r.split(',')[2:6] for r in bank['lines']],dtype=float)
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as im:
        center=im.width/2
    types,_=typed_candidates(bank)
    side=np.where(xywh[:,0]+xywh[:,2]<=center,-1,np.where(xywh[:,0]>=center,1,0))
    commands=[q['query_text'] for q in md['episodes']]
    compatible=np.zeros_like(labels)
    for q,(kind,desired,*_) in geometry.clauses(commands).items():
        if contrast(commands[q],desired):
            compatible[q]=(types==kind) & (side==desired)
    frames=list(gaze.by_frame(obs).values())
    scope={}
    for d,output in parents.items():
        false_missed=labels & ~output
        false_found=~labels & output
        recoverable=0
        for ix in frames:
            old=output[:,ix] & compatible[:,ix]
            y=labels[:,ix] & compatible[:,ix]
            recoverable+=int((np.minimum(old.sum(1),y.sum(1))-(old & y).sum(1)).sum())
        scope[d]=dict(candidate_rows=int(compatible.sum()),queries=int(compatible.any(1).sum()),
            all_misses=int(false_missed.sum()),all_false_positive=int(false_found.sum()),
            compatible_misses=int((false_missed & compatible).sum()),
            compatible_false_positive=int((false_found & compatible).sum()),ideal_same_count_recoverable=recoverable)
    return scope


def report():
    from scripts.a800_face_proxy_risk import truth
    start=perf_counter()
    stamp=OUT/'before_GT.json'
    before=read(stamp)
    plan=OUT/'plan.json'
    p=read(plan)
    assert before['plan']==sha(plan) and not before['GT_open_attempts']
    cases,costs=[],{}
    scope=defaultdict(Counter)
    for v,h in before['pins'].items():
        root=OUT/v
        pin=root/'sealed.json'
        rec=read(pin)
        assert sha(pin)==h and not rec['GT_open_attempts'] and rec['scores_sha']==sha(root/'scores.json')
        assert rec['teacher']['backend_unmodified'] and not rec['teacher']['cache_hits']
        assert rec['teacher']['teacher_weight_sha256']==probe.full.run.raw.visual.EXPECTED_WEIGHT_SHA
        costs[v]=dict(rec['costs'],whole_wall=rec['wall_seconds'])
        md=gaze.subset_metadata('KITTI-V2',v)
        y=truth(md,'KITTI-V2',v)
        obs={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
        queries={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        parents={}
        for d,r in p['parents'][v].items():
            folder=Path(r['task']['folder'])
            assert sha(folder/'predictions_seal.json')==r['sha256']
            parents[d]=gaze.mask_from_seal(folder,md)
        for d,z in scope_capacity(md,v,y,parents).items():
            scope[d].update(z)
        groups=defaultdict(list)
        for r in read(root/'scores.json'):
            assert max(r['causal_frames'])<=r['frame_id']
            actual=r['arms']
            assert len({z['visual'] for z in actual.values()})==len({z['tokens'] for z in actual.values()})==1
            assert actual['ORIG']['prob']==actual['REPEAT']['prob']
            assert actual['ORIG']['prompt_sha256']==actual['REPEAT']['prompt_sha256']
            assert actual['FOIL']['prompt_sha256']!=actual['ORIG']['prompt_sha256']
            groups[r['frame_id'],r['query_id']].append(r)
        for panel in p['cases'][v]['lists']:
            t=panel['frame']
            q=panel['query']['query_id']
            rows=groups[t,q]
            tracks=panel['tracks']
            assert [a['track_id'] for a in rows]==tracks
            ix=[obs[t,k] for k in tracks]
            a=queries[q]
            raw={k:np.array([z['arms'][k]['prob'] for z in rows]) for k in ASK}
            cases.append(dict(video=v,truth=y[a,ix].astype(bool),track_ids=tracks,kind=panel['kind'],
                side=panel['side'],motion=panel['motion'],prob=readout(raw),foil=raw['FOIL'],
                counts={d:int(base[a,ix].sum()) for d,base in parents.items()}))

    def statistics(rows):
        y=np.concatenate([x['truth'] for x in rows])
        m=probe.metrics(rows,arms=MODES)
        for name,z in m.items():
            pp=np.concatenate([x['prob'][name] for x in rows])
            err=(y-pp)**2
            z['balanced_Brier']=(float((err[y].mean()+err[~y].mean())/2)
                                  if y.any() and not y.all() else None)
            z['recall']=z['TP']/y.sum() if y.any() else None
        k={d:sum(x['counts'][d] for x in rows) for d in ('C2','C5')}
        possible={d:sum(min(x['counts'][d],int(x['truth'].sum())) for x in rows) for d in k}
        return dict(m=m,lists=len(rows),n=len(y),true=int(y.sum()),fixed=k,ceiling=possible,
                    foil_yes=int((np.concatenate([x['foil'] for x in rows])>=.5).sum()))

    slices={'ALL':cases}
    for field in ('video','kind','side','motion'):
        for v in sorted({x[field] for x in cases}):
            slices[str(v) if field!='motion' else ('动静' if v else '其他')]=[x for x in cases if x[field]==v]
    stats={k:statistics(z) for k,z in slices.items() if z}
    all_stats=stats['ALL']['m']
    pr=all_stats['PAIRED']
    gate=bool(all(pr['balanced_Brier']<all_stats[c]['balanced_Brier']
                  for c in ('REPEAT_TWO','RESIDUAL_ONE','RESIDUAL_TWO','ROTATED'))
              and pr['recall']>=all_stats['REPEAT_TWO']['recall']-.02
              and all(pr['matches'][d]>all_stats['REPEAT_TWO']['matches'][d] for d in ('C2','C5')))
    dst=PUBLIC/NAME
    write(dst.with_suffix('.json'),dict(seal=sha(stamp),stats=stats,cost=costs,gate=gate,scope_capacity=scope,
                                       GT_open_attempts=0,eval_wall=perf_counter()-start))
    dst.with_suffix('.md').write_text(
        '# KITTI 同像素左右反句校准\n\n'
        f'四视频，{stats["ALL"]["lists"]} 个候选列表和 {stats["ALL"]["n"]} 个真实候选。'
        f'单批各臂像素、视觉 token、框和当帧历史逐项一致。真答复先封存，独立匹配后判定晋级 {gate}。\n\n'
        +table(['切面','列表','候选','GT 正','反句 Yes','C2 固定输出','C2 命中上限','C5 固定输出','C5 命中上限'],
            [[k,z['lists'],z['n'],z['true'],z['foil_yes'],z['fixed']['C2'],z['ceiling']['C2'],
                z['fixed']['C5'],z['ceiling']['C5']] for k,z in stats.items()])+'\n\n'
        +table(['切面','排序','Brier','平衡 Brier','同列表 AUROC','真肯定','误肯定','召回','C2 固定人数','C5 固定人数'],
            [[s,k,*[z[a] for a in ('Brier','balanced_Brier','macro_AUC','TP','FP','recall')],
                z['matches']['C2'],z['matches']['C5']] for s,x in stats.items() for k,z in x['m'].items()])+'\n\n'
        +table(['视频','真实调用','每臂候选','每臂视觉 token','实测累计前向秒','整单元墙钟秒'],
            [[v,k,z['samples'],z['tokens'],z['forward'],u['whole_wall']] for v,u in costs.items()
                for k,z in u.items() if k in ASK])+'\n\n'
        +table(['方向','所有相容行','表达','原漏选','原误选','相容漏选','相容误选','同人数完美换位可恢复'],
            [[d,*[z[k] for k in ('candidate_rows','queries','all_misses','all_false_positive','compatible_misses',
                                 'compatible_false_positive','ideal_same_count_recoverable')]]
             for d,z in scope.items()])+'\n\n'
        '相容范围指四视频所有几何与类别条件成立的保守合取句候选。完美换位计数只诊断作用范围，'
        '每帧逐句锁住原选中的相容候选数量。此计数使用离线 GT，不是 HOTA、在线预测或实际可调用的提示预算。\n\n'
        '全部使用官方 Val，仅检验教师答复与同人数成员选择，正式跟踪和原图端到端时间按各自协议。'
        '实际四臂各自做完整真实前向。所有两问策略在同一原答基础上组合各自第二个答复。\n\n'
        f'[预登记]({NAME}_PROTOCOL.md)\n',encoding='utf-8')
    print('RESULT',stats['ALL'],gate,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','prepare','worker','launch','report'))
    ap.add_argument('video',nargs='?')
    args=ap.parse_args()
    if args.phase=='worker':
        worker(args.video)
    else:
        globals()[args.phase]()
