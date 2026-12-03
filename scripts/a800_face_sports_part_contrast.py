"""Query-conditioned garment panels with opposite shorts as the comparison."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os

import numpy as np
from PIL import Image, ImageOps

from scripts import a800_face_sports_clear_fovea as pilot
from scripts import a800_face_sports_garment_graph as previous

NAME = 'face_sports_part_contrast_20261203'
OUT = pilot.OUT.with_name(NAME)
gaze, sha, read, write = pilot.gaze, pilot.sha, pilot.read, pilot.write
ARMS = ('WHOLE','PARTS','SWAPPED')
DIRECTIONS = pilot.DIRECTIONS


def nominate(hist, ix, scores, selected, colors):
    """Bind the same torso condition to two different lower-region observations."""
    top, bottom = colors
    usable = (hist[:, :2, 10] >= 32).all(1)
    normalized = (hist[:, :2, :9]+.5)/(hist[:, :2, 10:11]+4.5)
    u, l = normalized[:, 0, top], normalized[:, 1, bottom]
    r = np.sqrt(normalized[:, 0])
    a = np.flatnonzero(usable & (u >= .12) & (l >= .24))
    b = np.flatnonzero(usable & (u >= .12) & (l <= .14))
    pool = []
    for i in a:
        for j in b:
            distance = float(np.square(r[i]-r[j]).sum()/2)
            if distance <= .12:
                pool.append((bool(selected[i]==selected[j]), -float(l[i]-l[j]),
                             abs(float(scores[i]-scores[j])), int(ix[i]), int(ix[j]), distance))
    return min(pool) if pool else None


def color_slots(rules):
    found = {}
    for q,(clauses,_) in rules.items():
        if len(clauses)==2:
            a, b = clauses
            for (x,u),(y,v) in ((a,b),(b,a)):
                if u == (1,) and 0 in v and x != y:
                    found[q] = y,x
    return found


def plan_unit(job, excluded):
    guard = gaze.generation_guard()
    case = job['case']
    d,v = (case[k] for k in ('pair','evaluated_video'))
    md = gaze.subset_metadata(previous.TARGET,v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']],float)
    frames = gaze.by_frame(obs)
    units = md['episodes']
    allowed = color_slots(previous.rules([r['query_text'] for r in units]))
    if not allowed:
        assert not guard
        return f'{d}/{v}',[],{}
    keys = Path(case['temporal_queries'])
    assert sha(keys) == case['temporal_queries_sha256']
    queries = read(keys)['queries']
    assert [q['query_id'] for q in queries] == [q['expression_id'] for q in units]
    pool=defaultdict(list)
    for q in allowed:
        pool[queries[q]['view']].append(q)
    book=Path(job['book'])
    base=Path(job['formal']['folder'])
    assert sha(book)==job['inputs'][str(book)] and sha(base/'predictions_seal.json')==job['formal_sha']
    observed = gaze.mask_from_seal(base,md)
    budget=Counter((r['frame_id'],r['view']) for r in read(book))
    margin=gaze.margin_bank(previous.TARGET,gaze.PAIRS[d][0])
    ordered=[q for q in gaze.metadata(previous.TARGET)['episodes'] if q['video_id']==v]
    assert [q['expression_id'] for q in ordered]==[q['expression_id'] for q in units]
    rank=np.stack([margin[q['start']:q['stop']] for q in ordered])
    rgb=pilot.paths(bank['image_root'],previous.TARGET)
    opportunities=Counter()
    choices=[]
    for (f,view), n in sorted(budget.items()):
        if n<2 or not pool[view] or f in excluded:
            continue
        opportunities['paid_view_frames']+=1
        ix = frames[f]
        hist=pilot.observe(np.asarray(rgb(f)),boxes[ix])
        last={int(obs[j,1]):j for j in frames.get(f-1,[])}
        takers=[]
        for q in pool[view]:
            former=np.array([observed[q,last[int(obs[j,1])]] if int(obs[j,1]) in last else False for j in ix])
            picked=nominate(hist,ix,rank[q,ix],former,allowed[q])
            if picked is not None:
                takers.append((*picked,q))
        if not takers:
            continue
        same, delta, gap, a,b,dist,q = min(takers)
        ij=[a,b]
        options=[int(obs[j,1]) for j in ij]
        roster=[bool(observed[q,last[tr]]) if tr in last else False for tr in options]
        assert (roster[0]==roster[1]) == same
        choices.append(dict(frame=f,view=view,query=units[q]['expression_id'],text=units[q]['query_text'],
                            tracks=options,box_indices=ij,old_pair=roster,distance=dist,delta=-delta,
                            margin_gap=gap))
    assert not guard
    return f'{d}/{v}',choices,dict(upstream=sha(book),base=job['formal_sha'],**opportunities)


def prepare():
    guard=gaze.generation_guard()
    manifest,jobs=previous.source()
    excluded = read(pilot.OUT/'plan.json')
    assert not excluded['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        results=list(pool.map(plan_unit,jobs,
                    [{r['frame'] for r in excluded['units'].get(f'{j["case"]["pair"]}/{j["case"]["evaluated_video"]}',[])}
                     for j in jobs]))
    available=defaultdict(dict)
    audit={}
    for unit, rows, proof in results:
        d,v=unit.split('/')
        if rows:
            rows.sort(key=lambda r:(sum(r['old_pair'])!=1,-r['delta'],r['margin_gap'],r['frame']))
            available[d][v]=rows
        audit[unit]=dict(proof,candidates=len(rows))
    outputs={}
    for d in DIRECTIONS:
        count=0
        seen=defaultdict(set)
        vids=sorted({pilot.recording(v) for v in available[d]})
        while count<48:
            old=count
            for k in vids:
                allowed=[(v,a) for v,rows in available[d].items() if pilot.recording(v)==k
                         for a in rows if a['frame'] not in seen[v]]
                if not allowed:
                    continue
                v,row=min(allowed,key=lambda r:(sum(r[1]['old_pair'])!=1,-r[1]['delta'],r[1]['margin_gap'],r[0]))
                outputs.setdefault(f'{d}/{v}',[]).append(row)
                seen[v].add(row['frame'])
                count+=1
                if count==48:
                    break
            if count==old:
                break
        assert count
    assert not guard
    for rows in outputs.values():
        rows.sort(key=lambda q:q['frame'])
    write(OUT/'plan.json',dict(units=outputs,audit=audit,current_probe=sha(pilot.OUT/'plan.json'),
                               source=sha(manifest),GT_open_attempts=0))
    print('SEALED addresses', {d:sum(len(a) for k,a in outputs.items() if k.startswith(d+'/'))
                               for d in DIRECTIONS},flush=True)


def split_panel(image,box,order):
    left,top,w,h=box
    def region(low,high):
        rect=(max(0,round(left+.15*w)),max(0,round(top+low*h)),
              min(image.width,round(left+.85*w)),min(image.height,round(top+high*h)))
        assert rect[2]>rect[0] and rect[3]>rect[1]
        return image.crop(rect)
    parts=[region(.14,.52),region(.52,.90)]
    out=Image.new('RGB',(320,320),(20,20,20))
    for i,j in enumerate(order):
        src=ImageOps.contain(parts[j],(316,154),Image.Resampling.LANCZOS)
        out.paste(src,((320-src.width)//2,160*i+(160-src.height)//2))
    return out


def contracts():
    a=np.zeros((3,4,11),float)
    a[:,:,10]=81
    a[:,0,1]=81
    a[0,1,2]=81
    a[1:,1,3]=81
    chosen=nominate(a,[0,1,2],np.array([1.,2.,1.]),[True,False,False],(1,2))
    assert chosen[3:5]==(0,2)
    scope=previous.rules(['player in blue clothes and white shorts','player in blue','player in white and blue'])
    assert set(color_slots(scope))=={0}
    img=Image.new('RGB',(80,80),(200,0,0))
    img.paste(Image.new('RGB',(80,40),(0,200,0)),(0,40))
    forward=np.asarray(split_panel(img,[5,3,70,74],[0,1]))
    reverse=np.asarray(split_panel(img,[5,3,70,74],[1,0]))
    np.testing.assert_array_equal(forward[:160],reverse[160:])
    np.testing.assert_array_equal(forward[160:],reverse[:160])
    print('PASS fixed torso, contrasting shorts, exact panel swap',flush=True)


def collect(key, rows, plan_hash, model, output=OUT):
    from flex_uda.teacher.peripheral_foveal_views import (
        EXPECTED_WEIGHT_SHA, _draw_foveal_crop, _draw_peripheral_frame,
    )
    from flex_uda.teacher.decompose_inputs import images_sha

    guard=gaze.generation_guard()
    d,v=key.split('/')
    root=output/'answers'/d/v
    score=root/'scores.json'
    seal=root/'sealed.json'
    if seal.is_file():
        z=read(seal)
        assert sha(score)==z['scores'] and z['plan']==plan_hash
        return str(seal),sha(seal)
    bank=gaze.subset_metadata(previous.TARGET,v)['videos'][v]
    observations=np.asarray(bank['observations'])
    positions={tuple(map(int,r)):i for i,r in enumerate(observations)}
    bboxes=[tuple(map(float,r.split(',')[2:6])) for r in bank['lines']]
    files=pilot.paths(bank['image_root'],previous.TARGET)
    outputs=[]
    cost={a:Counter() for a in ARMS}
    for n,q in enumerate(rows):
        t=q['frame']
        rgb=files(t)
        image=[]
        for track,i in zip(q['tracks'],q['box_indices'],strict=True):
            assert tuple(observations[i])==(t,track)
            history=[]
            for f in range(t,max(-1,t-16),-2):
                if (f,track) not in positions:
                    break
                history.append(SimpleNamespace(bbox_xyxy=pilot.xyxy(bboxes[positions[f,track]])))
            visual,_=_draw_peripheral_frame(rgb,history[0],history_pts=history[::-1],draw_trail=True)
            b=bboxes[i]
            image.append(dict(peri=visual,WHOLE=_draw_foveal_crop(rgb,history[0],model.upstream),
                              PARTS=split_panel(rgb,b,[0,1]),SWAPPED=split_panel(rgb,b,[1,0])))
        answers={}
        token_reference=None
        for arm in (*ARMS[n%3:],*ARMS[:n%3]):
            clock=perf_counter()
            rendered=[[r['peri'],r[arm]] for r in image]
            out=model.forward(rendered,[pilot.PROMPT.format(query=q['text'])]*2)
            assert len(out)==2 and all(r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for r in out)
            assert all(r['batch_size']==2 and r['images']==2 for r in out)
            tokens=[r['visual_tokens'] for r in out]
            assert token_reference is None or tokens==token_reference
            token_reference=tokens
            stats=cost[arm]
            stats.update(samples=2,tokens=sum(tokens),forward=out[0]['batch_forward_seconds'],
                         wall=perf_counter()-clock)
            stats['peak']=max(stats['peak'],int(out[0]['allocated_peak_bytes']))
            answers[arm]=[dict(r,visual_sha=images_sha(img)) for r,img in zip(out,rendered,strict=True)]
        outputs.append(dict(q,arms=answers,times={a:[t,t] for a in ARMS},shots={},
                            peripheral_sha=[images_sha([r['peri']]) for r in image]))
    assert not guard
    write(score,outputs)
    write(seal,dict(plan=plan_hash,scores=sha(score),costs=cost,records=len(outputs),GT_open_attempts=0,
                    cache_hits=0,device=os.environ['CUDA_VISIBLE_DEVICES']))
    print(key,len(outputs),flush=True)
    return str(seal),sha(seal)


def worker(index, root=OUT):
    guard=gaze.generation_guard()
    pilot.configure_worker()
    plan_path=root/'plan.json'
    plan=read(plan_path)
    admission=read(root/'admission.json')
    assert not plan['GT_open_attempts'] and sha(plan_path)==admission['plan']
    output=root/f'worker_{index}'
    output.mkdir(parents=True,exist_ok=True)
    runner=pilot.PeripheralFovealTeacher(pilot.ROOT,[],output/'unused.sqlite',pf_mode='FACE_V6')
    units=dict(collect(k,plan['units'][k],sha(plan_path),runner.backend,root) for k in admission['groups'][index])
    frozen=runner.backend.seal_frozen()
    runner.close()
    assert not guard and frozen['frozen_parameters_unchanged']
    write(output/'receipt.json',dict(units=units,weights=frozen,GT_open_attempts=0))


def report(output=OUT, name=NAME, *, followup=False):
    before=output/'before_GT.json'
    master=read(before)
    p=output/'plan.json'
    admission=output/'admission.json'
    assert not master['GT_open_attempts'] and master['plan']==sha(p) and master['admission']==sha(admission)
    assert all(sha(Path(f))==h for f,h in master['workers'].items())
    with ProcessPoolExecutor(6) as pool:
        parts=list(pool.map(pilot.report_unit,[(a,b,sha(p),ARMS) for a,b in master['units'].items()]))
    rows,costs,detail=[],[],{}
    for d in DIRECTIONS:
        data=[r for dd,_,entry,_ in parts if dd==d for r in entry]
        n=len(data)
        y=np.asarray([r['truth'] for r in data],bool)
        mixed=[x for x in data if x['mixed']]
        contest=[x for x in data if sum(x['old_pair'])==1]
        for r in mixed:
            r['rank']['CURRENT']=r['rank']['WHOLE']
        scores={}
        for arm in ARMS:
            prob=np.array([x['prob'][arm] for x in data])
            agree=prob>.5
            tp=int((agree&y).sum())
            fp=int((agree&~y).sum())
            ci=pilot.paired_ci(data,arm)
            z=dict(correct=sum(x['rank'][arm] for x in mixed),fixed=sum(x['one'][arm] for x in contest),
                   brier=float(np.square(prob-y).mean()),recall=float(tp/max(y.sum(),1)),tp=tp,fp=fp,interval=ci)
            rows.append([d,arm,n,len(mixed),z['correct'],len(contest),z['fixed'],tp,fp,z['brier'],str(ci['bounds'])])
            receipt=Counter()
            for dd,_,_,w in parts:
                if dd==d:
                    receipt.update({k:w[arm][k] for k in ('samples','tokens','forward','wall')})
            assert receipt['samples']==2*n
            costs.append([d,arm,*[receipt[k] for k in ('samples','tokens','forward','wall')]])
            scores[arm]=z
        final,base,swap=(scores[a] for a in ('PARTS','WHOLE','SWAPPED'))
        bound=final['interval']['bounds']
        passes=bool(final['correct']-base['correct']>=3 and bound and bound[0]>0 and
                    final['correct']>swap['correct'] and final['recall']>=base['recall']-.02)
        detail[d]=dict(pairs=n,mixed=len(mixed),scores=scores,passed=passes,entries=data)
    result=pilot.PUBLIC/name
    write(result.with_suffix('.json'),dict(directions=detail,cost=costs,source=sha(p),
          sealed=sha(before),GT_open_attempts=0,promoted=all(d['passed'] for d in detail.values())))
    intro = ('使用事前封存的上一帧名单分歧提名。候选对不限制上装同色。'
             '实际选择使用冻结学生分数，选择记录在读取决策标签前封存。'
             '这是根据首轮覆盖不足登记的 DEV 续试，原全量结果独立保留。') if followup else (
             '只从原 F25 可付费时钟提名。两方向候选上装颜色相似，下装对查询形成相反证据。')
    heading = '# SportsMOT 原名单分歧配对的服装部位复核' if followup else '# SportsMOT 相同上装与不同下装的当前帧对照'
    result.with_suffix('.md').write_text('\n\n'.join((
        heading,
        intro + '三臂使用同一帧、同一物理 ID、同文本、同周边视野和同视觉 token。'
        '冻结前向、答案与物理图像先封存，GT 打开数为 0。',
        pilot.table(['方向','读出','候选对','一真一假','排序命中','一入一出','固定一人命中','TP','FP',
                     'Brier','相对整人配对区间'],rows),
        pilot.table(['方向','读出','真实编码数','视觉 token','前向秒','渲染和前向秒'],costs),
        f'{len(read(admission)["devices"])} 张 A800 并行墙钟 {master["wall"]:.3f} 秒。'
        f'两方向同时晋级为 {all(d["passed"] for d in detail.values())}。'
        '本轮没有产生新的全视频跟踪预测。配对区间按原录像聚类，2,000 次，种子 0。',
        f'[登记]({name}_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print({d:(z['pairs'],z['mixed'],{a:x['correct'] for a,x in z['scores'].items()}) for d,z in detail.items()},
          flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','launch','worker','report'))
    cli.add_argument('--index',type=int)
    args=cli.parse_args()
    if args.phase=='worker':
        worker(args.index)
    elif args.phase=='launch':
        contracts()
        pilot.launch(OUT,__spec__.name)
    elif args.phase=='prepare':
        contracts()
        prepare()
    else:
        report()
