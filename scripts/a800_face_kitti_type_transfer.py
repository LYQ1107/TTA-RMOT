"""Measure a real same-clock KITTI identity intervention with the frozen visual teacher."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from types import SimpleNamespace

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts.a800_face_generic_locked import Locked
from scripts.a800_face_generic_reassign import (
    EDGE, INPUT, MeteredTeacher, Reader, ReallocatedGaze, admit, atomic_json, configure_worker,
    file_sha, generation_guard, official_part, outputs, prune, read, stream, student_features,
    subset_metadata, verify_predictions,
)
from scripts.a800_face_kitti_tracker_type import ACTIVE, OUT as TYPE_FILTER, TARGET, apply, intent, typed_candidates
from scripts.a800_face_kitti_type_capacity import OUT as CAPACITY
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_scene_tracker_null import generic_metric
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_track_allocation import PAIRS, cohort, live_masks, seal_mask

NAME = 'face_kitti_type_transfer_20261202'
OUT = CAPACITY.parent / NAME
ARMS = ('TYPED_KEEP','TYPED_DROP','TYPED_TRANSFER')
KEYS = ('target','video_id','query_id','query_text','frame_id','track_id','view')


def address(a):
    return tuple(a[k] for k in KEYS)


def replace_at_current_frame(actions, plan, obs, types, query_index):
    row_by_key = {tuple(o): i for i,o in enumerate(obs)}
    alternatives = {(d['query'],d['original']):d['boundary'] for d in plan if d['boundary'] is not None}
    groups = defaultdict(list)
    dropped = set()
    for a in actions:
        f,tr = a['frame_id'], a['track_id']
        q = query_index[a['query_id']]
        pos = row_by_key[f,tr]
        after = alternatives.get((q,pos))
        group = (dict(a),dict(a))
        if after is not None:
            new_f,new_tr = map(int,obs[after])
            assert new_f == f and types[after] != types[pos]
            group[1]['track_id'] = new_tr
            dropped.add((f,q,tr))
        groups[f].append(group)
    assert len(dropped) == len(alternatives)
    for group in groups.values():
        for idx in (0,1):
            assert len({address(x[idx]) for x in group}) == len(group)
    return groups,dropped


class MixedTeacher:
    def __init__(self, teacher, groups, column):
        self.teacher = teacher
        self.groups = groups
        self.column = column
        self.old_replayed = 0

    def ask(self, spec, requests):
        current = self.groups[requests[0]['frame_id']]
        assert [address(a) for a in requests] == [address(g[self.column]) for g in current]
        if any(address(a)!=address(b) for a,b in current):
            return self.teacher.ask(spec,requests)
        self.old_replayed += len(requests)
        return [dict(yes_probability=a['probability'], request_id=a['key'], cache_hit=True,
                     clip={'causal_frames':a['causal_frames']}) for a,_ in current]


def measure_locked_frames(reader, batches, column, bank, video):
    history = []
    positions = defaultdict(list)
    for row, (frame, track) in enumerate(bank['observations']):
        positions[int(frame)].append((row,int(track)))
    spec = dict(target=TARGET,video_id=video,image_root=bank['image_root'],observations=history,
                image_offset=0,extension='.png',delta=1)
    rows = []
    for frame, linked in sorted(positions.items()):
        for row,track in linked:
            xywh = list(map(float,bank['lines'][row].split(',')[2:6]))
            history.append(dict(frame_id=frame,track_id=track,bbox_xywh=xywh))
        if frame not in batches:
            continue
        requests = [{name:pair[column][name] for name in KEYS} for pair in batches[frame]]
        answers = reader.ask(spec,requests)
        for req,a in zip(requests,answers,strict=True):
            rows.append(dict(req,probability=a['yes_probability'],key=a['request_id'],
                        cache_hit=a['cache_hit'],causal_frames=a['clip']['causal_frames']))
    return rows


class LockedType(Locked):
    def __init__(self,*args,drop,**kw):
        super().__init__(*args,arm='KEEP',**kw)
        self.drop = drop

    def local_evidence(self,frame,tracks,q,k,y):
        if self.drop:
            keep = np.array([i for i,(a,b) in enumerate(zip(q,k,strict=True))
                             if (frame,int(a),int(tracks[b])) not in self.drop],dtype=int)
            prune(self,keep,q[keep],k[keep])
            self.pending = [self.pending[i] for i in keep]
            q,k,y = q[keep],k[keep],y[keep]
        return ReallocatedGaze.local_evidence(self,frame,tracks,q,k,y)


def contract():
    obs = np.array([[1,1],[1,2],[2,1],[2,2]])
    types = np.array([1,2,1,2])
    base = dict(target=TARGET,video_id='example',query_id='q',query_text='dark person',view='CROP')
    a = [dict(base,frame_id=1,track_id=1),dict(base,frame_id=2,track_id=1)]
    plan = [dict(query=0,original=0,boundary=1)]
    groups,drop = replace_at_current_frame(a,plan,obs,types,{'q':0})
    assert groups[1][0][1]['track_id'] == 2 and groups[2][0][1] == a[1]
    assert drop == {(1,0,1)}
    print('typed transfer contract: addressed frame, same query and unique comparison batch',flush=True)


def unit(c,teacher):
    guard = generation_guard()
    start = perf_counter()
    d,v = c['pair'],c['evaluated_video']
    root = OUT/d/v
    final = root/'sealed.json'
    if final.exists():
        z = read(final)
        assert not z['gt'] and all(file_sha(root/f) == h for f,h in z['files'].items())
        for t in z['tasks']:
            verify_predictions(Path(t['folder']))
        return str(root),file_sha(final)
    root.mkdir(parents=True,exist_ok=True)
    student_features(c)
    md = subset_metadata(TARGET,v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    types, type_receipt = typed_candidates(bank)
    p = Path(c['temporal_queries'])
    assert file_sha(p)==c['temporal_queries_sha256']
    texts = [r['query_text'] for r in read(p)['queries']]
    ids = [r['expression_id'] for r in md['episodes']]
    intent_tags = [intent(t) for t in texts]
    path = EDGE/'RSI'/d/v/'actions.json'
    old = read(path)
    source = CAPACITY/d/v/'sealed.json'
    assert file_sha(source) == read(CAPACITY/'before_GT.json')['outputs'][str(source)]
    registered = read(source)
    assert registered['gt']==0 and registered['actions'] == file_sha(path)
    batches,drop = replace_at_current_frame(old,registered['data'],obs,types,{s:i for i,s in enumerate(ids)})
    alt = [g[1] for a in batches.values() for g in a]
    assert len(alt)==len(old)
    with Image.open(Path(bank['image_root'])/f'{obs[:,0].min():06d}.png') as first:
        bank['width']=first.width

    def typed_output(learned, calls, cut=None):
        roster=outputs(c,learned,SimpleNamespace(calls=calls),md,limit=cut)
        active=np.ones(len(obs),bool) if cut is None else obs[:,0]<=cut
        local=obs[active]
        columns={}
        for tr in np.unique(local[:,1]):
            ix=np.flatnonzero(local[:,1]==tr)
            columns[tr]=ix[np.argsort(local[ix,0])]
        _,cover=live_masks(roster['STRICT'],local,calls,columns)
        return apply(roster['HOLD'],cover,types[active],intent_tags)['TYPE_GENERIC']

    historical=TYPE_FILTER/'outputs'/d/v/'TYPE_GENERIC'
    masksrc=mask_from_seal(historical,md)
    historical_calls=defaultdict(list)
    query_lookup={q:i for i,q in enumerate(ids)}
    for a in old:
        historical_calls[query_lookup[a['query_id']],a['track_id']].append((a['frame_id'],a['probability']))
    original=mask_from_seal(EDGE/'RSI'/d/v/'LEARNED',md)
    np.testing.assert_array_equal(typed_output(original,historical_calls),masksrc)
    files = []
    results = {}
    measured = {}
    for m,col,schedule in ((ARMS[0],0,old),(ARMS[2],1,alt)):
        dstdir = root/m
        dstdir.mkdir(exist_ok=True)
        umpire = MixedTeacher(teacher,batches,col)
        saved = root/(m+'_answers.json')
        receipt = root/(m+'_cost.json')
        batches_file = root/(m+'_batches.json')
        if receipt.exists():
            z = read(receipt)
            if 'batches_sha' not in z:
                assert z['logical'] == z['replayed'] and not read(batches_file)
                z.update(calls=0,tokens=0,forward=0,batches=0,peak=0,teacher_wall=0,batches_sha=file_sha(batches_file))
                atomic_json(receipt,z)
            assert file_sha(saved) == z['answers_sha'] and file_sha(batches_file) == z['batches_sha']
            answers = read(saved)
        else:
            # The first attempt could close a measured batch before writing its cost receipt.
            if saved.exists() and batches_file.exists():
                interrupted=root/'first_cost_receipt_failure'
                interrupted.mkdir(exist_ok=True)
                for path in (saved,batches_file):
                    previous=interrupted/path.name
                    assert not previous.exists()
                    path.rename(previous)
            teacher.start()
            t0 = perf_counter()
            answers = measure_locked_frames(umpire,batches,col,bank,v)
            assert [address(a) for a in answers] == [address(a) for a in schedule]
            assert all(max(a['causal_frames'])<=a['frame_id'] for a in answers) and not guard
            atomic_json(saved, answers)
            atomic_json(batches_file,teacher.batches)
            z = {k:teacher.usage[k] for k in ('calls','tokens','forward','batches','peak')}
            z.update(logical=len(answers),replayed=umpire.old_replayed,teacher_wall=teacher.usage['wall'],
                     answers_sha=file_sha(saved),batches_sha=file_sha(batches_file),wall=perf_counter()-t0)
            atomic_json(receipt,z)
        files.extend((saved,receipt,batches_file))
        results[m] = answers
        measured[m] = z
    assert measured[ARMS[0]]['calls'] == measured[ARMS[2]]['calls']
    assert measured[ARMS[0]]['tokens'] == measured[ARMS[2]]['tokens']

    def decode(m,schedule,cut=None):
        holders = []
        def make(*args):
            kw = dict(reader=Reader(c),dest=root,video=v)
            g=LockedType(*args,answers=schedule,ids=ids,drop=drop if m==ARMS[1] else set(),**kw)
            holders.append(g)
            return g
        more = {}
        stream(c,None,root,journal=schedule,cutoff=cut,ranker_class=make,external_budget=False,
               feature_root=INPUT/'student'/d,extra_readouts=more)
        return typed_output(more['LEARNED']>0,holders[-1].calls,cut)

    tasks=[]
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    if drop:
        cut=min(cut,min(f for f,q,tr in drop)+8)
    for m in ARMS:
        schedule=results[ARMS[0] if m==ARMS[1] else m]
        if drop:
            prediction=decode(m,schedule)
            np.testing.assert_array_equal(prediction[:,obs[:,0]<=cut],decode(m,schedule,cut=cut))
        else:
            assert [a['probability'] for a in schedule] == [a['probability'] for a in old]
            prediction=masksrc
        dest=root/m
        seal_mask(dest,md,prediction.ravel(),target=TARGET,model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=d,video=v,method=m,folder=str(dest)))
    compare=[abs(a['probability']-b['probability']) for a,b in zip(results[ARMS[0]],results[ARMS[2]],strict=True)
             if not a['cache_hit'] and a['key']==b['key']]
    assert not guard
    atomic_json(final,dict(gt=0,files={f.name:file_sha(f) for f in files},tasks=tasks,swapped=len(drop),cost=measured,
                original_sha=file_sha(path),capacity=file_sha(source),types=type_receipt,
                wall=perf_counter()-start,
                same_keys=len(compare), same_key_nonzero=sum(x!=0 for x in compare),
                same_key_max_delta=max(compare,default=0),
                seals={x['method']:file_sha(Path(x['folder'])/'predictions_seal.json') for x in tasks}))
    print(d,v,len(drop),measured[ARMS[0]]['calls'],round(perf_counter()-start,1),flush=True)
    return str(root),file_sha(final)


def worker(i):
    import torch

    configure_worker()
    torch.cuda.set_per_process_memory_fraction(.16)
    teacher=MeteredTeacher(OUT/f'teacher_{i}.sqlite')
    checked=dict(unit(c,teacher) for c in read(OUT/'plan.json')['shards'][i])
    frozen=teacher.client.backend.seal_frozen() if teacher.client else None
    if teacher.client:
        assert frozen['frozen_parameters_unchanged']
        teacher.client.close()
    atomic_json(OUT/f'worker_{i}.json',dict(units=checked,teacher=frozen))


def launch():
    contract()
    guard=generation_guard()
    entries=[c for c in cohort('full') if c['pair'] in ACTIVE]
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/'plan.json'
    if not plan.exists():
        cards,snapshot=admit()
        assert cards and len(entries)==8
        shards=[[] for _ in cards]
        work=np.zeros(len(cards))
        for c in sorted(entries,key=lambda c:-c['logical_budget']):
            i=int(work.argmin())
            shards[i].append(c)
            work[i]+=c['logical_budget']
        atomic_json(plan,dict(gpus=cards,shards=shards,admission=snapshot))
    x=read(plan)
    slots=[i for i,s in enumerate(x['shards']) if s]

    def start(i):
        if (OUT/f'worker_{i}.json').exists():
            return
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_kitti_type_transfer','worker','--slot',str(i)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=x['gpus'][i]),stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(len(slots)) as pool:
        list(pool.map(start,slots))
    units={p:h for i in slots for p,h in read(OUT/f'worker_{i}.json')['units'].items()}
    assert not guard and len(units)==8
    tasks=[]
    totals=Counter()
    for name,h in units.items():
        p=Path(name)
        assert file_sha(p/'sealed.json')==h
        s=read(p/'sealed.json')
        assert not s['gt']
        for t in s['tasks']:
            assert file_sha(Path(t['folder'])/'predictions_seal.json')==s['seals'][t['method']]
        totals[p.parent.name]+=s['swapped']
        tasks.extend(s['tasks'])
    assert totals=={'C2':359,'C5':266}
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=units,tasks=tasks,swaps=totals))
    print(len(units),len(tasks),flush=True)


def report():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    g=read(p)
    assert not g['gt'] and file_sha(p)==read(OUT/'official.json')['seal']
    data,overall,slices,costs=[],[],[],[]
    for d in ACTIVE:
        cases={c['evaluated_video']:c for c in cohort('full') if c['pair']==d}
        data.append(dict(direction=d,metrics={},cost={}))
        pack=data[-1]
        for m in ARMS:
            units=[Path(f) for f,h in g['units'].items() if Path(f).parent.name==d]
            tasks=[]
            pred_categories=defaultdict(list)
            n=Counter()
            for root in units:
                assert file_sha(root/'sealed.json')==g['units'][str(root)]
                s=read(root/'sealed.json')
                task=next(t for t in s['tasks'] if t['method']==m)
                tasks.append(task)
                meta=read(Path(cases[root.name]['temporal_queries']))['queries']
                for q,a in zip(meta,parse_v4_query_semantics([q['query_text'] for q in meta]),strict=True):
                    cls,_=intent(q['query_text'])
                    for yes,label in ((cls==1,'车'),(cls==2,'行人'),(a['side']!=0,'明确方位'),
                                      (a['mot']!=0 or a['hdir']!=0,'明确动静/朝向')):
                        if yes:
                            pred_categories[label].append((root.name,q['query_id']))
                src=ARMS[0] if m==ARMS[1] else m
                n.update({k:s['cost'][src][k] for k in ('logical','replayed','calls','tokens','forward','wall')})
                n.update(swapped=s['swapped'] if m==ARMS[2] else 0)
            score=metrics(tasks)
            pack['metrics'][m]=score
            pack['cost'][m]={k:n[k] for k in ('logical','replayed','calls','tokens','forward','wall','swapped')}
            overall.append([d,m,*[score[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            costs.append([d,m,*pack['cost'][m].values()])
            for label,sequences in pred_categories.items():
                r=defaultdict(set)
                for video,q in sequences:
                    r[video].add(q)
                subset=generic_metric([(task,r[task['video']]) for task in tasks])
                slices.append([d,m,label,len(sequences),subset])
    failure=any(x['metrics'][ARMS[2]]['HOTA']<=max(x['metrics'][m]['HOTA'] for m in ARMS[:2]) for x in data)
    drift=defaultdict(Counter)
    answers=defaultdict(Counter)
    for filename in g['units']:
        f=Path(filename)
        receipt=read(f/'sealed.json')
        d=f.parent.name
        drift[d].update(shared_keys=receipt['same_keys'],changed=receipt['same_key_nonzero'])
        drift[d]['max_delta']=max(drift[d]['max_delta'],receipt['same_key_max_delta'])
        md=subset_metadata(TARGET,f.name)
        y=truth(md,TARGET,f.name)
        rows={tuple(a):i for i,a in enumerate(md['videos'][f.name]['observations'])}
        queries={x['expression_id']:i for i,x in enumerate(md['episodes'])}
        j1=ARMS[0]+'_answers.json'
        j2=ARMS[2]+'_answers.json'
        assert all(file_sha(f/name)==receipt['files'][name] for name in (j1,j2))
        for before,after in zip(read(f/j1),read(f/j2),strict=True):
            if before['track_id']==after['track_id']:
                continue
            for name,a in (('old',before),('new',after)):
                label=bool(y[queries[a['query_id']],rows[a['frame_id'],a['track_id']]])
                yes=a['probability']>.5
                answers[d,name].update(total=1,positive=int(label),yes=int(yes),
                                     true_yes=int(yes and label),false_yes=int(yes and not label))
    incomplete={}
    for name in g['units']:
        root=Path(name)/'first_cost_receipt_failure'
        for f in root.glob('*_batches.json'):
            incomplete[str(f)]=sum(len(item['keys']) for item in read(f))
    teacher_rows=[[d,name,*[x[k] for k in ('total','positive','yes','true_yes','false_yes')]]
                 for (d,name),x in sorted(answers.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(values=data,slices=slices,drift=drift,passed=not failure,gt=0,
                                         seal=file_sha(p),initial_incomplete_calls=incomplete,teacher_rows=teacher_rows))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# KITTI 原时钟下同类候选真实换问',
        '两个方向各为 KITTI 的四个完整视频。625 个替换槽保留同一表达及时间，保持实际视觉成本。'
        '无替换的批沿用封存答案，替换发生时把两份整批都重新实测。同一个视频的两个采购臂在同卡完成。'
        'DROP 使用 KEEP 的实测，屏蔽原地址的答案，附带成本列为继承账面成本。',
        f'两个方向同时优于 KEEP 与 DROP 的门槛{"未达" if failure else "达到"}。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW'],overall),
        table(['方向','方法','文本切面','表达','HOTA'],slices),
        table(['方向','方法','逻辑槽','复用槽','实际新购','新购 token','前向秒','购答流秒','换问'],costs),
        table(['方向','同 key 配对','概率有变化','最大绝对变化'],
              [[d,x['shared_keys'],x['changed'],x['max_delta']] for d,x in drift.items()]),
        table(['方向','候选位置','换问槽','有真实匹配','教师答是','答对是','错误答是'],teacher_rows),
        f'首次运行的成本收据发生字段冲突和零调用键缺失。保留 {sum(incomplete.values()):,} 条无完整成本收据的首次真实调用，'
        '随后只重试没有合格收据的臂。表中的新购量为可比的正式重测，首次开销另记。'
        '购答流时间不含后续 CPU 预测拟合。恢复时独立读取首张图像的尺寸以恢复原空间读出。'
        '第一次恢复曾核对每个录像最后一张 PNG 的图像头尺寸，未读取未来图像像素或将最后尺寸输入模型。'
        '后续取消了这个多余的图像头检查。严格生成输入始终只使用本帧和历史像素。'
        'GT 只在全部新输出封存后进入独立的官方评测。实验使用原调度的实际问题，故后续旧地址可依赖旧回复。'
        '该条件对照核验观测身份影响，结果是四视频开发集点估计。',
        '[预注册](face_render_and_type_protocol_20261202.md)',
    ))+'\n')
    print(overall,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('launch','worker','contract','official','report'))
    p.add_argument('--slot',type=int)
    a=p.parse_args()
    if a.mode=='worker':
        worker(a.slot)
    elif a.mode=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[a.mode]()
