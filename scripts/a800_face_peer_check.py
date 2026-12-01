"""Buy one independent identity observation before adopting a cross-person proposal."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.a800_face_query_allocation import EDGE,INPUT,PAIRS,read,file_sha,atomic_json,generation_guard,subset_metadata,admit,Teacher,configure_worker
from scripts.a800_face_peer_memory import panel,EVIDENCE,PROB,mask_from_seal
from scripts.a800_face_boundary_witness import EXPECTED_WEIGHT_SHA
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table

OUT = INPUT.parent/'face_peer_check_20261201'


def prepare(c):
    p,v,tgt = c['pair'],c['evaluated_video'],c['target']
    d = OUT/p/v
    d.mkdir(parents=True,exist_ok=True)
    md = subset_metadata(tgt,v)
    src = EDGE/'RSI'/p/v
    base = mask_from_seal(src/'LEARNED',md)
    original = read(src/'actions.json')
    assert file_sha(src/'actions.json')==read(src/'sealed.json')['files']['actions.json']
    old = {t:[(r['query_id'],r['track_id']) for r in rs] for t,rs in groupby(original,key=lambda r:r['frame_id'])}
    obs = np.array(md['videos'][v]['observations'])
    loc = {tuple(cell):j for j,cell in enumerate(obs)}
    ev = EVIDENCE/p/v
    assert file_sha(ev/'predictions.npz')==read(ev/'sealed.json')['sha']
    with np.load(ev/'predictions.npz') as data:
        keys,flags,probs = (data[k] for k in ('keys','flags','scores'))
    seen = set()
    trials = []
    for t,rows in groupby(range(len(keys)),key=lambda j:keys[j,1]):
        candidates = []
        for i in rows:
            q,frame,ix,tr = map(int,keys[i])
            asked,_,n,_ = flags[i]
            prev = loc.get((t-1,tr))
            if asked or n<2 or prev is None or (q,tr) in seen:
                continue
            prob = float(probs[i,PROB.index('HALF')])
            forecast = bool(base[q,prev])
            if (prob>.5)!=forecast:
                candidates.append((-abs(prob-.5),q,tr,prob,forecast))
        if candidates:
            _,q,tr,prob,forecast = min(candidates)
            seen.add((q,tr))
            expression = md['episodes'][q]['expression_id']
            assert (expression,tr) not in old[t]
            trials.append(dict(frame=int(t),q=q,expression=expression,track=tr,appearance=prob,previous=forecast,original=old[t]))
            if len(trials)==8:
                break
    atomic_json(d/'schedule.json',dict(trials=trials,original=file_sha(src/'sealed.json'),evidence=file_sha(ev/'sealed.json')))
    return str(d),file_sha(d/'schedule.json')


def measure(c,teacher,guard):
    p,v,tgt = c['pair'],c['evaluated_video'],c['target']
    d = OUT/p/v
    h = file_sha(d/'schedule.json')
    assert read(OUT/'before_teacher.json')[str(d)]==h
    if (d/'sealed.json').exists():
        s = read(d/'sealed.json')
        assert not s['gt'] and s['input']==h and s['output']==file_sha(d/'observations.json')
        return
    teacher.begin(d)
    md = subset_metadata(tgt,v)
    bank = md['videos'][v]
    qs = read(Path(c['temporal_queries']))['queries']
    out = []
    for r in read(d/'schedule.json')['trials']:
        q,f,tr = r['q'],r['frame'],r['track']
        assert qs[q]['query_id']==r['expression']
        history = [dict(frame_id=t,track_id=k,bbox_xywh=list(map(float,l.split(',')[2:6])))
                   for (t,k),l in zip(bank['observations'],bank['lines']) if t<=f]
        spec = dict(target=tgt,video_id=v,image_root=bank['image_root'],observations=history,image_offset=0,
                    extension='.jpg' if tgt=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[tgt])
        req = dict(target=tgt,video_id=v,frame_id=f,track_id=tr,query_text=qs[q]['query_text'],query_id=r['expression'],view=qs[q]['view'])
        answer, = teacher.ask(spec,[req])
        path,batch = teacher.logs[-1]
        assert batch['weight']==EXPECTED_WEIGHT_SHA and max(answer['clip']['causal_frames'])<=f
        out.append(dict(teacher=answer['yes_probability'],key=answer['request_id'],batch=file_sha(path),hits=answer['cache_hit'],
                        tokens=batch['tokens'][0],forward_s=batch['seconds'],peak=batch['peak']))
    assert not guard
    atomic_json(d/'observations.json',out)
    atomic_json(d/'sealed.json',dict(input=h,output=file_sha(d/'observations.json'),gt=0))


def launch():
    guard = generation_guard()
    data = panel()
    units = dict(map(prepare,data))
    assert not guard and len(units)==40
    atomic_json(OUT/'before_teacher.json',units)
    cards,snap = admit()
    cards = cards[:2]
    assert cards
    logs = OUT/'logs'
    logs.mkdir(exist_ok=True)
    plan = {g:data[i::len(cards)] for i,g in enumerate(cards)}
    atomic_json(logs/'plan.json',dict(cards=snap,workers=plan,cap=.16))
    def run(g):
        with (logs/(g+'.log')).open('a') as fp:
            subprocess.run([sys.executable,'-m','scripts.a800_face_peer_check','worker',g],stdout=fp,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(run,cards))
    seals = {d:file_sha(Path(d)/'sealed.json') for d in units}
    atomic_json(OUT/'before_GT.json',dict(units=seals,schedule=file_sha(OUT/'before_teacher.json')))


def report():
    from scripts.a800_face_delayed_diagnose import Truth
    master = read(OUT/'before_GT.json')
    assert file_sha(OUT/'before_teacher.json')==master['schedule']
    counts = {p:{k:Counter() for k in ('ALL','ADD','REMOVE')} for p in PAIRS}
    for path,h in master['units'].items():
        d = Path(path)
        p,v = d.parts[-2:]
        assert file_sha(d/'sealed.json')==h
        s = read(d/'sealed.json')
        assert not s['gt'] and s['input']==file_sha(d/'schedule.json') and s['output']==file_sha(d/'observations.json')
        truth = Truth(PAIRS[p][1],v)
        for z,obs in zip(read(d/'schedule.json')['trials'],read(d/'observations.json'),strict=True):
            f,q,tr = z['frame'],z['q'],z['track']
            assert file_sha(d/'batches'/f'{f}.json')==obs['batch']
            g = tr in truth.matches(q,f)
            before = z['previous']
            new = z['appearance']>.5
            teacher = obs['teacher']>.5
            assert before!=new
            voted = new if teacher==new else before
            for sc in ('ALL','ADD' if new else 'REMOVE'):
                c = counts[p][sc]
                c.update(n=1,positive=int(g),old_ok=int(g==before),appearance_ok=int(g==new),validated_ok=int(g==voted),
                         recovered=int(g and not before and voted),lost=int(g and before and not voted),
                         new_false=int(not g and not before and voted),removed_false=int(not g and before and not voted),
                         confirmed=int(new==teacher),calls=1,tokens=obs['tokens'],hits=int(obs['hits']),forward=obs['forward_s'])
    rows = []
    for p in PAIRS:
        for k,z in counts[p].items():
            rows.append([p,k,*[z[m] for m in ('n','positive','old_ok','appearance_ok','validated_ok','confirmed','recovered','lost','new_false','removed_false','tokens','hits','forward')]])
    name = 'face_peer_check_20261201'
    total = sum((counts[p]['ALL'] for p in PAIRS),Counter())
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,counts=counts,total=dict(total),archive=str(OUT),seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 初次向其它身份传播之前，实看这个人能否阻止错误',
        f"共 {total['n']} 个预先锁定的分歧。保持上一帧强学生、采用外观建议、经过新视觉确认后更新分别判断正确 {total['old_ok']}、{total['appearance_ok']}、{total['validated_ok']} 个。校验使用 {total['calls']} 个额外真实教师样本。",
        table(['方向','增/删成员','样本','GT正','旧正确','外观正确','确认后正确','教师同意外观','恢复GT','丢失GT','新增误报','删除误报','token','恢复调用','前向秒'],rows),
        '本探针对二值分歧取一项原动作以外的新观测，因此确认后的当前帧成员恰好等于新老师的二值答案。结果证明或否定这个观察在分歧人群的辨别力；研究系统还需付出被替换的原问题及其后续状态变化。新观察未用于修改正式已封存的预测。',
        '[运行前规则](face_peer_check_protocol_20261201.md) · [完整计数](face_peer_check_20261201.json)'])+'\n')
    print(total,flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='worker':
        configure_worker()
        guard=generation_guard()
        g=sys.argv[2]
        teacher=Teacher(OUT/'logs'/(g+'.sqlite'))
        for c in read(OUT/'logs/plan.json')['workers'][g]:
            measure(c,teacher,guard)
        if teacher.client:
            teacher.client.close()
    elif mode=='measure':
        launch()
    else:
        report()
