"""Change paid sibling queries under a byte-identical retinal view and a fixed root."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from time import perf_counter
from types import MethodType, SimpleNamespace

import numpy as np

from flex_uda.teacher.causal_foveal_index import CausalFovealIndex
from scripts import a800_face_wide_coupled_full as full
from scripts.a800_face_measurement_tables import table

pilot, crossed, run = full.pilot, full.crossed, full.run
NAME = 'face_wide_root_preserved_20261204'
OUT = crossed.OUT.with_name(NAME)
PROTOCOL = run.PUBLIC / (NAME + '_PROTOCOL.md')
METHODS = ('MIXED_HOLD', 'MIXED_AT_ACTIVE')
read, write, sha, verified, pinned = full.read, full.write, full.sha, full.verified, full.pinned


def renderer(metadata, video, target):
    _, prompts, backend, views, _ = run.cost_audit.context()
    video_data = metadata['videos'][video]
    spec = dict(target=target, video_id=video, image_root=video_data['image_root'], observations=[],
                image_offset=0, extension='.jpg' if target=='SportsMOT' else '.png',
                delta={'KITTI-V2':1, 'Dance':2, 'SportsMOT':3}[target])
    vindex = CausalFovealIndex(spec, backend.upstream)
    teacher = SimpleNamespace(views=vindex, backend=backend, prompts=prompts, image_shas={}, pf_mode='FACE_V6',
                              _code_sha=sha(Path(views.__file__)),
                              _orig_code_sha=sha(run.cost_audit.ROOT/'flex_uda/teacher/decompose_inputs.py'))
    teacher.prepare = MethodType(views.PeripheralFovealTeacher.prepare, teacher)
    return teacher, spec


def mix(slots, active, other, metadata, video, target, obs, stop=None):
    teacher, spec = renderer(metadata, video, target)
    box = [line.split(',')[2:6] for line in metadata['videos'][video]['lines']]
    assert len(box) == len(obs)
    old = 0
    notes = Counter()
    results = []
    original = {r['slot']:r for r in active}
    alternatives = {r['slot']:r for r in other}
    paired = enumerate(zip(slots['ACTIVE'], slots['RANDOM_QUERY'], strict=True))
    for frame, group in groupby(paired, key=lambda x: x[1][0][0]):
        if stop is not None and frame > stop:
            break
        grouped = list(group)
        end = np.searchsorted(obs[:,0], frame, side='right')
        assert end >= old
        spec['observations'].extend(dict(frame_id=int(t), track_id=int(k), bbox_xywh=list(map(float,b)))
                                    for (t,k), b in zip(obs[old:end],box[old:end],strict=True))
        teacher.views.extend(spec)
        old = end
        occupied = defaultdict(set)
        for _, ((_, q, tr, _, extra), _) in grouped:
            occupied[tr].update((q, *extra))
        for slot, ((t,q,k,view,original_extras),(t2,q2,k2,view2,extra2)) in grouped:
            assert (t,k,view) == (t2,k2,view2)
            width = len(original_extras)
            assert width == len(extra2)
            if not width:
                continue
            a, b = original[slot], alternatives[slot]
            available = occupied[k] - set(original_extras)
            if q == q2 and original_extras == extra2:
                results.append(dict(t=t,q=q,track=k,probabilities=a['extra']))
                notes.update(slots=1, retained=width)
                continue
            _, _, _, av = run.clock.prepare_for(teacher,metadata,video,target,t,k,view,q)
            _, _, _, bv = run.clock.prepare_for(teacher,metadata,video,target,t,k,view,q2)
            same_visual = av['input']['visual'] == bv['input']['visual'] and av['clip']['causal_frames'] == bv['clip']['causal_frames']
            replacement = []
            notes.update(slots=1, exact_view=int(same_visual))
            same_route = av['clip']['route'] == bv['clip']['route']
            same_motion_cue = (av['clip'].get('entity_sign',0)>0) == (bv['clip'].get('entity_sign',0)>0)
            if same_visual and same_route and same_motion_cue:
                frame_size = teacher.views.frame((target,video),t)[0].size
                for qq, _, p in [(q2,'',b['p']),*b['extra']]:
                    if qq in available or qq in original_extras:
                        continue
                    ep = metadata['episodes'][qq]
                    template = teacher.prompts['official_single']
                    if run.live.prompt_for(av,ep,frame_size,template) != run.live.prompt_for(bv,ep,frame_size,template):
                        continue
                    replacement.append((qq,'',p))
                    available.add(qq)
                    if len(replacement) == width:
                        break
            for qq, _, p in a['extra']:
                if len(replacement) == width:
                    break
                if qq not in available:
                    replacement.append((qq,'',p))
                    available.add(qq)
            assert len(replacement) == width
            occupied[k].update(row[0] for row in replacement)
            new = sum(qq not in original_extras for qq,_,_ in replacement)
            notes.update(replaced=new, retained=width-new)
            results.append(dict(t=t, q=q, track=k, probabilities=replacement))
    return results, notes


def replies(path, slots, arm, expected):
    marker = path / 'sealed.json'
    sig = verified((str(marker),expected[str(marker)]))
    assert not sig['GT_open_attempts'] and sha(path/'scores.npz') == sig['scores']
    data = []
    with np.load(path/'scores.npz',allow_pickle=False) as evidence:
        pin = evidence[arm]
        cursor = 0
        for i, (frame, q, track, view, extra) in enumerate(slots):
            assert evidence[arm+'_frontier'][i] <= frame
            hi = cursor+len(extra)+1
            p, *rest = map(float,pin[cursor:hi])
            peers = [(qq,'',x) for qq,x in zip(extra,rest,strict=True)]
            data.append(dict(slot=i,t=frame,q=q,track=track,view=view,p=p,extra=peers))
            cursor = hi
        assert cursor == len(pin)
    return data


def trial(key):
    guard = run.gaze.generation_guard()
    start = perf_counter()
    unit = pilot.inputs()[key]
    spec, source, slots = crossed.addresses(unit)
    slots.update(run.addresses(unit)[2])
    d, v = key.split('/')
    _, _, _, target, md, obs, _, raw = run.archive.bank(source['unit'])
    pilot_seal = pilot.OUT / 'before_GT.json'
    prefixes = read(pilot_seal)['units']
    folder = pilot.OUT/'predictions'/key/'sealed.json'
    prior = verified((str(folder),prefixes[str(folder)]))
    captured = {}
    for root, arm in ((crossed.PREVIOUS,'ACTIVE'),(crossed.OUT,'RANDOM_QUERY')):
        captured[arm] = replies(root/'evidence'/key,slots[arm],arm,read(root/'evidence_all.json')['units'])
    active, random = (captured[a] for a in ('ACTIVE','RANDOM_QUERY'))
    paid = [(x['t'],x['q'],x['track'],x['view'],x['p']) for x in active]
    original = [dict(t=x['t'],q=x['q'],track=x['track'],probabilities=x['extra']) for x in active if x['extra']]
    new, audit = mix(slots,active,random,md,v,target,obs)
    mid = spec['mid']
    short, _ = mix(slots,active,random,md,v,target,obs,stop=mid)
    assert short == [x for x in new if x['t']<=mid]
    assert sum(len(x['probabilities']) for x in original) == sum(len(x['probabilities']) for x in new)
    tasks = {a:prior['tasks'][a] for a in ('BASE','WIDE','ACTIVE_HOLD')}
    baseline = run.official.fair.source_mask(prior['tasks']['ACTIVE_ROOT'],prior['pins']['ACTIVE_ROOT'],md)
    ref = run.official.fair.source_mask(tasks['ACTIVE_HOLD'],prior['pins']['ACTIVE_HOLD'],md)
    fps = run.archive.FPS[target]
    replay = run.clock.shared.replay
    np.testing.assert_array_equal(ref,replay(obs,raw,baseline,paid,original,ttl=fps)['HOLD'])
    scores = np.empty_like(raw)
    new_mask = replay(obs,raw,baseline,paid,new,ttl=fps,held_probabilities=scores)['HOLD']
    small = obs[:,0]<=mid
    small_paid = [x for x in paid if x[0]<=mid]
    np.testing.assert_array_equal(new_mask[:,small],replay(obs[small],raw[:,small],baseline[:,small],small_paid,short,ttl=fps)['HOLD'])
    rank = run.controls.wide_order(new_mask,raw,scores,obs)
    paired = run.controls.project(rank,ref,np.zeros_like(ref),obs)
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=prior['pins']['BASE'])
    output = OUT/'predictions'/key
    for name, mask in zip(METHODS,(new_mask,paired),strict=True):
        tasks[name] = run.official.compact.save_mask(output/name,md,mask.ravel(),card,name,tasks['BASE'])
    assert not guard
    audit.update(seconds=perf_counter()-start)
    return run.official.seal(output,dict(key=key,tasks=tasks,audit=audit))


def generate():
    guard = run.gaze.generation_guard()
    start = perf_counter()
    with ProcessPoolExecutor(3) as pool:
        units = dict(pool.map(trial,run.PILOT))
    assert len(units)==3 and not guard
    sources = (pilot.OUT/'before_GT.json',crossed.OUT/'evidence_all.json',crossed.PREVIOUS/'evidence_all.json',PROTOCOL)
    write(OUT/'before_GT.json',dict(units=units,sources=dict(map(pinned,sources)),seconds=perf_counter()-start,
                                  totals=dict(videos=3,teacher_new_calls=0),GT_open_attempts=0))


def evaluate():
    result = run.official.evaluate(OUT,methods=list(METHODS),expected_units=3,
                                   comparisons=[(a,'ACTIVE_HOLD') for a in METHODS])
    rows = []
    for d, methods in result['metrics']['native'].items():
        rows.append([d,*[methods[a]['HOTA'] for a in ('WIDE','ACTIVE_HOLD',*METHODS)]])
    passed = all(min(row[-2:]) > row[-3] for row in rows)
    result['passed'] = passed
    pub = run.PUBLIC / (NAME+'.json')
    write(pub,result)
    report = ['# 保留根问题的混合先导',
              '物理地址与原主动根问题固定。额外答复经过相同因果帧、像素 SHA 和原始提示校验。'
              '无新增教师调用，生成 GT 打开为零，中点前缀相同，官方复算误差为 0.0。',
              table(['方向','WIDE','原主动','保根换附加问题','固定原主动人数'],rows),
              table(['视频','替换答复','保留答复','逐位同视野槽','墙钟秒'],
                    [[k,r.get('replaced',0),r.get('retained',0),r.get('exact_view',0),r['seconds']] for k,r in result['audits'].items()]),
              '三段的原生和固定人数排序均提高。' if passed else '三段均获原生和固定人数双提升的条件未满足。',
              f'[登记]({PROTOCOL.name}) · [详细审计]({pub.name})']
    pub.with_suffix('.md').write_text('\n\n'.join(report)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
