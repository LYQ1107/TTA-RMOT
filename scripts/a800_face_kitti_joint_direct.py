"""Separate paid-address quality from propagation with the sealed real answers."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts import a800_face_kitti_joint_clock as joint
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_joint_direct_20261202'
OUT = joint.OUT.with_name(NAME)
REPORT = joint.REPORT.with_name(NAME)
gaze, read, write, sha = joint.gaze, joint.read, joint.write, joint.sha
ARMS = ('P', *joint.ARMS)


def generate_unit(row):
    guard = gaze.generation_guard()
    base,book,original,md,obs,setup = joint.input_for(row)
    c = row['unit']['case']
    d,v,t = c['pair'],c['evaluated_video'],c['target']
    parent = joint.OUT/'before_GT.json'
    manifest = read(parent)
    assert not manifest['GT_open_attempts']
    source = {arm:joint.OUT/'units'/d/v/arm for arm in joint.ARMS}
    folder = OUT/'units'/d/v
    folder.mkdir(parents=True,exist_ok=True)
    receipt = folder/'sealed.json'
    if receipt.exists():
        s = read(receipt)
        assert s['source']==sha(parent) and not s['GT_open_attempts']
        for task in s['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        return str(folder),sha(receipt)
    raw = gaze.margin_bank(t,gaze.PAIRS[d][0])
    native = np.stack([raw[q['start']:q['stop']] for q in gaze.metadata(t)['episodes'] if q['video_id']==v])
    assert native.shape==(len(md['episodes']),len(obs))
    ids={e['expression_id']:j for j,e in enumerate(md['episodes'])}
    tasks = []
    hashes = {'P':sha(book)}
    costs = {}
    for arm in ARMS:
        if arm=='P':
            journal = original
        else:
            ref = source[arm]/'sealed.json'
            assert sha(ref)==manifest['units'][str(source[arm])]
            s = read(ref)
            assert not s['GT_open_attempts'] and s['parent']==row['reference_sha256']
            actions = source[arm]/'actions.json'
            assert sha(actions)==s['actions']
            hashes[arm]=s['actions']
            journal=read(actions)
        before = [a['frame_id'] for a in original]
        assert len(journal)==row['calls'] and before==[a['frame_id'] for a in journal]
        calls = defaultdict(list)
        for f,sample in joint.primary.events(journal,ids).items():
            for q,tr,answer in sample:
                calls[q,tr].append((f,answer))
        learner = SimpleNamespace(calls=calls)
        scores = {'LEARNED': native}
        out = joint.primary.masks(c,md,journal,scores,learner)
        cut = (int(obs[:,0].min())+int(obs[:,0].max()))//2
        prefix_calls = {key:[entry for entry in local if entry[0]<=cut]
                        for key,local in calls.items() if local[0][0]<=cut}
        check = joint.primary.masks(c,md,[a for a in journal if a['frame_id']<=cut],
                                    scores,SimpleNamespace(calls=prefix_calls),cutoff=cut)
        np.testing.assert_array_equal(out[:,obs[:,0]<=cut],check)
        label = arm+'_DIRECT'
        path = folder/label
        gaze.seal_mask(path,md,out.ravel(),target=t,model=gaze.PAIRS[d][0],method=label,
                       GT_open_attempts=len(guard))
        _ = gaze.verify_predictions(path)
        tasks.append(dict(pair=d,video=v,method=label,folder=str(path)))
        costs[arm] = len(journal)
    assert not guard
    write(receipt,dict(tasks=tasks,source=sha(parent),paid=hashes,calls=costs,GT_open_attempts=0))
    return str(folder),sha(receipt)


def generate():
    start=perf_counter()
    guard=gaze.generation_guard()
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(generate_unit,joint.fixed.registration()))
    tasks=[t for k in units for t in read(Path(k)/'sealed.json')['tasks']]
    assert len(units)==8 and len(tasks)==24 and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,GT_open_attempts=0,seconds=perf_counter()-start))


def evaluate():
    p=OUT/'before_GT.json'
    source=read(p)
    assert not source['GT_open_attempts']
    official=gaze.official_part(p,OUT/'official.json')['official']
    original=read(joint.REPORT.with_suffix('.json'))['metrics']
    groups=defaultdict(lambda: defaultdict(list))
    for t in source['tasks']:
        groups[t['pair']][t['method']].append(t)
    values={}
    rows=[]
    for d,arms in sorted(groups.items()):
        data={}
        for arm in ARMS:
            jobs=arms[arm+'_DIRECT']
            x,_,err=result(jobs)
            assert len(jobs)==4 and err<=1e-9
            y=original[d][arm]
            data[arm]=dict(direct=x,joint=y)
            rows.append([d,arm,x['HOTA'],y['HOTA'],y['HOTA']-x['HOTA'],x['DetA'],x['AssA'],
                         x['rows'],x['TP50'],x['FP50']])
        values[d]=data
    write(REPORT.with_suffix('.json'),dict(official=official,values=values,seal=sha(p),GT_open_attempts=0,
                                          new_teacher_calls=0,new_GPU_calls=0))
    doc='# KITTI 同一批真实答复的直接读出和联合读出\n\n'
    doc+='直接读出以冻结源模型为底表，保留既有空间、身份与类目规则，仅对已付费的同句同 ID 使用原因果 LAST 答复。联合读出引用原 64 套官评中的正式三臂，此外允许双流核和成对关系改变未付费成员。两个读出各自消费完全相同的实测地址和软回答，直接读出不需要新教师。\n\n'
    doc+=table(['方向','地址来源','只作用同 ID HOTA','联合 HOTA','联合增量','直接 DetA','直接 AssA','直接行数','直接 TP50','直接 FP50'],rows)
    doc+='\n\n24 套独立封存预测通过官方复算。方向各四段，全部为 DEV。 [真实地址与预算](face_kitti_joint_clock_20261202.md)\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
