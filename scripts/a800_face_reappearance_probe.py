"""Independently reask sealed tracker re-entry cases with a frozen teacher."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts.a800_face_reappearance import OUT, atomic_json, file_sha, generation_guard, input_data, inputs, read
from scripts.a800_face_stream25 import CurrentFrameTeacher, EXPECTED_WEIGHT_SHA
from scripts.a800_face_conditional_transfer import configure_worker
from scripts.a800_face_delayed_panel import admit


def inspect_cases(case, events, teacher):
    md, obs, _, _, _ = input_data(case)
    target = case['target']
    vid = case['evaluated_video']
    bank = md['videos'][vid]
    p = Path(case['temporal_queries'])
    assert file_sha(p)==case['temporal_queries_sha256']
    questions = read(p)['queries']
    assert [x['query_id'] for x in questions] == [x['expression_id'] for x in md['episodes']]
    boxes = np.array([row.split(',')[2:6] for row in bank['lines']],float)
    # Supply the exact same chronological prefix accepted by the original stream.
    history = []
    order = np.lexsort((np.arange(len(obs)),obs[:,0]))
    rows = defaultdict(list)
    for event in events:
        assert obs[event['col']].tolist()==[event['frame'],event['track']]
        rows[event['frame']].append(event)
    cost = Counter()
    out = []
    cursor = 0
    for frame, batch in sorted(rows.items()):
        end = np.searchsorted(obs[order,0],frame,side='right')
        for i in order[cursor:end]:
            f,tr = obs[i]
            assert f<=frame
            history.append(dict(frame_id=int(f),track_id=int(tr),bbox_xywh=boxes[i].tolist()))
        cursor = end
        spec = dict(target=target,video_id=vid,image_root=bank['image_root'],observations=history,image_offset=0,
                    extension='.jpg' if target=='SportsMOT' else '.png',delta={'Dance':2,'KITTI-V2':1,'SportsMOT':3}[target])
        for start in range(0,len(batch),4):
            selected = batch[start:start+4]
            requests = []
            for row in selected:
                q = questions[row['q']]
                requests.append(dict(target=target,video_id=vid,frame_id=frame,track_id=row['track'],
                                     query_id=q['query_id'],query_text=q['query_text'],view=q['view']))
            t = perf_counter()
            responses = teacher.ask(spec,requests)
            cost.update(calls=len(responses),wall=perf_counter()-t,
                        forward=responses[0]['batch_forward_seconds'],batches=1)
            for event,answer in zip(selected,responses,strict=True):
                assert not answer['cache_hit'] and answer['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
                assert max(answer['clip']['causal_frames'])<=frame
                cost['visual_tokens']+=answer['visual_tokens']
                cost['peak']=max(cost['peak'],answer['allocated_peak_bytes'])
                out.append(dict(case=event,request_id=answer['request_id'],probability=answer['yes_probability'],
                                yes=answer['yes_logit'],no=answer['no_logit'],clip=answer['clip']))
    return out,dict(cost)


def worker(i):
    configure_worker()
    guard = generation_guard()
    plan = read(OUT/'probe_shards.json')
    assert plan['source']==file_sha(OUT/'probe_plan.json')
    assert read(OUT/'probe_plan.json')['gt']==0
    jobs = plan['workers'][str(i)]
    cases = {(c['pair'],c['evaluated_video']):c for c in inputs()}
    teacher = CurrentFrameTeacher(OUT/f'probe_cache_{i}.sqlite')
    replies = {}
    for pair,video,rows in jobs:
        out,cost = inspect_cases(cases[pair,video],rows,teacher)
        p = OUT/'probe'/pair/video/'answers.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(p,dict(rows=out,cost=cost,gt=len(guard)))
        replies[str(p)] = file_sha(p)
    assert not guard and teacher.client.backend.weight_sha==EXPECTED_WEIGHT_SHA
    frozen = teacher.client.backend.seal_frozen()
    teacher.client.close()
    atomic_json(OUT/f'probe_worker_{i}.json',dict(units=replies,gt=len(guard),frozen=frozen))


def launch():
    start = perf_counter()
    guard = generation_guard()
    p = OUT/'probe_plan.json'
    plan = read(p)
    assert not plan['gt'] and plan['source']==file_sha(OUT/'before_GT.json')
    groups = defaultdict(list)
    for pair,events in plan['directions'].items():
        for row in events:
            groups[pair,row['video']].append(row)
    cards, snapshot = admit()
    cards = cards[:min(6,len(groups))]
    assert cards
    tasks = {str(i):[] for i in range(len(cards))}
    load = Counter()
    for (pair,video),events in sorted(groups.items(),key=lambda e:-len(e[1])):
        key = min(tasks,key=lambda k:load[k])
        tasks[key].append([pair,video,events])
        load[key]+=len(events)
    atomic_json(OUT/'probe_shards.json',dict(source=file_sha(p),cards=cards,admission=snapshot,workers=tasks))
    def execute(i):
        with (OUT/f'probe_worker_{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_reappearance_probe','worker',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]),check=True,stdout=f,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(execute,range(len(cards))))
    units = {}
    for i in range(len(cards)):
        s = read(OUT/f'probe_worker_{i}.json')
        assert not s['gt'] and s['frozen']['frozen_parameters_unchanged']
        units.update(s['units'])
    assert len(units)==len(groups) and not guard
    keys = []
    for path,h in units.items():
        p2 = Path(path)
        assert file_sha(p2)==h
        keys.extend((x['case']['pair'],x['case']['video'],x['case']['frame'],x['case']['track'],x['case']['q'])
                    for x in read(p2)['rows'])
    expected = [(z['pair'],z['video'],z['frame'],z['track'],z['q'])
                for events in plan['directions'].values() for z in events]
    assert sorted(keys)==sorted(expected)
    atomic_json(OUT/'probe_seal.json',dict(units=units,gt=len(guard),cards=cards,calls=len(keys),hits=0,
                                          source=file_sha(p),seconds=perf_counter()-start))


if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(int(sys.argv[2]))
    else:
        launch()
