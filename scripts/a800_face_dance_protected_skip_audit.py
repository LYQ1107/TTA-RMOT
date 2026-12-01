"""Replay protected local answers without supplying the controller with scene evidence."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_dance_protected_scene import FIXED, RSI, OUT as LIVE, run_case, source
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read

NAME = 'face_dance_protected_skip_audit_20261202'
OUT = LIVE / 'skip_audit'
ADDRESS = ('target','video_id','frame_id','track_id','query_text','query_id','view')


def prepare(unit):
    name,seal = unit
    path = Path(name)
    assert file_sha(path/'sealed.json')==seal
    receipt = read(path/'sealed.json')
    assert not receipt['gt'] and all(file_sha(path/n)==h for n,h in receipt['files'].items())
    mode,d,v = path.parts[-3:]
    if mode not in (FIXED,RSI):
        return None
    flags = [is_scene for b in read(path/'batches.json') for is_scene in b['scene']]
    actions = read(path/'actions.json')
    keep = [a for a,scene in zip(actions,flags,strict=True) if not scene]
    # The replay receives no scene reference, neither the probability nor the original address.
    dst = OUT/'local_transcripts'/mode/d/(v+'.json')
    names = [next(a for a in receipt['tasks'] if a['method']==m) for m in ('LOCAL_ONLY','GUARD_ODDS')]
    atomic_json(dst,dict(local=keep,nominal=len(actions),parent=seal,terms=names,gt=0))
    return str(dst),file_sha(dst)


class AnswerTape:
    def __init__(self, rows):
        self.local = iter(rows)
        self.consumed = 0
        self.skipped = 0

    def ask(self,spec,requests):
        route = self.agent.route
        result = []
        for i,r in enumerate(requests):
            if route and route['slot']==i:
                assert r['query_id']==self.ids[route['scene_query']] and r['frame_id']==route['frame']
                result.append(dict(yes_probability=.5,request_id='NO_SCENE_EVIDENCE',cache_hit=False,
                                   clip=dict(causal_frames=[r['frame_id']])))
                self.skipped+=1
            else:
                a = next(self.local)
                assert all(r[k]==a[k] for k in ADDRESS)
                result.append(dict(yes_probability=a['probability'],request_id=a['key'],cache_hit=False,
                                   clip=dict(causal_frames=a['causal_frames'])))
                self.consumed+=1
        return result


def one(args):
    transcript,hash_,case = args
    guard = generation_guard()
    transcript = Path(transcript)
    assert file_sha(transcript)==hash_
    data = read(transcript)
    assert not data['gt']
    mode,d = transcript.parts[-3:-1]
    v = transcript.stem
    assert (d,v)==(case['pair'],case['evaluated_video'])
    teacher = AnswerTape(data['local'])
    md,obs = source(case)
    room = OUT/'result'/mode/d/v
    room.mkdir(parents=True,exist_ok=True)
    masks,_,run,agent = run_case(case,room,md,obs,mode,teacher=teacher)
    assert run['actual_calls']==data['nominal']==teacher.consumed+teacher.skipped
    assert teacher.consumed==len(data['local']) and teacher.skipped==len(agent.routes_log)
    local,with_scene = data['terms']
    local_path,scene_path = (Path(t['folder']) for t in (local,with_scene))
    assert all(file_sha(folder/'predictions_seal.json')==ref['sha']
               for folder,ref in ((local_path,local),(scene_path,with_scene)))
    p = masks['LOCAL_ONLY']
    np.testing.assert_array_equal(p,mask_from_seal(local_path,md))
    delta = int(np.count_nonzero(p!=mask_from_seal(scene_path,md)))
    assert not guard
    dst = room/'replay.json'
    atomic_json(dst,dict(gt=0,mode=mode,pair=d,video=v,source=hash_,equal_local=True,
                        current_guard_changed_rows=delta,nominal=data['nominal'],kept=teacher.consumed,
                        omitted_scene=teacher.skipped,real_vlm_calls=0))
    return str(dst),file_sha(dst)


def main():
    guard = generation_guard()
    sealed = LIVE/'before_GT.json'
    registry = read(sealed)
    assert registry['calls']==5298 and not registry['gt']
    cases = {(c['pair'],c['evaluated_video']):c for c in cohort('full')}
    with ProcessPoolExecutor(12) as pool:
        receipts = [r for r in pool.map(prepare,registry['units'].items()) if r]
        assert len(receipts)==100
        entries = [(p,h,cases[Path(p).parent.name,Path(p).stem]) for p,h in receipts]
        result = dict(pool.map(one,entries))
    counts = {}
    for name,h in result.items():
        f = Path(name)
        assert file_sha(f)==h
        a = read(f)
        assert a['equal_local'] and not a['gt'] and a['real_vlm_calls']==0
        s = counts.setdefault((a['pair'],a['mode']),Counter())
        s.update(videos=1,**{k:a[k] for k in ('nominal','kept','omitted_scene','current_guard_changed_rows')})
    assert all(a['videos']==25 and a['nominal']==883 and a['kept']+a['omitted_scene']==883 for a in counts.values())
    assert not guard
    tab = [[d,m,*[s[k] for k in ('videos','nominal','kept','omitted_scene','current_guard_changed_rows')]]
           for (d,m),s in sorted(counts.items())]
    atomic_json(OUT/'sealed.json',dict(parent=file_sha(sealed),transcripts=dict(receipts),results=result,
                    gt=0,real_vlm_calls=0))
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=tab,digest=file_sha(OUT/'sealed.json'),root=str(OUT),
                    gt=0,real_vlm_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 不提供全图答案的独立因果回放',
        '完整 replay 100 个已有实验流、两方向各 25 个录像。运行输入只含局部概率。已推断要询问全图时，'
        '固定返回中性占位并保留原逻辑槽时钟。局部地址全部逐项复现，同流 LOCAL_ONLY 预测逐行复现。',
        table(['方向','流','视频','原逻辑槽','实际重复使用的局部答','可省的全图槽','与原 GUARD_ODDS 差异行'],tab),
        '无新增 GPU、教师或评测标签访问。可省槽数基于固定局部答案。在真实批中省略全图会改变实际批形状，'
        '局部概率和之后的选题仍可能随之发生数值变化。该回放不提供新的官方 HOTA 或冷启动时间。',
        '[事后登记](face_dance_protected_scene_protocol_20261202.md) · [全量实时对照](face_dance_protected_scene_20261202.md)',
    ])+'\n')
    print(tab,flush=True)


if __name__=='__main__':
    main()
