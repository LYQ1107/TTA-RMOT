"""Count where the registered history intervention actually has two observations to compare."""
from collections import Counter
from pathlib import Path

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import generation_guard
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts.a800_face_stream25 import PUBLIC, cases, read
from scripts.a800_face_stream25_kd import FRESH
from scripts.a800_face_stream25_report import journal_rows


def main():
    guard = generation_guard()
    pairs, videos = {}, {}
    for case in cases():
        pair, video = case['pair'], case['evaluated_video']
        folder = FRESH/pair/video
        receipt = read(folder/'sealed.json')
        assert receipt['answers_sha'] == file_sha(folder/'answers.jsonl')
        queries = read(Path(case['temporal_queries']))['queries']
        routes = {q['query_id']:classify_semantic_cortical_route(q['query_text'], q['view'])[0] for q in queries}
        c=Counter(queries=len(queries), query_motion=sum(r=='DORSAL_EGO_KINEMATIC' for r in routes.values()),videos=1)
        for row in journal_rows(folder):
            c['calls'] += 1
            route=routes[row['query_id']]
            c[route] += 1
            assert max(row['causal_frames'])<=row['frame_id']
            if route=='DORSAL_EGO_KINEMATIC' and min(row['causal_frames'])<row['frame_id']:
                c['has_motion_history']+=1
        c['videos_with_motion_history']=int(c['has_motion_history']>0)
        pairs.setdefault(pair,Counter()).update(c)
        videos[pair+'/'+video]=dict(c)
    assert not guard and sum(v['calls'] for v in pairs.values())==14038
    atomic_json(PUBLIC/'face_visual_opportunities_20261201.json',dict(by_direction=pairs,by_video=videos,GT_open_attempts=0))


if __name__=='__main__':
    main()
