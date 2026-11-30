"""Measure paid questions at track birth and availability of a less-overlapped historical crop."""
from collections import defaultdict, deque
import numpy as np
from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import generation_guard, metadata
from scripts.a800_face_stream25_kd import cases, FRESH, PUBLIC, read
from scripts.a800_face_stream25_report import journal_rows

FPS={'Dance':20,'SportsMOT':25,'KITTI-V2':10}


def coverage(boxes):
    """Largest fraction of each target rectangle covered by one other rectangle."""
    lo,hi=boxes[:,:2],boxes[:,:2]+boxes[:,2:]
    overlap=(np.minimum(hi[:,None],hi)-np.maximum(lo[:,None],lo)).clip(0).prod(axis=-1)
    np.fill_diagonal(overlap,0.)
    return overlap.max(axis=1)/np.maximum(boxes[:,2:].prod(1),1e-12)


def main():
    guard=generation_guard()
    by=defaultdict(list)
    for c in cases():
        p,v=c['pair'],c['evaluated_video']
        folder=FRESH/p/v
        assert file_sha(folder/'answers.jsonl')==read(folder/'sealed.json')['answers_sha']
        answers=defaultdict(list)
        for r in journal_rows(folder):
            answers[r['frame_id']].append(r['track_id'])
        m=metadata(c['target'])['videos'][v]
        obs=np.asarray(m['observations'])
        boxes=np.array([line.split(',')[2:6] for line in m['lines']],dtype=float)
        frames=defaultdict(list)
        for i,(t,_) in enumerate(obs):
            frames[int(t)].append(i)
        past=defaultdict(deque)
        first={}
        for t,ix in sorted(frames.items()):
            tracks=obs[ix,1]
            assert len(set(tracks))==len(tracks)
            oc=coverage(boxes[ix])
            for track,value in zip(tracks,oc):
                first.setdefault(track,t)
                h=past[track]
                while h and h[0][0]<t-FPS[c['target']]:
                    h.popleft()
                h.append((t,float(value)))
            for track in answers.get(t,[]):
                h=past[track]
                by[p].append([t-first[track],h[-1][1],min(x[1] for x in h)])
    out={}
    for p,rows in by.items():
        age,now,best=np.array(rows).T
        out[p]=dict(calls=len(rows),first_track_frame=int((age==0).sum()),overlap_now=float(now.mean()),
                    best_seen_overlap=float(best.mean()),any_improvement=int((best<now-1e-12).sum()),
                    improvement_at_least_20pct_box=int((now-best>=.2).sum()))
    assert not guard and sum(x['calls'] for x in out.values())==14038
    atomic_json(PUBLIC/'face_visibility_audit_20261201.json',dict(by_direction=out,GT_open_attempts=0,
                 definition='largest overlap with one other box / own area; minimum from the past one second including now'))


if __name__=='__main__':
    assert np.allclose(coverage(np.array([[0.,0,2,2],[0,0,1,1]])),[.25,1.])
    main()
