"""Exercise the half-court geometry on a SportsMOT clip with actual team terms."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import a800_face_continuous_evidence as r


def test(direction):
    guard = r.gaze.generation_guard()
    candidates = []
    for job in r.scope(False)[0]:
        case = job[0]['case']
        if case['pair'] != direction:
            continue
        v = case['evaluated_video']
        marker = r.main.SIGNALS/v/'sealed.json'
        s = r.read(marker)
        if any(tags[2]=='SIDE_TEAM player' for tags in s['queries'].values()):
            candidates.append((v, job))
    video, (u, source, _, _) = min(candidates)
    c = u['case']
    original = r.verify(source)
    tape = r.verify((original['book'], original['answers_sha']))
    md = r.gaze.subset_metadata(c['target'],video)
    obs = np.asarray(md['videos'][video]['observations'])
    folder = r.OUT/'sports_prefix'/direction
    pre, post, original, _ = r.replay(c,md,tape,folder/'entire')
    context, pins = r.geometry(c,md,obs)
    assert np.count_nonzero(context) > 0
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    messages = r.main.events(tape,ids)
    limit = int((obs[:,0].min()+obs[:,0].max())//2)
    early = obs[:,0]<=limit
    before, after, prefix, _ = r.replay(c,md,tape,folder/'prefix',cutoff=limit)
    full,_ = r.combine(obs,pre,post,context,messages,r.FPS[c['target']])
    half,_ = r.combine(obs,before,after,context,messages,r.FPS[c['target']],through=limit)
    np.testing.assert_array_equal(full[:,:,early],half[:,:,early])
    np.testing.assert_array_equal(original[:,early],prefix)
    assert not guard
    return direction, dict(video=video, contextual_rows=int((context!=0).sum()),
                           prefix_rows=int((context[:,early]!=0).sum()), sources=pins,
                           comparisons=int(full[:,:,early].size), GT_open_attempts=0)


if __name__=='__main__':
    with ProcessPoolExecutor(2) as workers:
        report=dict(workers.map(test,('C3','C4')))
    r.write(r.OUT/'SPORTS_PREFIX.json',report)
    print(report,flush=True)
