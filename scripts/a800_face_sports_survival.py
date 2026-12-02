"""Estimate short-horizon physical continuity from earlier matured track observations."""
from collections import Counter, defaultdict, deque

import numpy as np

from scripts.a800_face_sports_uniform_fair import gaze

HORIZON = 8
NAME = 'face_sports_survival_selection_20261202'


def estimate(obs,boxes,width,height):
    events = []
    pending = deque()
    past = {}
    last = None
    beta = np.full((6,2),2.,dtype=np.float64)
    prob = np.empty(len(obs))
    age_score = np.empty(len(obs))
    stats = defaultdict(Counter)
    for frame,ix in gaze.by_frame(obs).items():
        if last!=frame-1:
            past = {}
        last = frame
        tracks = obs[ix,1]
        birth = np.array([past.get(t,frame) for t in tracks])
        age = frame-birth+1
        box = boxes[ix]
        border = (box[:,0]<=.05*width) | (box[:,0]+box[:,2]>=.95*width)
        border |= (box[:,1]<=.05*height) | (box[:,1]+box[:,3]>=.95*height)
        bucket = 2*np.digitize(age,[5,13])+border.astype(int)
        prob[ix] = beta[bucket,0]/beta[bucket].sum(axis=1)
        age_score[ix] = age/(age+HORIZON)
        past = dict(zip(tracks,birth,strict=True))
        for j,born,t,k in zip(ix,birth,tracks,bucket,strict=True):
            if (frame-born)%HORIZON==0:
                pending.append((frame+HORIZON,t,born,k,prob[j],age_score[j]))
        # Only after this frame's forecasts are fixed do matured outcomes update.
        while pending and pending[0][0]<=frame:
            deadline,track,identity,slot,guess,raw_age = pending.popleft()
            yes = int(deadline==frame and past.get(track)==identity)
            beta[slot,1-yes] += 1
            score = stats[int(slot)]
            score.update(count=1,positive=yes,forecast=float((guess-yes)**2),
                         previous_age=float((raw_age-yes)**2),prior=float((.5-yes)**2))
            events.append((int(deadline),int(track),yes))
    return prob,age_score,stats,events


def contract():
    obs = np.array([(f,1) for f in range(1,18)]+[(1,2),(2,2),(9,2)])
    boxes = np.tile([10,12,4,4],(len(obs),1))
    score,age,report,events = estimate(obs,boxes,30,30)
    assert score[0]==score[8]==.5
    assert (9,1,1) in events and (9,2,0) in events
    assert report[0]['count']==3 and report[0]['positive']==1
    assert age[-1]==1/9
    early = obs[:,0]<=9
    cut,_,_,_ = estimate(obs[early],boxes[early],30,30)
    np.testing.assert_array_equal(score[early],cut)
    print('PASS after-forecast updates, observed deadline, gap reset and prefix',flush=True)
