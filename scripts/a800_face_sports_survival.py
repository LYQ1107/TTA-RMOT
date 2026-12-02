"""Estimate short-horizon physical continuity from earlier matured track observations."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor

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
        pooled = (2.+sum(beta[:,0]-2.))/(4.+sum((beta-2.).ravel()))
        past = dict(zip(tracks,birth,strict=True))
        for j,born,t,k in zip(ix,birth,tracks,bucket,strict=True):
            if (frame-born)%HORIZON==0:
                pending.append((frame+HORIZON,t,born,k,prob[j],age_score[j],pooled))
        # Only after this frame's forecasts are fixed do matured outcomes update.
        while pending and pending[0][0]<=frame:
            deadline,track,identity,slot,guess,raw_age,marginal = pending.popleft()
            yes = int(deadline==frame and past.get(track)==identity)
            beta[slot,1-yes] += 1
            score = stats[int(slot)]
            score.update(count=1,positive=yes,forecast=float((guess-yes)**2),
                         previous_age=float((raw_age-yes)**2),prior=float((.5-yes)**2),
                         marginal=float((marginal-yes)**2))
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


def audit_video(video):
    guard = gaze.generation_guard()
    meta = gaze.subset_metadata('SportsMOT',video)
    bank = meta['videos'][video]
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([x.split(',')[2:6] for x in bank['lines']],float)
    p,_,stats,_ = estimate(obs,boxes,bank['width'],bank['height'])
    spread = [np.ptp(p[cols]) for cols in gaze.by_frame(obs).values() if len(cols)>1]
    assert not guard
    total = Counter()
    for slot in stats.values():
        total.update(slot)
    return video,dict(counts=dict(total),frames=len(spread),low=int(sum(x<.1 for x in spread)),
                      slots={int(k):dict(v) for k,v in stats.items()})


def audit():
    from scripts.a800_face_measurement_tables import table
    from scripts.a800_face_sports_uniform_fair import REPORT,read,write,sha

    guard = gaze.generation_guard()
    videos = sorted(gaze.metadata('SportsMOT')['videos'])
    assert len(videos)==45
    with ProcessPoolExecutor(max_workers=8) as pool:
        values = dict(pool.map(audit_video,videos))
    initial = REPORT.with_name(NAME).with_suffix('.json')
    stored = read(initial)
    counts = Counter()
    for r in values.values():
        counts.update(r['counts'])
    size = counts['count']
    assert not guard and size==stored['survival_audit'][0][1]
    assert abs(counts['forecast']/size-stored['survival_audit'][0][3])<1e-10
    all_frames = sum(x['frames'] for x in values.values())
    low = sum(x['low'] for x in values.values())
    data = [[x,counts[x]/size] for x in ('forecast','marginal','previous_age','prior')]
    dest = REPORT.with_name(NAME+'_AUDIT')
    write(dest.with_suffix('.json'),dict(parent=sha(initial),events=size,scores=data,by_video=values,
                                        informative_frames=all_frames,spread_lt_point_one=low,GT_open_attempts=0))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 轨迹存续的因果边际概率校对',
        f'45 段原片只计一次。{size:,} 个到期事件中，{counts["positive"]:,} 次存续。'
        '边际模型从 Beta(2,2) 开始，随历次真正到期的事件更新，不分年龄和边缘。'
        '与原存续方法用同一批因果快照、同一真实输入。',
        table(['评分来源','预先预测 Brier'],data),
        f'{low:,}/{all_frames:,} 个多候选帧中，分档存续的候选间概率范围小于 .1。'
        '这是原 MOT 产生的自监督事件，不等同于表达相关性。'
        '统计只核查已完成实验，不生成新预测或使用 GT。'
    ))+'\n',encoding='utf-8')
    print('marginal comparison',data,low,all_frames,flush=True)


if __name__=='__main__':
    audit()
