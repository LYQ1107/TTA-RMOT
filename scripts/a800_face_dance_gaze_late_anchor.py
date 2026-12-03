"""Repeat Dance nomination on the first causal anchor at least sixty frames later."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import a800_face_dance_gaze_nomination as nomination
from scripts.a800_face_measurement_tables import PUBLIC, table

paired, budget = nomination.paired, nomination.budget
read, write, sha = paired.read, paired.write, paired.sha
NAME = 'face_dance_gaze_late_anchor_20261203'
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
EARLY_VISUAL, EARLY_RESULT = paired.OUT, nomination.OUT
OUT = EARLY_VISUAL.with_name(NAME)


def configure():
    paired.OUT = OUT/'visual'
    budget.OUT = OUT/'budget'
    nomination.OUT = OUT/'nomination'
    nomination.NAME = NAME


def collect():
    configure()
    manifest = paired.OUT/'plan.json'
    if not manifest.exists():
        paired.plan(after=60,protocol=PROTOCOL)
    plan = read(manifest)
    assert plan['anchor_after']==60 and plan['manifest']==sha(PROTOCOL)
    assert all(plan['cases'][v]['frame']>a['frame'] for v,a in read(EARLY_VISUAL/'plan.json')['cases'].items())
    if not (paired.OUT/'before_GT.json').exists():
        paired.launch()


def generate():
    configure()
    if not (budget.OUT/'before_GT.json').exists():
        budget.seal(PROTOCOL)
    assert read(budget.OUT/'before_GT.json')['prereg']==sha(PROTOCOL)
    if not (nomination.OUT/'before_GT.json').exists():
        nomination.generate(replay_source=False)


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    from scripts.diag_pf_query_information import average_precision

    configure()
    nomination.evaluate()
    new_seal = read(nomination.OUT/'before_GT.json')
    early_seal = read(EARLY_RESULT/'before_GT.json')
    early_plan = EARLY_VISUAL/'plan.json'
    later_plan = paired.OUT/'plan.json'
    assert sha(early_plan)==early_seal['plan'] and sha(later_plan)==new_seal['plan']
    assert not new_seal['GT_open_attempts'] and not early_seal['GT_open_attempts']
    a,b = read(early_plan)['cases'],read(later_plan)['cases']
    assert a.keys()==b.keys() and len(b)==25
    old_budget = read(EARLY_VISUAL.with_name('face_dance_pair_presence_budget_20261203')/'before_GT.json')
    new_budget = read(budget.OUT/'before_GT.json')
    assert early_seal['direct']==sha(EARLY_VISUAL.with_name('face_dance_pair_presence_budget_20261203')/'before_GT.json')
    assert new_seal['direct']==sha(budget.OUT/'before_GT.json')
    frame_states = []
    raw = {d:[] for d in paired.DIRECTIONS}
    for v in sorted(b):
        old, current = a[v], b[v]
        assert old['queries']==current['queries'] and old['frame']<current['frame']
        u = truth(paired.live.subset_metadata('Dance',v),'Dance',v)
        past, now = u[:,old['columns']].any(1), u[:,current['columns']].any(1)
        frame_states.append(dict(video=v,early=old['frame'],late=current['frame'],earlier_support=int(past.sum()),
                                 later_support=int(now.sum()), gained=int((now & ~past).sum()),
                                 lost=int((past & ~now).sum())))
        for d in paired.DIRECTIONS:
            arguments = [
                (early_seal, old_budget, past),
                (new_seal, new_budget, now),
            ]
            snapshots = []
            for prediction,controls,y in arguments:
                p = prediction['units'][v][f'{d}/SPECIFIC']['presence']
                s = controls['units'][v][f'{d}/25/SINGLE_320']['presence']
                snapshots.append((y,np.asarray(p),np.asarray(s)))
            raw[d].append(snapshots)
    comparisons={}
    draws=np.random.RandomState(0).randint(25,size=(2000,25))
    for d, records in raw.items():
        y,p,s = np.asarray(records,float).transpose(2,0,1,3)
        y = y.astype(bool)
        stable = (y[:,0] == y[:,1])
        early = ((p[:,0]>=.5)==y[:,0])
        late = ((p[:,1]>=.5)==y[:,1])
        delta = average_precision(p.ravel(),y.ravel())-average_precision(s.ravel(),y.ravel())
        samples = [average_precision(p[ix].ravel(),y[ix].ravel())-average_precision(s[ix].ravel(),y[ix].ravel())
                   for ix in draws]
        comparisons[d]=dict(delta=delta,ci=np.quantile(samples,[.025,.975]).tolist(),
                            improved=int((stable & ~early & late).sum()),degraded=int((stable & early & ~late).sum()),
                            stable_labels=int(stable.sum()))
    run = paired.OUT/'before_GT.json'
    sealed=read(run)
    assert sealed['plan']==sha(later_plan)
    usage=Counter()
    entries=[]
    for file, digest in sorted(sealed['files'].items()):
        path=Path(file)
        assert sha(path)==digest
        r=read(path)
        assert not r['GT_open_attempts']
        if 'frozen' in r:
            entries.append(r)
        else:
            for arm,c in r['costs'].items():
                usage.update(c)
            usage.update(r['shared'])
    additional = dict(anchor_support=frame_states,paired_anchors=comparisons,parent_tape=sha(run),wall=sealed['wall'],
                      usage=usage,peak=max(r['frozen']['peak_allocated_bytes'] for r in entries),
                      cards=sorted(int(r['GPU']) for r in entries),new_visually_matching_inputs=True)
    dest=PUBLIC/(NAME+'.json')
    summary=read(dest)
    write(dest,dict(summary,replication=additional))
    dest=PUBLIC/(NAME+'.md')
    body=dest.read_text()
    title=(
        f'新增 25 个因果新帧，真实冻结前向 {usage["calls"]} 次，调度到封存 {sealed["wall"]:.2f} 秒，'
        f'A800 {additional["cards"]}，进程峰值 {additional["peak"]/1024**3:.3f} GiB。'
        f'视觉 token {usage["vision"]} 为四个实测臂总和。教师缓存命中 0。'
    )
    appendix=table(['方向','两时刻 AP 增益合并','原物理视频聚类 95% CI','同标签的查询','后时刻改善','后时刻下降'],
                   [[d,c['delta'],c['ci'],c['stable_labels'],c['improved'],c['degraded']] for d,c in comparisons.items()])
    anchors=table(['视频','早帧','后帧','早时刻有匹配查询','后时刻有匹配查询','新增支持','失去支持'],
                  [[x[k] for k in ('video','early','late','earlier_support','later_support','gained','lost')] for x in frame_states])
    body=body.replace('# 固定复核与反馈的首轮选址去偏','# 同预算选址去偏的跨时刻复验',1)
    body=body.replace('新增教师和 GPU 调用为 0。','同一批新封存答复供所有选址方法复用。')
    dest.write_text(body.rstrip()+'\n\n'+title+'\n\n'+appendix+'\n\n'+anchors+'\n',encoding='utf-8')
    print('REPLICATION',comparisons,usage, additional['cards'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('collect','generate','evaluate'))
    globals()[cli.parse_args().phase]()
