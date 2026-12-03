"""Ask whether other players' kit colors can independently refute a paid match."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from flex_uda.active.chromatic_evidence import observe
from flex_uda.active.foveated_closed_form_core import _V4_COLOR_MAP
from flex_uda.a100.runtime import relocate
from scripts import a800_face_sports_uniform_partition as global_palette
from scripts import a800_face_colour_ownership as prior

NAME = 'face_sports_palette_loto_20261203'
OUT = prior.OUT.with_name(NAME)
gaze, read, sha, write, pilot = prior.gaze, prior.read, prior.sha, prior.write, prior.pilot
TARGET = 'SportsMOT'
ARMS = ('INCLUDE','LOTO')


def read_palette(peers, candidate, bin_id):
    groups = global_palette.partition(peers)
    if groups is None:
        return dict(sign=0,reason='missing_groups', peers=len(peers))
    groups,_,means = groups
    sizes = np.bincount(groups,minlength=2)
    transformed = np.column_stack((np.sqrt(peers[:,:9]),peers[:,9]))
    centers = np.stack([transformed[groups==j].mean(0) for j in range(2)])
    point = np.r_[np.sqrt(candidate[:9]),candidate[9]]
    distance = np.square(centers-point).sum(1)
    separation = float(abs(distance[0]-distance[1])/max(distance.sum(),1e-9))
    selected = int(distance.argmin())
    hues = means[:,bin_id]
    result = dict(sign=0,reason='ambiguous',peers=len(peers),group=selected,groups=sizes.tolist(),
                  confidence=separation,color=hues.tolist(),own=float(candidate[bin_id]),prototype=centers.tolist())
    if separation>=.35 and np.ptp(hues)>=.12 and hues.max()>=.20:
        positive = selected==int(hues.argmax())
        sufficient = candidate[bin_id]>=.20 if positive else candidate[bin_id]<=.12
        if sufficient:
            result.update(sign=1 if positive else -1,reason='resolved',rank=float(hues[selected]))
        else:
            result['reason']='candidate_color_conflict'
    return result


def contract():
    peers = np.zeros((6,10))
    peers[:3,3]=.9
    peers[3:,4]=.9
    peers[:3,9]=.8
    peers[3:,9]=.2
    assert read_palette(peers,peers[3],3)['sign']==-1
    assert read_palette(peers,peers[0],3)['sign']==1
    assert read_palette(peers[3:],peers[0],3)['sign']==0
    pooled = .5*(peers[0]+peers[3])
    assert read_palette(peers,pooled,3)['sign']==0
    print('PASS held-candidate class prediction, ambiguity and missing scene groups',flush=True)


def unit(item):
    guard = gaze.generation_guard()
    p,h = item
    f = Path(p)
    assert sha(f)==h
    prior_unit = read(f)
    assert not prior_unit['GT_open_attempts'] and prior_unit['target']==TARGET
    v = prior_unit['video']
    bank = gaze.subset_metadata(TARGET,v)['videos'][v]
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([line.split(',')[2:6] for line in bank['lines']],float)
    by_frame = gaze.by_frame(obs)
    root = relocate(bank['image_root'])
    rows = []
    started = perf_counter()
    exposures = set()

    @lru_cache(maxsize=8)
    def frame(t):
        path = root/f'{t:06d}.jpg'
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'))
        exposures.add(t)
        ix = by_frame[t]
        features = observe(rgb,boxes[ix])
        return ix,features,sha(path)

    for r in prior_unit['rows']:
        row = r['archived']
        part = row['part']
        assert part in ('upper','lower')
        color = _V4_COLOR_MAP[row['color']]
        track = row['track']
        answer = {}
        for arm in ARMS:
            answer[arm] = []
        for t,h0 in zip(row['frames'],row['image_sha'],strict=True):
            assert t<=row['frame']
            indices,hist,digest = frame(t)
            assert h0==digest
            by_track = {}
            for i,region in zip(indices,hist,strict=True):
                if part=='lower':
                    region = region[[1,0,2,3]]
                value = global_palette.distribution(region)
                if value is not None:
                    by_track[int(obs[i,1])] = value
            for arm in ARMS:
                if track not in by_track:
                    state = dict(sign=0,reason='no_candidate_pixels',peers=len(by_track))
                else:
                    others = [feat for tr,feat in by_track.items() if arm=='INCLUDE' or tr!=track]
                    peers = np.asarray(others).reshape(-1,10)
                    state = read_palette(peers,by_track[track],color)
                answer[arm].append(dict(state,frame=t,image_sha=digest))
        row_metrics = dict(RAW=dict(rank=row['median'],veto=row['remove'],resolved=True))
        for arm in ARMS:
            states = answer[arm]
            complete = all(s['sign']!=0 for s in states)
            row_metrics[arm] = dict(rank=float(np.median([s['rank'] for s in states])) if complete else row['median'],
                                    veto=bool(complete and all(s['sign']<0 for s in states)),resolved=complete)
        rows.append(dict(archived=row,directions=r['directions'],metrics=row_metrics,frames=answer))
    assert not guard
    dest = OUT/(v+'.json')
    write(dest,dict(video=v,rows=rows,previous=p,previous_sha=h,GT_open_attempts=len(guard),
                    exposures=len(exposures),wall=perf_counter()-started))
    return str(dest),sha(dest)


def generate():
    guard = gaze.generation_guard()
    contract()
    source = prior.OUT/'before_GT.json'
    seal = read(source)
    assert not seal['GT_open_attempts']
    pairs = [(p,h) for p,h in seal['units'].items() if Path(p).parent.name==TARGET]
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(unit,pairs))
    assert len(units)==45 and not guard
    write(OUT/'before_GT.json',dict(units=units,source=sha(source),GT_open_attempts=0,wall=perf_counter()-start))
    print('SEALED fixed-frame INCLUDE and LOTO palettes',flush=True)


def offline(item):
    from scripts.a800_face_proxy_risk import truth

    p,h = item
    path = Path(p)
    assert sha(path)==h
    z = read(path)
    assert not z['GT_open_attempts'] and sha(Path(z['previous']))==z['previous_sha']
    v = z['video']
    md = gaze.subset_metadata(TARGET,v)
    qs = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    cells = {tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    y = truth(md,TARGET,v) if z['rows'] else None
    for r in z['rows']:
        a = r['archived']
        r.update(gt=bool(y[qs[a['query']],cells[a['frame'],a['track']]]),video=v,
                 recording=pilot.recording(v),color=a['color'],part=a['part'],teacher=a['teacher'])
    return z


def summarize(rows):
    from scripts.a800_face_chroma_holdout import grouped_auc, bootstrap

    y = np.asarray([r['gt'] for r in rows],bool)
    modes = {}
    for arm in ('RAW',*ARMS):
        remove = np.asarray([r['metrics'][arm]['veto'] for r in rows],bool)
        transformed = [dict(r,current=r['archived']['current'],saturation=r['archived']['saturation'],
                            median=r['metrics'][arm]['rank']) for r in rows]
        within = grouped_auc(transformed)
        comparison = [dict(r,teacher=r['metrics']['RAW']['rank']) for r in transformed]
        modes[arm] = dict(veto_true=int((remove&y).sum()),veto_false=int((remove&~y).sum()),
                          covered=sum(r['metrics'][arm]['resolved'] for r in rows),
                          auc=prior.prior.parent.auc(y,[r['median'] for r in transformed]),
                          within=within['auc']['median'],pairs=within['pairs'],
                          ci95=bootstrap(comparison,TARGET))
    return dict(rows=len(rows),positive=int(y.sum()),negative=int((~y).sum()),modes=modes)


def evaluate():
    file = OUT/'before_GT.json'
    z = read(file)
    assert z['source']==sha(prior.OUT/'before_GT.json') and not z['GT_open_attempts']
    with ProcessPoolExecutor(10) as pool:
        items = list(pool.map(offline,z['units'].items()))
    rows = [r for x in items for r in x['rows']]
    summary = summarize(rows)
    assert summary['rows']==161 and summary['positive']==133 and summary['negative']==28
    assert len(items)==45
    baseline,include,loto = [summary['modes'][a] for a in ('RAW',*ARMS)]
    passed = (loto['veto_false']/summary['negative']>=.2 and loto['veto_true']/summary['positive']<=.02
              and loto['veto_false']>baseline['veto_false'] and loto['within']>=include['within'])
    raw = Counter()
    for r in rows:
        for a,states in r['frames'].items():
            raw.update((a,s['reason']) for s in states)
    by_reason = {a:{k:v for (arm,k),v in raw.items() if arm==a} for a in ARMS}
    report = pilot.PUBLIC/NAME
    table = [[a,*[m[k] for k in ('covered','veto_true','veto_false','auc','within','pairs','ci95')]]
             for a,m in summary['modes'].items()]
    write(report.with_suffix('.json'),dict(summary=summary,passed=passed,counts=by_reason,GT_open_attempts=0,
                                          exposures=sum(r['exposures'] for r in items),wall=z['wall'],source=sha(file)))
    report.with_suffix('.md').write_text('\n\n'.join((
        '# 留轨队服参照',
        f'固定 161 个 SportsMOT 高置信候选，含 133 个真匹配、28 个误肯定。'
        f'重用原三帧、原颜色表及原阈值。去除当前候选后重新分组。进入跟踪验证：{passed}。',
        pilot.table(['方法','完整证据','删真','删假','AUROC','录像及色相部位组内AUROC','组内对数','较原色相95% CI'],table),
        pilot.table(['方法','通过','分组缺失','场景歧义','候选颜色冲突','无候选像素'],
                    [[a,*[d.get(k,0) for k in ('resolved','missing_groups','ambiguous','candidate_color_conflict',
                                                'no_candidate_pixels')]] for a,d in by_reason.items()]),
        f'实际读取 {sum(r["exposures"] for r in items)} 个物理帧，封存墙钟 {z["wall"]:.3f} 秒。'
        '生成 GT 打开 0、无新增教师和 GPU。先封存参照和决策，再独立读取匹配标签。'
        '正式整集 HOTA 保持此前官评。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ))+'\n',encoding='utf-8')
    print(dict(summary=summary,passed=passed,counts=by_reason),flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[ap.parse_args().phase]()
