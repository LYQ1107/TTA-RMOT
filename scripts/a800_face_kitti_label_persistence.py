"""Post-seal KITTI label duration, with physical-ID and tracker-ID censuses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_family_nuisance as nuisance
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_road_motion import query_group

NAME='face_kitti_label_persistence_20261203'
OUT=nuisance.OUT.with_name(NAME)
gaze, read, write, sha=nuisance.gaze,nuisance.read,nuisance.write,nuisance.sha
LAGS=(1,2,4,8,16,32)
COUNTS=('tracks','whole','gaps','positive','visible','adjacent','up','down')
SCOPES=('ALL',*nuisance.FACTORS,'MOVING','STILL')
VIDEOS=('0005','0011','0013','0019')
PHYSICAL=Path('/data2/user/LocateMOT/data/refer_kitti_v2/labels_with_ids/image_02')
ARCHIVED=Path('/data2/user/FlexHook-TTA/results/runs/track_ranking_20261102/targets/KITTI-V2')


def seal():
    guard=gaze.generation_guard()
    seal=nuisance.OUT/'before_GT.json'
    old=read(seal)
    assert len(old['units'])==8 and not old['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in old['units'].items())
    data={}
    for v in VIDEOS:
        md=gaze.subset_metadata('KITTI-V2',v)
        expressions=[]
        for row in md['episodes']:
            text=row['query_text']
            k,flags=nuisance.semantics(text)
            motion,cat=query_group(text)
            assert cat==k
            scopes=['ALL',*[name for j,name in enumerate(nuisance.FACTORS) if flags&(1<<j)]]
            if motion in ('moving','still') and k and flags&1:
                scopes.append(motion.upper())
            expressions.append(dict(id=row['expression_id'],text=text,scopes=scopes,
                                    kind=k,frame_count=row['frame_count']))
        data[v]=expressions
    assert sum(map(len,data.values()))==862 and not guard
    write(OUT/'before_GT.json',dict(videos=data,origin=sha(seal),GT_open_attempts=0,
                                 prereg=sha(PUBLIC/(NAME+'_PROTOCOL.md'))))


def inventory(video):
    seen=defaultdict(list)
    pins={}
    for file in sorted((PHYSICAL/video).glob('*.txt')):
        f=int(file.stem)+1
        raw=file.read_text().splitlines()
        pins[str(file)]=sha(file)
        for line in raw:
            fields=line.split()
            assert len(fields)==6
            seen[int(fields[1])].append(f)
    assert seen and pins
    return seen,pins


def continuous(seen, positive):
    observed=np.asarray(seen,int)
    assert len(np.unique(observed))==len(observed)
    assert set(positive).issubset(seen)
    label=np.isin(observed,list(positive))
    assert label.any()
    discontinuity=np.flatnonzero(np.diff(observed)!=1)+1
    runs=np.split(label,discontinuity)
    totals=Counter(tracks=1,whole=int(label.all()),positive=int(label.sum()),visible=len(label))
    horizons={h:Counter() for h in LAGS}
    for x in runs:
        totals['adjacent']+=len(x)-1
        totals['up']+=int((~x[:-1]&x[1:]).sum())
        totals['down']+=int((x[:-1]&~x[1:]).sum())
        if x.any():
            first,last=np.flatnonzero(x)[[0,-1]]
            totals['gaps']+=int((x[first:last]&~x[first+1:last+1]).sum())
        for h,c in horizons.items():
            if len(x)<=h:
                continue
            past,now=x[:-h],x[h:]
            c.update(TP=int((past&now).sum()),FP=int((past&~now).sum()),FN=int((~past&now).sum()),
                     TN=int((~past&~now).sum()),pairs=len(past))
    return totals,horizons


def reference_checks():
    from flex_uda.a100.kitti_gt_restore import SOURCES

    checks,pins={},{}
    for video,h in SOURCES.items():
        file=ARCHIVED/video/'receipt.json'
        assert sha(file)==h,video
        pins[str(file)]=h
        for record in read(file)['GT_inputs']:
            path=Path(record['path'])
            assert path.name=='gt.txt' and path.parts[-3]==video
            checks[video,path.parts[-2]]=record['sha256']
    assert len(checks)==862
    return checks,pins


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_proxy_risk import truth

    plan=OUT/'before_GT.json'
    s=read(plan)
    assert not s['GT_open_attempts'] and s['origin']==sha(nuisance.OUT/'before_GT.json')
    checks,pins=reference_checks()
    gt=gt_root('KITTI-V2')/'gt_template'
    total=defaultdict(Counter)
    histories=defaultdict(lambda: {h:Counter() for h in LAGS})
    pair_overlaps=defaultdict(set)
    for v,rows in sorted(s['videos'].items()):
        md=gaze.subset_metadata('KITTI-V2',v)
        assert [x['id'] for x in rows]==[q['expression_id'] for q in md['episodes']]
        obs=np.asarray(md['videos'][v]['observations'])
        y=truth(md,'KITTI-V2',v)
        native,raw_pins=inventory(v)
        pins.update(raw_pins)
        tracked=defaultdict(list)
        for f,t in obs:
            tracked[int(t)].append(int(f)+1)
        for q,r in enumerate(rows):
            name=r['id']
            file=gt/v/name/'gt.txt'
            assert sha(file)==checks[v,name],f'Official GT hash changed for {v}/{name}'
            pins[str(file)]=checks[v,name]
            gt_rows=defaultdict(list)
            for line in file.read_text().splitlines():
                fields=line.split(',')
                frame,idx=(int(float(k)) for k in fields[:2])
                assert 1<=frame<=r['frame_count'] and int(float(fields[6]))==1
                assert frame in native.get(idx,()), f'Physical ID not aligned in {v}/{name}, frame {frame}'
                gt_rows[idx].append(frame)
                for key in ('MOVING','STILL'):
                    if key in r['scopes']:
                        pair_overlaps[v,r['kind'],key].add((idx,frame))
            match=defaultdict(list)
            for f,t in obs[y[q]]:
                match[int(t)].append(int(f)+1)
            for variant,index,targets in (('physical',native,gt_rows),('candidate',tracked,match)):
                for t,positive in targets.items():
                    c,hold=continuous(index[t],positive)
                    for scope in r['scopes']:
                        for loc in ('ALL',v):
                            k=variant,loc,scope
                            total[k].update(c)
                            for h,state in hold.items():
                                histories[k][h].update(state)
    intersections=[]
    for v in VIDEOS:
        for k in (1,2):
            a,b=(pair_overlaps[v,k,n] for n in ('MOVING','STILL'))
            intersections.append([v,k,len(a),len(b),len(a&b),len(a|b)])
    results=[]
    rows=[]
    for k,c in sorted(total.items()):
        totals={name:c[name] for name in COUNTS}
        shares=dict(whole=c['whole']/c['tracks'],coverage=c['positive']/c['visible'],
                    switches=(c['up']+c['down'])/max(1,c['adjacent']))
        results.append(dict(key=list(k),totals=totals,ratios=shares,hold=histories[k]))
        rows.append([*k,c['tracks'],shares['whole'],shares['coverage'],c['gaps'],c['up'],c['down'],
                     c['adjacent'],100*shares['switches']])
    horizons=[]
    for k,hist in sorted(histories.items()):
        if k[1]!='ALL':
            continue
        for lag,c in hist.items():
            denom=2*c['TP']+c['FP']+c['FN']
            horizons.append([k[0],k[2],lag,c['TP'],c['FP'],c['FN'],2*c['TP']/denom if denom else None,
                             c['pairs']/total[k]['visible']])
    write(PUBLIC/(NAME+'.json'),dict(before_GT=sha(plan),results=results,intersection=intersections,
                                    files=len(pins),teacher_new_calls=0))
    write(OUT/'offline_gt_inputs.json',dict(files=pins,before_GT=sha(plan)))
    body=[
        '# KITTI 指代标注的物理可见期与状态切换',
        '只读诊断。公式按曾经正例的查询–轨迹组合汇总，负期指同一物理 ID 仍可见。'
        '原 862 个指代模板全部通过 SHA256，逐行 GT ID 与原物理可见帧一致。'
        '记录预测轨迹的固定匹配视图，另核对其连续间隔。两套索引分别统计。',
        table(['索引','范围','语义族','曾命中轨迹对','全可见段均命中','帧命中占比','内部负段',
               '由负转正','由正转负','连续边','每百连续边切换'],
              rows),
        table(['索引','族','保持过去帧数','TP','FP','FN','F1','有效观察比例'],horizons),
        table(['录像','tracker 类别','动句框帧','静句框帧','重合框帧','并集框帧'],intersections),
        '过去真值保持是离线容量诊断，当前在线读出无法读取过去真值。'
        '语义族可重叠，动静查询并集也不假定恰好互补。四个视频全部 DEV，只报点估计。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    print('PHYSICAL', [x for x in rows if x[0:2]==['physical','ALL']],flush=True)


def contract():
    a,d=continuous([1,2,3,4,7,8,9],[1,3,7,8])
    assert a['gaps']==1 and a['up']==1 and a['down']==3 and a['adjacent']==5
    assert d[1]==Counter(TP=1,FP=3,FN=1,TN=0,pairs=5)
    assert d[4]['pairs']==0
    print('PASS physical gaps, within-segment transitions and no cross-gap hold',flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','seal','evaluate'))
    globals()[p.parse_args().phase]()
