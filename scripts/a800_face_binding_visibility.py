"""Within-person, within-query comparison of natural repeat measurements."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from PIL import Image

from scripts.a800_face_query_allocation import EDGE,INPUT,PAIRS,cases,read,atomic_json,file_sha,subset_metadata,generation_guard
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table

ROOT = INPUT.parent/'face_binding_visibility_20261201'


def visible_area(box, width, height):
    xy = np.clip(box[:,:2],0,[width,height])
    end = np.clip(box[:,:2]+box[:,2:],0,[width,height])
    area = np.maximum(0,end-xy).prod(1)
    overlaps = np.maximum(0,np.minimum(end[:,None],end[None,:])-np.maximum(xy[:,None],xy[None,:])).prod(2)
    np.fill_diagonal(overlaps,0)
    return np.maximum(0,area-overlaps.max(1))


def prepare(c):
    guard = generation_guard()
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    d = EDGE/'RSI'/p/v
    md = subset_metadata(t,v)
    bank = md['videos'][v]
    qids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    src = file_sha(d/'actions.json')
    assert src==read(d/'sealed.json')['files']['actions.json']
    actions = read(d/'actions.json')
    obs = np.asarray(bank['observations'])
    boxes = np.array([line.split(',')[2:6] for line in bank['lines']],float)
    with Image.open(Path(bank['image_root'])/('%06d'%obs[:,0].min()+('.jpg' if t=='SportsMOT' else '.png'))) as im:
        width,height = im.size
    areas,tracks = {},defaultdict(list)
    for x in actions:
        f,tr = x['frame_id'],x['track_id']
        if f not in areas:
            j = np.flatnonzero(obs[:,0]==f)
            areas[f] = dict(zip(obs[j,1],visible_area(boxes[j],width,height),strict=True))
        tracks[qids[x['query_id']],tr].append([f,areas[f][tr],x['probability']])
    pairs = []
    for (q,tr),vs in tracks.items():
        for i in range(1,len(vs),2):
            assert vs[i-1][0]<vs[i][0]
            pairs.append([q,tr,vs[i-1],vs[i]])
    dest = ROOT/p/(v+'.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    assert not guard
    atomic_json(dest,dict(pairs=pairs,calls=len(actions),unpaired=sum(len(x)%2 for x in tracks.values()),source=src,gt_opens=0))
    return p+'/'+v,file_sha(dest)


def evaluate(c):
    from scripts.a800_face_delayed_diagnose import Truth
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    d = ROOT/p/(v+'.json')
    assert file_sha(d)==read(ROOT/'sealed.json')[p+'/'+v]
    data = read(d)
    truth = Truth(t,v)
    ans = Counter(calls=data['calls'],unpaired=data['unpaired'],pairs=len(data['pairs']))
    for q,tr,a,b in data['pairs']:
        if a[1]==b[1]:
            ans['ties']+=1
            continue
        low,high = sorted([a,b],key=lambda r:r[1])
        lo,hi = (tr in truth.matches(q,x[0]) for x in (low,high))
        ans['measured']+=1
        ans['brier_gain']+=(low[2]-lo)**2-(high[2]-hi)**2
        if hi==lo:
            ans['stable']+=1
            if (low[2]>.5)!=(high[2]>.5):
                ans['conflicts']+=1
                ans['clear_correct']+=int((high[2]>.5)==hi)
    return p+'/'+v,dict(ans)


def report():
    with ProcessPoolExecutor(7) as pool:
        units = dict(pool.map(evaluate,cases()))
    rows = []
    for p in PAIRS:
        groups = defaultdict(Counter)
        for key,z in units.items():
            pair,v = key.split('/')
            if pair==p:
                groups[v.rsplit('_c',1)[0]].update(z)
        s = Counter()
        for z in groups.values():
            s.update(z)
        assert s['calls']==2*s['pairs']+s['unpaired']
        ci = None
        informative_groups = sum(z['measured']>0 for z in groups.values())
        if p not in ('C2','C5') and informative_groups>1:
            a = np.array([[z['brier_gain'],z['measured']] for _,z in sorted(groups.items())])
            ix = np.random.RandomState(0).randint(len(a),size=(2000,len(a)))
            b,n = a[ix].sum(1).T
            ci = np.percentile(b[n>0]/n[n>0],[2.5,97.5])
        rows.append([p,informative_groups,*[s[k] for k in ('calls','pairs','unpaired','ties','measured','stable','conflicts','clear_correct')],
                     s['conflicts']-s['clear_correct'],s['brier_gain']/s['measured'] if s['measured'] else '—',
                     ', '.join('%.4f'%x for x in ci) if ci is not None else '—'])
    name = 'face_binding_visibility_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,units=units,input_seal=file_sha(ROOT/'sealed.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 同一人、同一句、不同可见面积下的实测误差',
        table(['方向','有可比较对的原视频','付费观察','不重叠对','未配对观察','面积相同','可比较对','GT不变','GT不变且回答翻转','较清楚者正确','较不清楚者正确','Brier改善','95%区间'],rows),
        '同帧其它框重合为可见性代理。每对各自使用当时真实 GT。报告自然复问频率，不能外推到尚未提问的身份。Sports 按原视频聚类，KITTI 四视频及只有一个有效原视频的方向只给点估计。',
        '[预登记](face_binding_visibility_protocol_20261201.md) · [逐视频充分统计量]('+name+'.json)'])+'\n')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        np.testing.assert_equal(visible_area(np.array([[0,0,4,4],[2,0,3,4],[-4,3,4,2]]),6,6),[8,4,0])
        with ProcessPoolExecutor(7) as pool:
            seals = dict(pool.map(prepare,cases()))
        atomic_json(ROOT/'sealed.json',seals)
    else:
        report()
