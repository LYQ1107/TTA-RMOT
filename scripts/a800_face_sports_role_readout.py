"""Test protected SportsMOT role rankings without changing counts or IDs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_kitti_motion_witness as context
from scripts import a800_face_sports_role_history as role
from scripts.a800_face_causal_count_transport import native_scores
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_kitti_crossfit import direct_cells
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_rank_graph import hota
from scripts.a800_face_paired_live import recording

NAME = 'face_sports_role_readout_20261202'
OUT = role.OUT.with_name(NAME)
REPORT = role.PUBLIC/NAME
gaze,sha,read,write = context.gaze,context.sha,context.read,context.write
ARMS = ('CURRENT','HISTORY','FUSED','WRONG')
SPORTS = ('C3','C4')


def readout(obs,base,fixed,evidence,source,roles):
    arms = {m:base.copy() for m in ARMS}
    changed = Counter()
    for ix in gaze.by_frame(obs).values():
        for q,(_,side) in roles.items():
            mutable = ix[~fixed[q,ix]]
            k = int(base[q,mutable].sum())
            if k<=0 or k==len(mutable):
                continue
            now,past = evidence[:2,mutable]
            current = side*now if side else abs(now)
            previous = side*past if side else abs(past)
            fused = rankdata(current)+rankdata(source[q,mutable])
            for mode,value in zip(ARMS,(current,previous,fused,-current),strict=True):
                choice = mutable[np.lexsort((obs[mutable,1],-value))[:k]]
                arms[mode][q,mutable] = False
                arms[mode][q,choice] = True
                changed[mode]+=int((~base[q,choice]).sum())
    return arms,changed


def contract():
    obs = np.array([[1,1],[1,2],[1,3],[2,1],[2,2],[2,3]])
    base = np.array([[False,True,False,False,True,False],[True,False,False,True,False,False]])
    fixed = np.zeros_like(base)
    fixed[1,0]=True
    source = np.zeros_like(base,dtype=float)
    xyz = np.array([[-1,0,1,-1,0,1]]*3,dtype=float)
    wanted = {0:('libero',-1),1:('goalkeeper',0)}
    a,counts = readout(obs,base,fixed,xyz,source,wanted)
    assert a['CURRENT'][0,0] and a['WRONG'][0,2] and a['CURRENT'][1,0]
    assert counts['CURRENT']==2
    for m,v in a.items():
        assert np.array_equal(v[:,:3],readout(obs[:3],base[:,:3],fixed[:,:3],xyz[:,:3],source[:,:3],wanted)[0][m])
        assert np.array_equal(v.reshape(2,2,3).sum(-1),base.reshape(2,2,3).sum(-1))
    print('PASS one-for-one role swaps, original ID ties, protection and prefix',flush=True)


def one(task):
    guard = gaze.generation_guard()
    d,v = task['pair'],task['video']
    independent = context.swap.INDEPENDENT
    receipt = independent/'units'/d/v/'sealed.json'
    assert sha(receipt)==read(independent/'before_GT.json')['units'][str(receipt.parent)]
    r = read(receipt)
    assert not r['GT_open_attempts'] and r['task']==task
    ledger = role.OUT/'before_GT.json'
    rs = read(ledger)
    assert not rs['gt']
    pin = rs['videos'][v]
    if pin is None:
        assert not guard
        return dict(pair=d,video=v,parent=dict(task,method='PARENT'),tasks=[],roles={},GT_open_attempts=0)
    folder = role.OUT/v
    assert sha(folder/'sealed.json')==pin
    evidence = read(folder/'sealed.json')
    assert not evidence['gt'] and sha(folder/'evidence.npz')==evidence['sha']
    with np.load(folder/'evidence.npz') as z:
        loc = z['scores']
    qroles = {int(q):x for q,x in evidence['roles'].items()}
    md = gaze.subset_metadata(role.TARGET,v)
    obs = np.asarray(md['videos'][v]['observations'])
    order = native_scores(d,v,md)
    qids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    base = gaze.mask_from_seal(Path(task['folder']),md)
    book = Path(r['book'])
    assert sha(book)==r['answers_sha']
    paid = defaultdict(list)
    for a in read(book):
        paid[qids[a['query_id']],a['track_id']].append((a['frame_id'],a['probability']))
    fixed = direct_cells(obs,len(qids),paid)
    choices,changes = readout(obs,base,fixed,loc,order,qroles)
    prefix = obs[:,0]<=evidence['prefix']
    local = readout(obs[prefix],base[:,prefix],fixed[:,prefix],loc[:,prefix],order[:,prefix],qroles)[0]
    tasks = []
    target = OUT/'units'/d/v
    for arm,x in choices.items():
        np.testing.assert_array_equal(x[:,prefix],local[arm])
        np.testing.assert_array_equal(x[fixed],base[fixed])
        keep = sorted(set(range(len(qids)))-qroles.keys())
        np.testing.assert_array_equal(x[keep],base[keep])
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(x[:,cols].sum(1),base[:,cols].sum(1))
        p=target/arm
        gaze.seal_mask(p,md,x.ravel(),target=role.TARGET,model=gaze.PAIRS[d][0],
                       method=arm,GT_open_attempts=len(guard))
        gaze.verify_predictions(p)
        tasks.append(dict(pair=d,video=v,method=arm,folder=str(p)))
    assert not guard
    roles = {md['episodes'][q]['expression_id']:labels[0] for q,labels in qroles.items()}
    return dict(pair=d,video=v,parent=dict(task,method='PARENT'),tasks=tasks,roles=roles,changes=changes,
                GT_open_attempts=0)


def generate():
    guard = gaze.generation_guard()
    inp = context.swap.INDEPENDENT/'before_GT.json'
    master = read(inp)
    assert not master['GT_open_attempts']
    active = [r for r in master['tasks'] if r['pair'] in SPORTS]
    assert len(active)==90
    dst = OUT/'before_GT.json'
    if dst.is_file():
        prior = read(dst)
        assert not prior['GT_open_attempts'] and prior['parent_sha']==sha(inp)
        data = prior['rows']
        assert [r['parent'] for r in data]==[dict(t,method='PARENT') for t in active]
        for r in data:
            for t in r['tasks']:
                gaze.verify_predictions(Path(t['folder']))
    else:
        with ProcessPoolExecutor(10) as pool:
            data = list(pool.map(one,active))
    tasks = [t for r in data for t in r['tasks']]
    assert not guard and sum(len(s['roles']) for s in data)==74
    units = {}
    for r in data:
        folder = OUT/'units'/r['pair']/r['video']
        folder.mkdir(parents=True,exist_ok=True)
        receipt = folder/'sealed.json'
        write(receipt,r)
        units[str(folder)] = sha(receipt)
    write(dst,dict(rows=data,units=units,tasks=tasks,parent_sha=sha(inp),GT_open_attempts=0))
    print(len(tasks),'edited mode/video units sealed',flush=True)


def role_meters(t,roles):
    # Use official episode TP, FP, FN and AssA at all 19 thresholds.
    import csv
    p = Path(t['folder'])
    f = p/'results'/'pedestrian_detailed.csv'
    with f.open() as stream:
        records = list(csv.DictReader(stream))
    fields = ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')
    wanted = {f"{t['video']}+{Path(x).stem}" for x in roles}
    group = [x for x in records if x['seq'] in wanted]
    assert len(group)==len(wanted),(next(iter(roles),''),[x['seq'] for x in records[:2]])
    value = np.array([[[float(x[f'{k}___{t}']) for t in range(5,100,5)] for k in fields] for x in group])
    tp,fp,fn,assa = value.transpose(1,0,2)
    return np.array([tp.sum(0),fp.sum(0),fn.sum(0),(tp*assa).sum(0)])


def hota_sums(raw):
    return np.stack((raw[...,3,:],raw[...,:3,:].sum(-2)),axis=-2)


def evaluate():
    p = OUT/'before_GT.json'
    manifest = read(p)
    assert not manifest['GT_open_attempts']
    official = gaze.official_part(p,OUT/'official.json')['official']
    detail,score,flags = [],{},{}
    for d in SPORTS:
        arm_group = [x for x in manifest['rows'] if x['pair']==d]
        selected = [x for x in arm_group if x['roles']]
        assert len(arm_group)==45 and sum(len(u['roles']) for u in selected)==37
        modes = {}
        history = {}
        packed = defaultdict(lambda:defaultdict(lambda:np.zeros((4,19))))
        for arm in ('PARENT',*ARMS):
            tasks = [next((t for t in r['tasks'] if t['method']==arm),r['parent']) for r in arm_group]
            values,_,error=result(tasks)
            assert error==0
            modes[arm]=values
            for row,t in zip(arm_group,tasks,strict=True):
                if not row['roles']:
                    continue
                metric = role_meters(t,row['roles'])
                packed[arm][recording(row['video'])]+=metric
            raw = sum(packed[arm].values())
            tp,fp,fn,association = raw
            history[arm] = dict(HOTA=float(hota(hota_sums(raw))),
                                DetA=float(100*np.mean(tp/np.maximum(tp+fp+fn,1))),
                                AssA=float(100*np.mean(association/np.maximum(tp,1))),
                                TP50=int(tp[9]),FP50=int(fp[9]))
        keys = sorted(packed['PARENT'])
        rng = np.random.RandomState(0).randint(len(keys),size=(2000,len(keys)))
        ref=np.stack([packed['PARENT'][k] for k in keys])[rng].sum(1)
        diffs={}
        for arm in ('PARENT',*ARMS):
            estimates=np.stack([packed[arm][k] for k in keys])[rng].sum(1)
            ci=np.quantile(hota(hota_sums(estimates))-hota(hota_sums(ref)),[.025,.975])
            diffs[arm]=ci.tolist()
            shift=modes[arm]['HOTA']-modes['PARENT']['HOTA']
            count=sum(x['changes'].get(arm,0) for x in selected)
            detail.append([d,arm,modes[arm]['HOTA'],shift,*[modes[arm][k] for k in ('DetA','AssA','TP50','FP50')],
                           *history[arm].values(),history[arm]['HOTA']-history['PARENT']['HOTA'],
                           f'[{ci[0]:+.6f}, {ci[1]:+.6f}]',count])
        flags[d]=(modes['FUSED']['HOTA']>modes['PARENT']['HOTA'] and
                  history['FUSED']['HOTA']>max(history['PARENT']['HOTA'],history['WRONG']['HOTA']) and diffs['FUSED'][0]>0)
        score[d]=dict(full=modes,role=history,confidence=diffs,clusters=len(keys))
    write(REPORT.with_suffix('.json'),dict(scores=score,flags=flags,all_pass=all(flags.values()),official=official,
            source=sha(p),GT_open_attempts=0,new_calls=0,new_GPU=0))
    REPORT.with_suffix('.md').write_text(
        '# SportsMOT 专项角色的固定人数读出\n\n'+
        f"两向同时满足晋级条件{'是' if all(flags.values()) else '否'}。全 90 个方向–剪辑单元、每方向 466 表达。\n\n"+
        table(['方向','读出','全 HOTA','全差','全 DetA','全 AssA','全 TP50','全 FP50',
               '角色 HOTA','角色 DetA','角色 AssA','角色 TP50','角色 FP50','角色差','角色配对 95% CI','换位'],detail)+
        '\n\n全部名单逐帧逐句同人数，直接回答保持，生成 GT 打开和实际教师调用新增均为零。'
        '专项区间按原始录像聚类，种子 0、2,000 次。所有数据为 DEV。 [预登记](face_sports_role_readout_20261202_PROTOCOL.md)\n',
        encoding='utf-8')
    print('gates',flags,detail,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
