"""Check how much immutable candidate output can be repaired after two earlier labeled looks."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

from scripts.a800_face_roster_choice_oracle import (OUT as MENU,STRICT,PAIRS,task,cohort,read,file_sha,atomic_json,
    subset_metadata,DONOR,donor,matrices,hota,seal_mask,oracle_evaluate,PUBLIC,table)
from scripts.a800_face_labeled_examples import OUT as EXAMPLES,EDGE,generation_guard
from scripts.a800_face_identity_edge_bound import episode,contract as metric_contract
from scripts.a100_mechanism_offline import gt_root

OUT=MENU.parent/'face_example_coverage_20261201'


def eligible(actions,frame,track):
    sides=[{},{}]
    for a in actions:
        p=a['probability'];t=a['frame_id'];i=a['track_id']
        if p>=.8 or p<=.2:
            side=sides[int(p<=.2)]
            side[i]=min(t,side.get(i,t))
    first=[sorted(s.items(),key=lambda x:(x[1],x[0]))[:3] for s in sides]
    earliest=np.full(len(track),np.iinfo(np.int64).max)
    for i,ti in first[0]:
        for j,tj in first[1]:
            if i!=j:
                ok=(track!=i)&(track!=j)
                earliest[ok]=np.minimum(earliest[ok],max(ti,tj))
    return frame>earliest


def contract():
    rng=np.random.RandomState(1)
    f=np.repeat(np.arange(12),6);tr=np.tile(np.arange(6),12)
    for _ in range(48):
        actions=[dict(frame_id=int(t),track_id=int(i),probability=float(p))
                 for t,i,p in zip(rng.randint(0,11,36),rng.randint(0,6,36),rng.rand(36))]
        expected=[]
        for t,i in zip(f,tr):
            past=[s for s in actions if s['frame_id']<t and s['track_id']!=i]
            pos={s['track_id'] for s in past if s['probability']>=.8}
            neg={s['track_id'] for s in past if s['probability']<=.2}
            expected.append(any(a!=b for a in pos for b in neg))
        np.testing.assert_array_equal(expected,eligible(actions,f,tr))


def pack(c):
    guard=generation_guard();p,v,t=c['pair'],c['evaluated_video'],c['target']
    md=subset_metadata(t,v);obs=np.asarray(md['videos'][v]['observations'])
    acts=EDGE/'RSI'/p/v/'actions.json';src=read(acts.parent/'sealed.json')
    assert not src['GT_open_attempts'] and src['files']['actions.json']==file_sha(acts)
    by=defaultdict(list)
    for a in read(acts):by[a['query_id']].append(a)
    masks=np.stack([eligible(by[e['expression_id']],obs[:,0],obs[:,1]) for e in md['episodes']])
    d=OUT/'reach'/p/v;d.mkdir(parents=True,exist_ok=True)
    f=d/'reach.npz';np.savez_compressed(f,eligible=masks)
    assert not guard
    atomic_json(d/'seal.json',dict(sha=file_sha(f),action=file_sha(acts),gt=len(guard),shape=list(masks.shape)))
    return str(d),file_sha(d/'seal.json')


def prepare():
    contract()
    with ProcessPoolExecutor(8) as pool:units=dict(pool.map(pack,cohort('full')))
    assert len(units)==148
    atomic_json(OUT/'before_GT.json',dict(units=units,prior= file_sha(EXAMPLES/'forecast_seal.json')))


def work(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=OUT/'reach'/p/v;assert read(OUT/'before_GT.json')['units'][str(d)]==file_sha(d/'seal.json')
    rc=read(d/'seal.json');assert rc['gt']==0 and rc['sha']==file_sha(d/'reach.npz')
    menu=MENU/'proposals'/p/v
    assert read(MENU/'sealed.json')['units'][str(menu)]==file_sha(menu/'seal.json')
    assert read(menu/'seal.json')['sha']==file_sha(menu/'masks.npz')
    with np.load(d/'reach.npz') as ar:reach=ar['eligible']
    with np.load(menu/'masks.npz') as ar:base=ar['a']
    assert base.shape==reach.shape
    md=subset_metadata(t,v);bank=md['videos'][v]
    raw=np.asarray([l.split(',')[:6] for l in bank['lines']],float)
    fs=raw[:,0].astype(int);_,ids=np.unique(raw[:,1],return_inverse=True)
    assert np.array_equal(np.array(bank['observations'])[:,0]+int(t=='KITTI-V2'),fs)
    nf=max(int(fs.max()),max(e['frame_count'] for e in md['episodes']))+1
    pad=np.full((nf,np.bincount(fs).max()),len(fs),int)
    for frame in np.unique(fs):
        i=np.flatnonzero(fs==frame);pad[frame,:len(i)]=i
    boxes=np.vstack((raw[:,2:6],np.zeros(4)))
    addr={line:i for i,line in enumerate(bank['lines'])}
    gold=DONOR/'oracle'/t/v;assert file_sha(gold/'predictions_seal.json')==donor()[str(gold)]['pred']
    ep={r['expression']:r for r in read(gold/'predictions_seal.json')['episodes']}
    exact=matrices(Path(task(STRICT/p/v,'STRICT')['folder']))
    upper=np.zeros((2,19));mask=base.copy();opens=0;raw_gt_rows=0
    for q,e in enumerate(md['episodes']):
        name=e['expression_id']
        f=gt_root(t)/'gt_template'/v/name/'gt.txt';opens+=1
        data=np.asarray([line.split(',')[:8] for line in f.read_text().splitlines() if line.strip()],float).reshape(-1,8)
        raw_gt_rows+=int(np.count_nonzero((data[:,6]!=0)&(data[:,7]==1)))
        if not reach[q].any():
            upper+=exact[v+'+'+name];continue
        stat,_=episode(data,fs,ids,boxes,pad,base[q],reach[q]);upper+=stat[1]
        line=ep[name];f=Path(line['prediction_path']);assert file_sha(f)==line['prediction_sha256']
        y=np.zeros(len(fs),bool);y[[addr[x] for x in f.read_text().splitlines()]]=True
        mask[q,reach[q]]=y[reach[q]]
    path=OUT/'oracle'/p/v
    seal_mask(path,md,mask.ravel(),target=t,model=PAIRS[p][0],method='PAIR_AVAILABLE',GT_open_attempts=opens,
         status='SEALED_ORACLE_AFTER_GT',extra=dict(offline_oracle_uses_GT=True,reach_sha=rc['sha']))
    atomic_json(path/'coverage.json',dict(queries=len(md['episodes']),reached_queries=int(reach.any(1).sum()),raw_gt_rows=raw_gt_rows,rows=int(reach.sum()),
         total=int(reach.size),changed=int((base!=mask).sum()),upper=upper.tolist()))
    return dict(pair=p,video=v,folder=str(path),method='PAIR_AVAILABLE',coverage=file_sha(path/'coverage.json'),
                sha=file_sha(path/'predictions_seal.json'))


def generate():
    metric_contract()
    with ProcessPoolExecutor(10) as pool:tasks=list(pool.map(work,cohort('full')))
    atomic_json(OUT/'oracle_seal.json',dict(tasks=tasks,source=file_sha(OUT/'before_GT.json')))


def evaluate(t):
    folder=Path(t['folder'])
    assert file_sha(folder/'predictions_seal.json')==t['sha']
    assert file_sha(folder/'coverage.json')==t['coverage']
    oracle_evaluate(t)
    path=folder/'official_completion.json';stat=read(path)
    assert int(stat['metrics']['GT_Dets'])==read(folder/'coverage.json')['raw_gt_rows']
    return str(folder),file_sha(path)


def official():
    tasks=read(OUT/'oracle_seal.json')['tasks']
    with ProcessPoolExecutor(14) as pool:done=dict(pool.map(evaluate,tasks))
    atomic_json(OUT/'official.json',dict(units=done,source=file_sha(OUT/'oracle_seal.json')))


def report():
    finished=read(OUT/'official.json');oracle=read(OUT/'oracle_seal.json')
    assert finished['source']==file_sha(OUT/'oracle_seal.json')
    rows=[];ref=read(PUBLIC/'face_roster_choice_20261201.json')['directions']
    data={}
    for p in PAIRS:
        exact=np.zeros((2,19));upper=np.zeros((2,19));counts=np.zeros(5,np.int64)
        for t in oracle['tasks']:
            if t['pair']!=p:continue
            f=Path(t['folder']);assert file_sha(f/'coverage.json')==t['coverage'] and file_sha(f/'official_completion.json')==finished['units'][str(f)]
            r=read(f/'coverage.json');upper+=np.array(r['upper']);exact+=sum(matrices(f).values())
            counts+=[r[k] for k in ('reached_queries','queries','rows','total','changed')]
        h=ref[p];w=hota(exact);u=hota(upper);assert w<=u+1e-7 and h['parent']<=u+1e-7
        rows.append([p,*counts[:2].tolist(),float(counts[2]/counts[3]),h['parent'],w,u,u-h['full_single']])
        data[p]=dict(counts=counts.tolist(),witness=w,upper=u,gap=u-h['full_single'])
    vals=np.array([r[4:] for r in rows]).mean(0)
    rows.append(['六向均值','','','',*vals.tolist()])
    name='face_example_coverage_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=data,rows=rows,source=file_sha(OUT/'official.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 同句有正反参照时任意改正成员的上界',
        '【GT，仅诊断】参照必须来自当前视频更早的付费回答，当前人与两个参照各有独立 ID。只要具备条件，即允许对所有后续候选任意修复成员，因而比每次都调用教师更宽松。其它观测固定。',
        table(['方向','可改表达','总表达','可改候选行占比','父 HOTA','可构造 HOTA','上界 HOTA','上界减满预算单框'],rows),
        '可构造列保留不可改成员，对其余成员输出 IoU≥0.5 的固定候选一对一真值，再作官方 19 阈值 TrackEval。每条完全锁定表达贡献父预测的精确充分统计。生成可改位置时 GT 打开零次。这项诊断只约束要求同句正反证据的方案。[实际冻结教师效果](face_labeled_examples_20261201.md) · [机器表](face_example_coverage_20261201.json)'])+'\n')


if __name__=='__main__':globals()[sys.argv[1]]()
