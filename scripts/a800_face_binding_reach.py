"""HOTA ceilings for direct or scene-wide binding at the real acquisition clock."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

from scripts.a800_face_query_allocation import EDGE,INPUT,PAIRS,cases,read,atomic_json,file_sha,subset_metadata,generation_guard
from scripts.a800_face_shared_scene_report import PUBLIC,task
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_identity_edge_bound import episode,bounds,contract,gt_root
from scripts.a800_face_measurement_tables import table

OUT = INPUT.parent/'face_binding_reach_20261201'
MODES = ('EXACT_NOW','DIRECT_TRACK','SCENE_TRACK')


def masks(obs,nq,questions):
    fs = obs[:,0]
    tr,ids = np.unique(obs[:,1],return_inverse=True)
    locations = {tuple(r):i for i,r in enumerate(obs)}
    by_frame = {f:ids[fs==f] for f in set(r[0] for r in questions)}
    first = np.full((nq,len(tr)),fs.max()+1)
    scene = first.copy()
    now = np.zeros((nq,len(fs)),bool)
    for f,q,t in questions:
        i = locations[f,t]
        now[q,i] = True
        first[q,ids[i]] = min(first[q,ids[i]],f)
        j = by_frame[f]
        scene[q,j] = np.minimum(scene[q,j],f)
    direct,context = fs>=first[:,ids],fs>=scene[:,ids]
    assert not (now&~direct).any() and not (direct&~context).any()
    return np.stack((now,direct,context))


def prepare(c):
    guard = generation_guard()
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    d = EDGE/'RSI'/p/v
    md = subset_metadata(t,v)
    index = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    seal = read(d/'sealed.json')
    assert file_sha(d/'actions.json')==seal['files']['actions.json']
    qs = [(a['frame_id'],index[a['query_id']],a['track_id']) for a in read(d/'actions.json')]
    bits = masks(np.array(md['videos'][v]['observations']),len(index),qs)
    folder = OUT/p
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/(v+'.npz')
    np.savez_compressed(path,mask=np.packbits(bits.ravel()),shape=bits.shape)
    assert not guard
    return p+'/'+v,dict(sha=file_sha(path),source=file_sha(d/'sealed.json'),gt_opens=0)


def score(c):
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    path = OUT/p/(v+'.npz')
    assert file_sha(path)==read(OUT/'sealed.json')[p+'/'+v]['sha']
    with np.load(path) as data:
        shape = data['shape']
        free = np.unpackbits(data['mask'],count=int(np.prod(shape))).reshape(shape).astype(bool)
    d = Path(task(EDGE/'RSI'/p/v,'LEARNED')['folder'])
    md = subset_metadata(t,v)
    y = mask_from_seal(d,md)
    bank = md['videos'][v]
    raw = np.array([list(map(float,l.split(',')[:6])) for l in bank['lines']])
    fs = raw[:,0].astype(int)
    _,ids = np.unique(raw[:,1],return_inverse=True)
    boxes = np.vstack((raw[:,2:6],np.zeros(4)))
    nf = max(max(e['frame_count'] for e in md['episodes']),int(fs.max()))+1
    pad = np.full((nf,np.bincount(fs).max()),len(fs),int)
    for f in np.unique(fs):
        ix = np.flatnonzero(fs==f)
        pad[f,:len(ix)] = ix
    totals = np.zeros((3,3,2,19))
    official = read(d/'official_completion.json')
    n = 0
    for q,e in enumerate(md['episodes']):
        gt = gt_root(t)/'gt_template'/v/e['expression_id']/'gt.txt'
        refs = np.array([list(map(float,row.split(',')[:8])) for row in gt.read_text().splitlines() if row.strip()]).reshape(-1,8)
        for j in range(len(MODES)):
            s,g = episode(refs,fs,ids,boxes,pad,y[q],free[j,q])
            totals[j]+=s
        n+=g
    assert n==official['metrics']['GT_Dets'] and all(bounds(s)[1]+1e-7>=official['HOTA_unrounded'] for s in totals)
    return p+'/'+v,dict(stats=totals.tolist(),editable=free.sum((1,2)).tolist(),size=y.size)


def report():
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(score,cases()))
    official = read(PUBLIC/'face_query_allocation_full_20261201.json')['directions']
    rows = []
    for p in PAIRS:
        chosen = [r for k,r in units.items() if k.startswith(p+'/')]
        total = np.sum([r['stats'] for r in chosen],axis=0)
        pct = 100*np.sum([r['editable'] for r in chosen],axis=0)/sum(r['size'] for r in chosen)
        h = official[p]['metrics']
        for j,name in enumerate(MODES):
            upper = bounds(total[j])[1]
            rows.append([p,name,len(chosen),pct[j],h['LAST']['HOTA'],h['100_SINGLE']['HOTA'],upper,upper-h['100_SINGLE']['HOTA']])
    name = 'face_binding_reach_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,units=units,input_seal=file_sha(OUT/'sealed.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 真实付费时钟上的身份绑定可达范围',
        '【ORACLE，仅诊断】以下是乐观上界，逐方向保持可达区域以外的实际输出。达到该表中的数值还需要正确识人、确定人数和时间。',
        table(['方向','开放范围','视频','可变行%','原主动','满单框','官方口径HOTA上界','上界减满单框'],rows),
        '[运行前方案](face_binding_reach_protocol_20261201.md) · [充分统计量与散列]('+name+'.json)'])+'\n')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        contract()
        toy = masks(np.array([[1,10],[1,20],[2,20],[2,30],[3,10]]),1,[(1,0,10)])
        assert toy[:,0].tolist()==[[True,False,False,False,False],[True,False,False,False,True],[True,True,True,False,True]]
        with ProcessPoolExecutor(8) as pool:
            seals = dict(pool.map(prepare,cases()))
        atomic_json(OUT/'sealed.json',seals)
    else:
        report()
