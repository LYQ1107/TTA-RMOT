"""HOTA upper limits with membership frozen outside actually measured identity pairs."""
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import numpy as np

from scripts.a100_mechanism_offline import gt_root
from scripts.a800_face_identity_edge import OUT, PAIRS, cases as all_cases, panel, sample, study, sports_cases, read, atomic_json, file_sha, subset_metadata
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table

ALPHAS=np.arange(1,20)/20
NAME='face_identity_edge_bound_20261201'


def support(obs,events,nq):
    refs={(int(f),int(t)):j for j,(f,t) in enumerate(obs)}
    active=np.zeros((nq,len(obs)),bool)
    for e in events:
        q,a,b=e['key']
        f=e['end']
        assert (f,a) in refs and (f,b) in refs
        while (f,a) in refs and (f,b) in refs:
            active[q,[refs[f,a],refs[f,b]]]=True
            f+=1
    return active


def episode(raw,frames,ids,boxes,pad,base,free):
    gt=raw[(raw[:,6]!=0)&(raw[:,7]==1)]
    ignored=raw[(raw[:,6]==0)|(raw[:,7]!=1)]
    nframe=len(pad)
    ignore=np.bincount(ignored[:,0].astype(int),minlength=nframe)
    gframes=gt[:,0].astype(int)
    gt_count=np.bincount(gframes,minlength=nframe)
    result=np.zeros((3,2,19))
    if len(gt):
        _,gid=np.unique(gt[:,1],return_inverse=True)
        gfreq=np.bincount(gid)
        assert len(set(zip(gframes,gid)))==len(gt)
        selected=pad[gframes]
        cb=boxes[selected]
        xy=gt[:,None,2:4]
        wh=gt[:,None,4:6]
        inter=np.maximum(0,np.minimum(xy+wh,cb[:,:,:2]+cb[:,:,2:])-np.maximum(xy,cb[:,:,:2])).prod(2)
        iou=inter/np.maximum(1e-30,wh.prod(2)+cb[:,:,2:].prod(2)-inter)
        row,col=np.nonzero(iou>=ALPHAS[0]-1e-9)
        obs=selected[row,col]
        overlap=iou[row,col]
    for mode,editable in enumerate((np.zeros_like(free),free,np.ones_like(free))):
        locked=base&~editable
        possible=base|editable
        forced=np.bincount(frames[locked],minlength=nframe)
        safe=locked&(ignore[frames]==0)
        lower=np.bincount(ids[safe],minlength=int(ids.max()+1))
        for ai,alpha in enumerate(ALPHAS):
            can_match=np.zeros(len(frames),bool)
            if len(gt):
                take=(overlap>=alpha-1e-9)&possible[obs]
                r,j=row[take],obs[take]
                if len(j):
                    pair=gid[r]*len(lower)+ids[j]
                    d=np.bincount(pair)[pair]
                    fraction=d/(gfreq[gid[r]]+np.maximum(0,lower[ids[j]]-d))
                    by_gt=np.zeros(len(gt))
                    by_pred=np.zeros(len(frames))
                    np.maximum.at(by_gt,r,fraction)
                    np.maximum.at(by_pred,j,fraction)
                    result[mode,0,ai]=min(by_pred.sum(),by_gt.sum())
                    can_match[j]=True
            count=np.bincount(frames[locked&can_match],minlength=nframe)
            unavoidable=np.maximum(0,forced-np.minimum(count,gt_count)-ignore)
            result[mode,1,ai]=len(gt)+unavoidable.sum()
    return result,len(gt)


def bounds(stats):
    return (100*np.sqrt(np.minimum(1,stats[:,0]/np.maximum(stats[:,1],1))).mean(1)).tolist()


def contract():
    fs=np.array([1,1,2,2])
    ids=np.array([0,1,0,1])
    boxes=np.array([[0,0,2,2],[8,9,1,1]]*2+[[0,0,0,0]])
    pad=np.array([[4,4],[0,1],[2,3]])
    raw=np.array([[t,0,0,0,2,2,1,1] for t in (1,2)])
    stats,_=episode(raw,fs,ids,boxes,pad,np.array([0,1,1,0],bool),np.array([1,0,0,0],bool))
    np.testing.assert_allclose(bounds(stats),100*np.sqrt([.5/3,2/3,1]))
    obs=np.array([[1,1],[1,2],[2,1],[3,1],[3,2]])
    assert support(obs,[dict(key=(0,1,2),end=1)],1).tolist()==[[True,True,False,False,False]]


def one(c):
    p,v=c['pair'],c['evaluated_video']
    folder=OUT/'RSI'/p/v
    md=subset_metadata(c['target'],v)
    base=mask_from_seal(folder/'BASE',md)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    editable=support(obs,read(folder/'events.json'),len(base))
    for m in ('RANK','LEARNED','FIXED','MEMBERS','LEARNED_RANK'):
        bits=mask_from_seal(folder/m,md)
        assert not np.any((bits!=base)&~editable)
    raw=np.array([list(map(float,l.split(',')[:6])) for l in bank['lines']])
    fs=raw[:,0].astype(int)
    _,ids=np.unique(raw[:,1],return_inverse=True)
    boxes=np.vstack((raw[:,2:6],np.zeros(4)))
    nf=max(max(e['frame_count'] for e in md['episodes']),int(fs.max()))+1
    pad=np.full((nf,np.bincount(fs).max()),len(fs),int)
    for f in np.unique(fs):
        idx=np.flatnonzero(fs==f)
        pad[f,:len(idx)]=idx
    totals=np.zeros((3,2,19))
    G=0
    for q,e in enumerate(md['episodes']):
        gtfile=gt_root(c['target'])/'gt_template'/v/e['expression_id']/'gt.txt'
        arr=np.array([list(map(float,line.split(',')[:8])) for line in gtfile.read_text().splitlines() if line.strip()]).reshape(-1,8)
        s,g=episode(arr,fs,ids,boxes,pad,base[q],editable[q])
        totals+=s
        G+=g
    scores=bounds(totals)
    actual=read(folder/'BASE/official_completion.json')
    assert G==int(actual['metrics']['GT_Dets'])
    assert scores[0]+1e-7>=actual['HOTA_unrounded'] and scores[0]<=scores[1]+1e-7 and scores[1]<=scores[2]+1e-7
    for m in ('LEARNED','RANK','FIXED','MEMBERS','LEARNED_RANK'):
        assert scores[1]+1e-7>=read(folder/m/'official_completion.json')['HOTA_unrounded']
    return p+'/'+v,dict(stats=totals.tolist(),bounds=scores,GT=G,editable=int(editable.sum()),opportunities=int(base.size))


def main():
    contract()
    full='--full' in sys.argv
    master_name='full_before_eval' if full else 'before_eval'
    master=read(OUT/(master_name+'.json'))
    assert all(file_sha(Path(path)/'sealed.json')==h for path,h in master['units'].items())
    if full:
        results={('全量/'+k):dict(metrics=v['official']) for k,v in read(PUBLIC/'face_identity_edge_full_20261201.json')['results'].items()}
        old=read(PUBLIC/(NAME+'.json'))['units']
        data=[c for c in all_cases() if c['pair']+'/'+c['evaluated_video'] not in old]
        scopes=[('全量',all_cases(),PAIRS)]
    else:
        results=read(PUBLIC/'face_identity_edge_20261201.json')['results']
        old={}
        data=panel()
        scopes=[('先导',sample(),PAIRS),('KITTI全四视频',study(),('C2','C5')),('Sports原视频首段',sports_cases(),('C3','C4'))]
    with ProcessPoolExecutor(10) as pool:
        units=dict(old,**dict(pool.map(one,data)))
    rows=[]
    for name,cases,dirs in scopes:
        for p in dirs:
            vals=[units[p+'/'+c['evaluated_video']] for c in cases if c['pair']==p]
            upper=bounds(np.sum([x['stats'] for x in vals],axis=0))
            z=results[name+'/'+p]['metrics']
            limit=upper[1]-z['100_SINGLE']['HOTA']
            rows.append([name,p,100*sum(x['editable'] for x in vals)/sum(x['opportunities'] for x in vals),
                         z['BASE' if full else 'RSI/BASE']['HOTA'],z['LEARNED' if full else 'RSI/LEARNED']['HOTA'],*upper,limit])
    name='face_identity_edge_full_bound_20261201' if full else NAME
    atomic_json(PUBLIC/(name+'.json'),dict(archive=str(OUT),seal=file_sha(OUT/(master_name+'.json')),units=units,rows=rows))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 固定实际选题后，局部身份修正能达到的精度上界',
        table(['范围','方向','可改行 %','同流原读出','实际学权','全固定上界','只放开已测对上界','全放开上界','局部上界较满费单框'],rows),
        '这是离线 ORACLE 不等式。若局部上界较满费单框小于 15，即使完美地解释已买到的证据，同一真实选题流仅靠修改这些人的输出也达不到第一档。上界富余时，能否找到足够准确的 GT-free 判定仍须实测。全固定读出亦留有松弛，其上界与实际 HOTA 的落差给出量级。所有方向和单元的官方实际值均经逐项验证落在相应上界内。',
        f'[计算约定与证明要素](face_identity_edge_bound_protocol_20261201.md) · [逐单元分子分母与 SHA]({name}.json)'])+'\n')


if __name__=='__main__':
    main()
