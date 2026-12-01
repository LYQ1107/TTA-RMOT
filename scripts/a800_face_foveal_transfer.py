"""Prequential transfer of foveal evidence to other people, from sealed real measurements."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.a100.mechanism import margin_bank,metadata
from scripts.a800_face_query_allocation import EDGE,INPUT,PAIRS,cases,read,file_sha,atomic_json,generation_guard
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table

DEST = INPUT.parent/'face_foveal_transfer_20261201'
MODES = ('SOURCE','MEAN','COARSE','FINE','SHAM','HALF','LEARN')


def normalize(x):
    flat = x.ravel()
    return flat/max(1e-12,np.linalg.norm(flat))


def extract(im,boxes):
    low,fine = [],[]
    for x,y,w,h in boxes:
        box = (int(np.floor(x)),int(np.floor(y)),int(np.ceil(x+w)),int(np.ceil(y+h)))
        rgb = np.asarray(im.crop(box).resize((16,32),Image.Resampling.BILINEAR),float)/255.
        coarse = rgb.reshape(4,8,4,4,3).mean((1,3))
        residual = rgb - coarse.repeat(8,0).repeat(4,1)
        gray = rgb @ np.array([.299,.587,.114])
        dx = np.diff(gray,axis=1,prepend=gray[:,:1])
        dy = np.diff(gray,axis=0,prepend=gray[:1])
        low.append(normalize(coarse))
        fine.append(normalize(np.dstack((residual,dx,dy))))
    return np.stack(low),np.stack(fine)


def ranked(history,ids,features,sham):
    people = np.array(sorted(history),int)
    out = np.full((len(ids),4),.5)
    if not len(people):
        return out
    soft = np.array([history[i][0] for i in people])
    distance = []
    for level,x in enumerate(features):
        refs = np.stack([history[i][1+level] for i in people])
        distance.append(((x*x).sum(1)[:,None]+(refs*refs).sum(1)-2*x@refs.T))
    for j,person in enumerate(ids):
        can = np.flatnonzero(people!=person)
        if len(can):
            y = soft[can]
            out[j,0] = (.5+y.sum())/(1+len(y))
            w = 1/np.arange(1,len(y)+1)
            for col,d in enumerate((distance[0][j],distance[1][j],distance[1][sham[j]]),1):
                order = np.lexsort((people[can],d[can]))
                out[j,col] = (.5+w@y[order])/(1+w.sum())
    return out


def contract():
    ids = np.array([3,5])
    features = [np.eye(2),np.eye(2)]
    h = {3:(.9,*[x[0] for x in features]),5:(.1,*[x[1] for x in features])}
    p = ranked(h,ids,features,[1,0])
    np.testing.assert_allclose(p[0],np.full(4,.3))
    np.testing.assert_allclose(p[1],np.full(4,.7))
    p = ranked(h,np.array([7,9]),features,[1,0])
    assert p[0,2]>p[1,2] and p[0,3]<p[1,3]


def generate(c):
    guard = generation_guard()
    start = time.perf_counter()
    pair,v,tgt = c['pair'],c['evaluated_video'],c['target']
    folder = DEST/pair/v
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'sealed.json').exists():
        s = read(folder/'sealed.json')
        assert s['sha']==file_sha(folder/'predictions.npz') and not s['gt']
        return str(folder),file_sha(folder/'sealed.json')
    src = EDGE/'RSI'/pair/v
    assert file_sha(src/'actions.json')==read(src/'sealed.json')['files']['actions.json']
    paid = read(src/'actions.json')
    md = metadata(tgt)
    bank = md['videos'][v]
    episodes = [e for e in md['episodes'] if e['video_id']==v]
    query_map = {e['expression_id']:i for i,e in enumerate(episodes)}
    margins = margin_bank(tgt,PAIRS[pair][0])
    obs = np.array(bank['observations'])
    boxes = np.array([r.split(',')[2:6] for r in bank['lines']],float)
    history = defaultdict(dict)
    numerator,denominator = .5,1.
    keys,scores,flags,answers = [],[],[],[]
    hashes = {}
    for t,group in groupby(paid,key=lambda r:r['frame_id']):
        group = list(group)
        ix = np.flatnonzero(obs[:,0]==t)
        ids = obs[ix,1]
        order = np.argsort(ids)
        sham = np.empty_like(order)
        sham[order] = np.roll(order,1)
        path = Path(bank['image_root'])/(f'{t:06d}.jpg' if tgt=='SportsMOT' else f'{t:06d}.png')
        with Image.open(path) as im:
            descriptors = extract(im.convert('RGB'),boxes[ix])
        hashes[str(t)] = file_sha(path)
        received = {(query_map[r['query_id']],r['track_id']):r['probability'] for r in group}
        assert len(received)==len(group)
        pending = []
        weight = np.clip(numerator/denominator,0.,1.)
        for q in sorted({key[0] for key in received}):
            source = expit(margins[episodes[q]['start']+ix].astype(float))
            memory = history[q]
            vals = ranked(memory,ids,descriptors,sham)
            mu,coarse,fine,control = vals.T
            half = (coarse+fine)/2
            learned = coarse+weight*(fine-coarse)
            scores.extend(np.stack([source,mu,coarse,fine,control,half,learned],axis=1))
            for j,tr in enumerate(ids):
                keys.append([q,t,ix[j],int(tr)])
                y = received.get((q,tr))
                flags.append([int(y is not None),int(tr not in memory),len(memory)-int(tr in memory),int(len(ids)>1)])
                answers.append(float(y) if y is not None else np.nan)
                if y is not None:
                    pending.append((q,int(tr),y,coarse[j],fine[j],j))
        for q,tr,y,a,b,j in pending:
            delta = b-a
            numerator += delta*(y-a)
            denominator += delta**2
            history[q][tr] = (y,descriptors[0][j],descriptors[1][j])
    assert not guard and sum(r[0] for r in flags)==len(paid)
    np.savez_compressed(folder/'predictions.npz',keys=np.array(keys,int),scores=np.array(scores),flags=np.array(flags,int),answer=np.array(answers))
    atomic_json(folder/'sealed.json',dict(source=file_sha(src/'actions.json'),sha=file_sha(folder/'predictions.npz'),gt=0,
                images=hashes,rows=len(keys),calls=len(paid),wall=time.perf_counter()-start,weight=float(np.clip(numerator/denominator,0,1))))
    return str(folder),file_sha(folder/'sealed.json')


def evaluate(c):
    from scripts.a800_face_delayed_diagnose import Truth
    from scripts.a800_face_set_online import mask_from_seal
    from scripts.a800_face_shared_scene_report import KD,CONTROLS,task
    pair,v,tgt = c['pair'],c['evaluated_video'],c['target']
    folder = DEST/pair/v
    seal = read(folder/'sealed.json')
    assert seal['sha']==file_sha(folder/'predictions.npz') and not seal['gt']
    truth = Truth(tgt,v)
    with np.load(folder/'predictions.npz') as obj:
        keys,scores,flags,y = (obj[k] for k in ('keys','scores','flags','answer'))
    gt = np.zeros(len(keys),bool)
    for (q,t),indices in groupby(range(len(keys)),key=lambda i:(keys[i,0],keys[i,1])):
        chosen = list(indices)
        hits = truth.matches(q,t)
        gt[chosen] = [int(keys[i,3]) in hits for i in chosen]
    refs = [task(EDGE/'PARENT'/pair/v,'BASE'),task(EDGE/'RSI'/pair/v,'LEARNED')]
    refs.extend(task(KD/'units'/pair/v,'FIXED4800_'+k+'_MATCH25') for k in CONTROLS.values())
    vote = sum(mask_from_seal(Path(r['folder']),truth.md)[keys[:,0],keys[:,2]].astype(int) for r in refs)
    from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
    queries = read(Path(c['temporal_queries']))['queries']
    assert [q['query_id'] for q in queries]==[e['expression_id'] for e in truth.md['episodes']]
    routes = np.array([classify_semantic_cortical_route(q['query_text'],q['view'])[0] for q in queries])
    return pair,v,gt,scores,flags,y,vote,len(refs),routes[keys[:,0]]


def report():
    from scripts.analyze_pf_full_offline import auroc
    master = read(DEST/'before_GT.json')
    assert len(master)==148 and all(file_sha(Path(d)/'sealed.json')==h for d,h in master.items())
    with ProcessPoolExecutor(8) as pool:
        data = list(pool.map(evaluate,cases()))
    result = {}
    rows = []
    compact = []
    coverage = []
    for p in PAIRS:
        parts = [r for r in data if r[0]==p]
        bygroup = {}
        flags_all = np.concatenate([r[4] for r in parts])
        ask_flag,new_flag,n_peer,multiple_flag = flags_all.T
        costs = [read(DEST/p/r[1]/'sealed.json') for r in parts]
        coverage.append([p,len(parts),int(ask_flag.sum()),len(flags_all),int((n_peer==0).sum()),int((n_peer==1).sum()),
                         int((n_peer>=2).sum()),int((multiple_flag==0).sum()),sum(z['wall'] for z in costs)])
        for scope in ('unasked_peer_FOVEAL_CLEAN','unasked_peer_DORSAL_SPATIAL','unasked_peer_DORSAL_EGO_KINEMATIC','all','asked','unasked','unasked_new','unasked_new_with_peer','unasked_new_with_two_peers','unanimous_unasked','unanimous_wrong_unasked','sham_valid'):
            metrics = {}
            pieces = []
            stats = defaultdict(lambda:np.zeros(4))
            for _,video,gt,sc,fl,ts,vote,total,routes in parts:
                ask,new,n,multiple = fl.T
                mask = {'all':np.ones(len(gt),bool),'asked':ask==1,'unasked':ask==0,'unasked_new':(ask==0)&(new==1),
                       'unasked_new_with_peer':(ask==0)&(new==1)&(n>0),'unasked_new_with_two_peers':(ask==0)&(new==1)&(n>=2),
                       'unanimous_unasked':(ask==0)&((vote==0)|(vote==total)),
                       'unanimous_wrong_unasked':(ask==0)&(((vote==0)&gt)|((vote==total)&~gt)),
                       'sham_valid':(multiple==1)&(n>=2)&(ask==0),
                       **{'unasked_peer_'+route:(routes==route)&(ask==0)&(n>=2) for route in ('FOVEAL_CLEAN','DORSAL_SPATIAL','DORSAL_EGO_KINEMATIC')}}[scope]
                pieces.append((gt[mask],sc[mask],ts[mask]))
                a,b,d,f = [sc[mask,MODES.index(k)] for k in ('COARSE','FINE','SHAM','LEARN')]
                half = (a+b)/2
                y = gt[mask]
                stats[video.rsplit('_c',1)[0]] += [np.sum((a-y)**2-(b-y)**2),np.sum((d-y)**2-(b-y)**2),
                                                     np.sum((half-y)**2-(f-y)**2),len(y)]
            gt,sc,ts = (np.concatenate([record[i] for record in pieces]) for i in range(3))
            if not len(gt):
                bygroup[scope] = dict(rows=0)
                continue
            for j,name in enumerate(MODES):
                s = sc[:,j]
                loss = float(np.mean((s-gt)**2))
                paid = np.isfinite(ts)
                teacher = float(np.mean((s[paid]-ts[paid])**2)) if paid.any() else None
                auc = auroc(s,gt)
                metrics[name] = dict(brier=loss,auc=auc,teacher=teacher)
                rows.append([p,scope,len(gt),int(gt.sum()),name,loss,auc if auc is not None else '—',teacher if teacher is not None else '—'])
            values = np.stack([stats[g] for g in sorted(stats)])
            ci = []
            if p not in ('C2','C5'):
                idx = np.random.RandomState(0).randint(len(values),size=(2000,len(values)))
                draws = values[idx].sum(1)
                valid = draws[:,3]>0
                if valid.any():
                    ci = np.percentile(draws[valid,:3]/draws[valid,3:],(2.5,97.5),axis=0).T.tolist()
            diffs = (values[:,:3].sum(0)/values[:,3].sum()).tolist()
            if scope in ('unasked_new','unasked_new_with_two_peers','sham_valid'):
                compact.append([p,scope,len(gt),*diffs,*[str(np.round(x,5).tolist()) for x in ci]])
            bygroup[scope] = dict(rows=len(gt),positives=int(gt.sum()),metrics=metrics,paired_ci=ci,improvements=diffs)
        result[p] = bygroup
    name = 'face_foveal_transfer_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(data=result,coverage=coverage,seal=file_sha(DEST/'before_GT.json'),archive=str(DEST)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 已问过的人的衣着与轮廓，能否识别另一个人',
        '上轮 14,038 个实问维持原时钟。只在付费的句子和帧上，以全体在场候选为测试对象。未问身份的得分锁定于同帧所有实答之前。',
        table(['方向','范围','候选','精细较粗色 Brier 改善','精细较错人改善','递归较半权改善','粗色比较区间','错人比较区间','学权区间'],[r+['—']*(9-len(r)) for r in compact]),
        '近邻按同句曾实问的其它物理身份计，一个身份只贡献最近一次。少于两个合格邻居时，权重排序无法改变结论。sham_valid 限制同帧至少两人且有两个以上可供排序的历史身份。精细/粗色、正确/错人、递归/固定的差为 Brier 损失减少；正数有利。仅在 GT 一致错误子集计算的指标依赖 GT 选择，只作错因描述。KITTI 给点估计。',
        table(['方向','单元','原付费问数','测试行','无其它身份','一个其它身份','至少两个','仅一人在场','各单元 CPU 工作墙秒之和'],coverage),
        table(['方向','范围','候选','正例','方法','Brier','AUROC','对已付费软答的 Brier'],rows),
        '所有历史教师输出在生成时已有封存。额外消耗是 CPU 读图和运算，新 VLM 调用为零。抽样集中在主动注视的句子和帧。全过程按视频隔离；官方 HOTA 仍需部署式全帧实验。',
        '[运行前方案](face_foveal_transfer_protocol_20261201.md) · [机器表与封存信息](face_foveal_transfer_20261201.json)'])+'\n')
    print(compact,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='generate':
        contract()
        with ProcessPoolExecutor(10) as pool:
            units = dict(pool.map(generate,cases()))
        assert len(units)==148
        atomic_json(DEST/'before_GT.json',units)
    else:
        report()
