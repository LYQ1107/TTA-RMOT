"""Two-axis held-out transfer from real, earlier foveal observations."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import re
import sys
import numpy as np
from PIL import Image
from scipy.special import expit

from scripts.a800_face_foveal_transfer import extract,metadata,margin_bank,EDGE,INPUT,PAIRS,cases,read,file_sha,atomic_json,generation_guard,PUBLIC,table

ROOT = INPUT.parent/'face_cross_binding_20261201'
MODES = ('SOURCE','JOINT','TEXT','VISUAL','FLAT','SHAM_ID','SHAM_TEXT','HALF','LEARN')
SLICES = ('ALL','BOTH_NEW','SUPPORTED')


def text_kernel(queries):
    counts = [Counter(re.findall('[a-z0-9]+',s.lower())) for s in queries]
    vocab = sorted(set().union(*counts))
    matrix = np.array([[c[t] for t in vocab] for c in counts],float)
    matrix *= 1+np.log((1+len(matrix))/(1+(matrix>0).sum(0)))
    matrix /= np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-12)
    return matrix@matrix.T


def evidence(memory,q,tr):
    keep = [(key,val) for key,val in sorted(memory.items()) if key[0]!=q and key[1]!=tr]
    if not keep:
        return None
    other = np.array([key for key,_ in keep])
    vals = np.array([val[0] for _,val in keep])
    imgs = np.stack([val[1] for _,val in keep])
    return other,vals,imgs


def ranks(imgs,x):
    order = np.argsort(-(imgs@x),kind='stable')
    out = np.empty(len(order))
    out[order] = 1/np.arange(1,len(out)+1)
    return out


def forecast(memory,q,tr,src,real,wrong,sim,w):
    available = evidence(memory,q,tr)
    if available is None:
        return np.full(len(MODES),src),False
    other,vals,imgs = available
    a,b = sim[q,other[:,0]],ranks(imgs,real)
    def apply(weights):
        return np.clip(src+(weights@vals)/(1+weights.sum()),0,1)
    joint = apply(a*b)
    modes = [src,joint,apply(a),apply(b),apply(np.ones(len(b))),apply(a*ranks(imgs,wrong)),
             apply(sim[(q+1)%len(sim),other[:,0]]*b),(src+joint)/2,src+w*(joint-src)]
    return modes,len(set(other[:,0]))>=2 and len(set(other[:,1]))>=2


def generate(c, forecast_fn=forecast, dest=ROOT):
    guard = generation_guard()
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    src = EDGE/'RSI'/p/v
    source_sha = file_sha(src/'actions.json')
    assert source_sha==read(src/'sealed.json')['files']['actions.json']
    paid = read(src/'actions.json')
    md = metadata(t)
    bank = md['videos'][v]
    eps = [e for e in md['episodes'] if e['video_id']==v]
    queries = read(Path(c['temporal_queries']))['queries']
    assert [e['expression_id'] for e in eps]==[q['query_id'] for q in queries]
    lookup = {e['expression_id']:i for i,e in enumerate(eps)}
    obs = np.asarray(bank['observations'])
    boxes = np.array([x.split(',')[2:6] for x in bank['lines']],float)
    bank_margin = margin_bank(t,PAIRS[p][0])
    sim = text_kernel([x['query_text'] for x in queries])
    mem,seen_q,seen_ids = {},set(),set()
    out,keys,flags,answers = [],[],[],[]
    num,den = .5,1.
    for frame,group in groupby(paid,key=lambda x:x['frame_id']):
        inds = np.flatnonzero(obs[:,0]==frame)
        ids = obs[inds,1]
        ordered = np.argsort(ids)
        sham = np.empty_like(ordered)
        sham[ordered] = np.roll(ordered,-1)
        path = Path(bank['image_root'])/('%06d'%frame+('.jpg' if t=='SportsMOT' else '.png'))
        with Image.open(path) as im:
            pixels = extract(im.convert('RGB'),boxes[inds])[0]
        pending = []
        for r in group:
            q,tr = lookup[r['query_id']],r['track_id']
            j, = np.flatnonzero(ids==tr)
            prior = float(expit(float(bank_margin[eps[q]['start']+inds[j]])))
            pred,support = forecast_fn(mem,q,tr,prior,pixels[j],pixels[sham[j]],sim,np.clip(num/den,0,1))
            keys.append([frame,q,tr])
            flags.append([True,q not in seen_q and tr not in seen_ids,support])
            out.append(pred)
            pending.append((r,q,tr,prior,pred[0],pred[1]-pred[0],pixels[j]))
        for r,q,tr,prior,base,d,px in pending:
            y = r['probability']
            answers.append(y)
            num += d*(y-base)
            den += d*d
            mem[q,tr] = (y-prior,px)
            seen_q.add(q)
            seen_ids.add(tr)
    assert not guard and len(paid)==len(out)
    path = dest/p/(v+'.npz')
    path.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path,keys=keys,flags=flags,scores=out,answers=answers)
    return p+'/'+v,dict(sha=file_sha(path),source=source_sha,GT_open_attempts=0,weight=np.clip(num/den,0,1))


def score(c,dest=ROOT):
    from scripts.a800_face_delayed_diagnose import Truth
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    path = dest/p/(v+'.npz')
    assert file_sha(path)==read(dest/'sealed.json')[p+'/'+v]['sha']
    truth = Truth(t,v)
    with np.load(path) as data:
        keys,flags,scores,soft = [data[k] for k in ('keys','flags','scores','answers')]
    gt = np.array([tr in truth.matches(q,f) for f,q,tr in keys])
    return p+'/'+v,{name:dict(n=int(sel.sum()),gt=((scores[sel]-gt[sel,None])**2).sum(0).tolist(),
                              teacher=((scores[sel]-soft[sel,None])**2).sum(0).tolist())
                   for name,sel in zip(SLICES,flags.T)}


def report():
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(score,cases()))
    rows,effects = [],[]
    for p in PAIRS:
        for part in SLICES:
            groups = defaultdict(list)
            for key,r in units.items():
                pair,v = key.split('/')
                if pair==p:
                    groups[v.rsplit('_c',1)[0]].append(r[part])
            n = np.array([sum(r['n'] for r in g) for g in groups.values()])
            idx = np.random.RandomState(0).randint(len(n),size=(2000,len(n)))
            for label in ('teacher','gt'):
                loss = np.array([np.sum([r[label] for r in g],axis=0) for g in groups.values()])
                mean = loss.sum(0)/max(1,n.sum())
                rows.append([p,part,label,int(n.sum()),*mean])
                for a,b in [('JOINT','SOURCE'),('JOINT','SHAM_ID'),('JOINT','SHAM_TEXT'),('LEARN','HALF')]:
                    gain = loss[:,MODES.index(b)]-loss[:,MODES.index(a)]
                    ci = None
                    if p not in ('C2','C5') and (n>0).sum()>1:
                        nn = n[idx].sum(1)
                        ci = np.percentile(gain[idx].sum(1)[nn>0]/nn[nn>0],[2.5,97.5])
                    effects.append([p,part,label,a,b,int(n.sum()),gain.sum()/max(1,n.sum()),
                                    ', '.join('%.5f'%x for x in ci) if ci is not None else '—'])
    assert sum(x[3] for x in rows if x[1:3]==['ALL','gt'])==14038
    name = 'face_cross_binding_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,effects=effects,units=units,sha=file_sha(ROOT/'sealed.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 向不同表达、不同身份同时传递已有视觉证据',
        '先预测后揭示。本句和本人的以往观察都排除出检索集。SUPPORTED 要求其它至少两句及两人，BOTH_NEW 要求本句和本人以前都从未被提问。',
        table(['方向','切片','评价','问数',*MODES],rows),
        table(['方向','切片','评价','方法','比较','问数','Brier改善','视频聚类区间'],effects),
        '一次付费观察的关联性诊断，全部是开发域。每方向按真实样本数聚合。原题流已固定，所测 Brier 差不能等同整套政策的 HOTA。',
        '[运行前规则](face_cross_binding_protocol_20261201.md) · [机器结果]('+name+'.json)'])+'\n')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        x = np.array([1.,0.])
        memory = {(0,5):(.8,x),(1,4):(.8,x),(1,7):(-.2,x)}
        prob,_ = forecast(memory,0,4,.5,x,x,np.ones((2,2)),.5)
        assert np.isclose(prob[1],.4) and np.isclose(prob[-1],.45)
        with ProcessPoolExecutor(9) as pool:
            sealed = dict(pool.map(generate,cases()))
        atomic_json(ROOT/'sealed.json',sealed)
    else:
        report()
