"""Reveal one archived teacher observation per list and test untouched people."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

from scripts.a800_face_region_memory_sensor import ROOT,PUBLIC,read,file_sha,atomic_json,generation_guard,inputs
from scripts.a800_face_cross_binding import text_kernel
from flex_uda.a100.mechanism import PAIRS
from scripts.a800_face_measurement_tables import table

SCOPES = ('SAME','CROSS')
MODES = ('SOURCE','FLAT','RGB','PERIPH','CROP','SHAM_PERIPH','SHAM_CROP','LEARN')


def plan():
    guard = generation_guard()
    frames,bank = inputs()
    lists = {}
    for r in bank.values():
        j = int(np.random.RandomState(r['subseed']).randint(r['N']))
        lists[r['list_id']] = dict(margins=r['margins'],selected=j,prob=r['probabilities']['TEACHER_CROP'][j])
    assert not guard and len(lists)==3706
    atomic_json(ROOT/'runtime.json',dict(frames=frames,lists=lists))
    atomic_json(ROOT/'runtime_seal.json',dict(sha=file_sha(ROOT/'runtime.json'),calls=len(lists),gt=0))


def test_video(job):
    p,v = job
    model,target = PAIRS[p]
    guard = generation_guard()
    run = ROOT/'runtime.json'
    assert file_sha(run)==read(ROOT/'runtime_seal.json')['sha']
    data = read(run)
    frames = sorted([(f['frame'],i,f) for i,f in enumerate(data['frames']) if (f['target'],f['video'])==(target,v)])
    vault = read(ROOT/'full_seal.json')['frames']
    texts = {r['query']:r['text'] for _,_,f in frames for r in f['queries']}
    names = sorted(texts)
    qi = {name:i for i,name in enumerate(names)}
    sim = text_kernel([texts[key] for key in names])
    numerator,denominator = np.full(2,.5),np.ones(2)
    mem = {}
    predictions = []
    for frame,i,f in frames:
        d = ROOT/'frames'/str(i)
        receipt = read(d/'sealed.json')
        assert file_sha(d/'sealed.json')==vault[str(i)] and file_sha(d/'features.npz')==receipt['features']
        with np.load(d/'features.npz') as feat:
            ids = feat['ids']
            pix = [feat[k].astype(float) for k in ('rgb','periph','crop')]
        np.testing.assert_equal(ids,f['track_ids'])
        order = np.argsort(ids)
        sham = np.empty_like(order)
        sham[order] = np.roll(order,-1)
        past = sorted(mem)
        if past:
            oq,ot = np.array(past).T
            residual = np.array([mem[key][0] for key in past])
            ranks = [np.argsort(-(x@np.stack([mem[key][j+1] for key in past]).T),axis=1,kind='stable') for j,x in enumerate(pix)]
        pending = []
        weights = np.clip(numerator/denominator,0,1)
        for r in f['queries']:
            q = qi[r['query']]
            info = data['lists'][r['id']]
            selected = info['selected']
            probs = expit(np.array(info['margins'][model],float))
            out = np.broadcast_to(probs[None,:,None],(2,len(ids),len(MODES))).copy()
            support = np.zeros((2,len(ids)),int)
            if past:
                for si,scope in enumerate(SCOPES):
                    query_ok = (oq==q) if scope=='SAME' else (oq!=q)
                    for j,tr in enumerate(ids):
                        valid = query_ok&(ot!=tr)
                        n = int(valid.sum())
                        support[si,j] = n
                        if not n:
                            continue
                        vals = residual[valid]
                        u = n/(1+n)
                        avg = vals.mean()
                        def infer(index,person):
                            ranks_ = ranks[index][person]
                            kept = ranks_[valid[ranks_]]
                            weight = 1/np.arange(1,n+1)
                            if scope=='CROSS':
                                weight *= sim[q,oq[kept]]
                            correction = weight@residual[kept]/weight.sum() if weight.sum()>0 else avg
                            return np.clip(probs[j]+u*correction,0,1)
                        rgb,field,crop = [infer(k,j) for k in range(3)]
                        out[si,j] = [probs[j],np.clip(probs[j]+u*avg,0,1),rgb,field,crop,
                                     infer(1,sham[j]),infer(2,sham[j]),rgb+weights[si]*(field-rgb)]
            predictions.append(dict(list_id=r['id'],selected=selected,scores=out.tolist(),support=support.tolist()))
            pending.append((q,selected,probs[selected],out[:,selected,2:4].copy(),info['prob']))
        for q,j,base,scores,y in pending:
            diff = scores[:,1]-scores[:,0]
            numerator += diff*(y-scores[:,0])
            denominator += diff**2
            mem[q,int(ids[j])] = (y-base,*[x[j] for x in pix])
    dest = ROOT/'pred'/p/(v+'.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    assert not guard
    atomic_json(dest,dict(rows=predictions,last_weights=np.clip(numerator/denominator,0,1).tolist(),gt=0))
    return p+'/'+v,file_sha(dest)


def generate():
    frames = read(ROOT/'runtime.json')['frames']
    jobs = [(p,v) for p,(_,t) in PAIRS.items() for v in sorted({f['video'] for f in frames if f['target']==t})]
    with ProcessPoolExecutor(9) as workers:
        seals = dict(workers.map(test_video,jobs))
    atomic_json(ROOT/'prediction_seal.json',dict(seals=seals,features=file_sha(ROOT/'full_seal.json')))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,overlaps,matched_pairs,auroc
    seals = read(ROOT/'prediction_seal.json')
    assert file_sha(ROOT/'full_seal.json')==seals['features']
    frames,bank = inputs()
    truths = {}
    summaries,rows,cirows = {},[],[]
    total = Counter()
    for key,digest in seals['seals'].items():
        p,v = key.split('/')
        _,target = PAIRS[p]
        path = ROOT/'pred'/(key+'.json')
        assert file_sha(path)==digest
        group = {}
        for item in read(path)['rows']:
            r = bank[item['list_id']]
            gtkey = (target,v,r['query'])
            if gtkey not in truths:
                truths[gtkey] = load_eval_gt(gt_root(target),v,r['query'])
            gt = truths[gtkey].get(r['frame'],[])
            box = np.asarray(r['boxes'],float)
            box[:,2:]+=box[:,:2]
            lab = np.isin(np.arange(len(box)),list(matched_pairs(overlaps(box,[b for _,b in gt]),list(range(len(box))))))
            soft = np.array(r['probabilities']['TEACHER_CROP'])
            total[p]+=1
            for si,scope in enumerate(SCOPES):
                support = np.array(item['support'][si])
                vals = np.array(item['scores'][si])
                for sl,mask in [('unasked',np.arange(len(lab))!=item['selected']),('supported',(np.arange(len(lab))!=item['selected'])&(support>=2))]:
                    if not mask.any():
                        continue
                    scores,y = vals[mask],lab[mask]
                    brier = ((scores-y[:,None])**2).sum(0)
                    proxy = ((scores-soft[mask,None])**2).sum(0)
                    state = group.setdefault(scope+'/'+sl,np.zeros((6,len(MODES))))
                    state[0]+=len(y)
                    state[1]+=brier
                    state[2]+=proxy
                    if y.any() and not y.all():
                        state[3]+=1
                        state[4]+=[auroc(a,y) for a in scores.T]
                        ids = np.array(r['track_ids'])[mask]
                        state[5]+=[y[np.lexsort((ids,-a))[0]] for a in scores.T]
        summaries[key] = {k:v.tolist() for k,v in group.items()}
    for p in PAIRS:
        for scope in SCOPES:
            for sl in ('unasked','supported'):
                groups = defaultdict(list)
                for key,s in summaries.items():
                    pair,v = key.split('/')
                    if pair==p:
                        groups[v.rsplit('_c',1)[0]].append(np.array(s.get(scope+'/'+sl,np.zeros((6,len(MODES))))))
                stat = np.stack([sum(g) for g in groups.values()])
                n,gb,tb,l,auc,r1 = stat.sum(0)
                for i,m in enumerate(MODES):
                    rows.append([p,scope,sl,m,int(n[i]),gb[i]/n[i],tb[i]/n[i],int(l[i]),auc[i]/l[i] if l[i] else None,r1[i]/l[i] if l[i] else None])
                ix = np.random.RandomState(0).randint(len(stat),size=(2000,len(stat)))
                for a,b in [('PERIPH','RGB'),('PERIPH','SHAM_PERIPH'),('CROP','PERIPH'),('CROP','SHAM_CROP'),('LEARN','RGB'),('PERIPH','FLAT')]:
                    j,k = MODES.index(a),MODES.index(b)
                    delta = stat[:,1,k]-stat[:,1,j]
                    nn = stat[:,0,j]
                    ci = None
                    den = nn[ix].sum(1)
                    if p not in ('C2','C5') and (nn>0).sum()>1:
                        ci = np.percentile(delta[ix].sum(1)[den>0]/den[den>0],[2.5,97.5]).tolist()
                    cirows.append([p,scope,sl,a,b,int(nn.sum()),delta.sum()/nn.sum(),*([None,None] if ci is None else ci)])
    assert sum(total.values())==2*3706
    resources = Counter()
    for i in range(len(frames)):
        s = read(ROOT/'frames'/str(i)/'sealed.json')
        resources.update({k:s[k] for k in ('field_encodings','crop_encodings','periph_tokens','crop_tokens','seconds_field','seconds_crop','parity_language_forwards','wall')})
    name = 'face_region_memory_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(units=summaries,summary=rows,intervals=cirows,resources=dict(resources),sealed=file_sha(ROOT/'prediction_seal.json')))
    pretty = lambda rs:[[('—' if x is None else x) for x in row] for row in rs]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 视觉塔的周边表征能否帮助另一人的指代判断',
        f"198 个探针帧、3,706 个列表，每列表一次固定抽样软答，问答由两种源权重共用。独立视觉重放使用 {resources['field_encodings']} 幅全景和 {resources['crop_encodings']} 个单人裁剪，分别为 {resources['periph_tokens']:,} 和 {resources['crop_tokens']:,} 个合并后的视觉 token。视觉塔 GPU 秒分别为 {resources['seconds_field']:.2f} / {resources['seconds_crop']:.2f}。三个目标的挂钩/无挂钩完整模型比较另计 {resources['parity_language_forwards']} 个样本前向。",
        table(['方向','来源','范围','几何/读出','候选行','GT Brier','教师 Brier','混合列表','AUROC','R@1'],pretty(rows)),
        table(['方向','来源','范围','策略','对照','候选','GT Brier 改善','2.5%','97.5%'],pretty(cirows)),
        '支持子集要求该合法范围内至少两个其它历史样本，未抽中的候选决定主评价；同一帧全部预报在任何本帧回答揭示前完成。按原视频聚类；KITTI 只报告点估计。图像编码时间不含原付费教师的历史成本；探针调用时钟与在线跟踪时钟不同。',
        '[预登记](face_region_memory_protocol_20261201.md) · [机器结果]('+name+'.json)'])+'\n')


if __name__=='__main__':
    {'plan':plan,'generate':generate,'report':evaluate}[sys.argv[1]]()
