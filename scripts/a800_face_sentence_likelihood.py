"""Seal causal full-sentence readouts and evaluate them separately at fixed counts."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from flex_uda.active.opposed_exchange import Trust
from flex_uda.a100.mechanism import PAIRS
from scripts.a800_face_sentence_sensor import ROOT, WORD, PUBLIC, file_sha, read, atomic_json, generation_guard, inputs
from scripts.a800_face_word_counts import top, table

MODES = ('YES', 'WORD_REL', 'YES_RAW', 'YES_REL', 'SHAM', 'HALF', 'ADAPT')


def predict():
    guard = generation_guard()
    sensor = read(ROOT/'full_seal.json')
    donor = read(WORD/'count_seal.json')
    frames, bank = inputs()
    videos = defaultdict(list)
    costs = defaultdict(Counter)
    for index, digest in sensor['units'].items():
        path = ROOT/'frames'/index
        frame = frames[int(index)]
        assert file_sha(path/'seal.json') == digest
        seal = read(path/'seal.json')
        assert file_sha(path/'tokens.json') == seal['sha'] and seal['gt'] == 0
        videos[frame['target'],frame['video']].append((frame['frame'],path))
        costs[frame['target']].update(seal['cost'])
    out = ROOT/'pred'
    out.mkdir(exist_ok=True)
    hashes, audit = {}, {}
    for (target,video),paths in sorted(videos.items()):
        weights, prev = Trust(), {}
        items, history = [], []
        for t,path in sorted(paths):
            groups = defaultdict(list)
            for row in read(path/'tokens.json'):
                groups[row['key']].append(row)
            new, pairs = {}, []
            weight = weights.weight
            for key,group in groups.items():
                g = sorted(group,key=lambda r:r['index'])
                ids = np.array([r['track'] for r in g])
                assert np.array_equal(ids,bank[key]['track_ids']) and list(range(len(g)))==[r['index'] for r in g]
                binary = np.array([r['real']['yes']-r['real']['no'] for r in g])
                soft = np.array([r['real']['soft'] for r in g])
                real = np.array([np.mean(r['real']['logps']) for r in g])
                gray = np.array([np.mean(r['gray']['logps']) for r in g])
                raw, difference = real-real.mean(), real-gray
                rel = difference-difference.mean()
                order = np.argsort(ids)
                sham = np.empty_like(rel)
                sham[order] = rel[np.roll(order,1)]
                base, alternative = expit(binary), expit(binary+rel)
                cols = np.column_stack((base,expit(rel),expit(binary+raw),alternative,expit(binary+sham),
                                        (base+alternative)/2,(1-weight)*base+weight*alternative))
                for j,r in enumerate(g):
                    k = (r['q'],int(ids[j]))
                    if k in prev:
                        pairs.append((*prev[k],soft[j]))
                    new[k] = (base[j],alternative[j])
                items.append(dict(key=key,ids=ids.tolist(),scores=cols.tolist(),soft=soft.tolist()))
            if pairs:
                weights.update(*np.array(pairs).T)
            history.append(dict(frame=t,prior=weight,locked_checks=len(pairs),next_weight=weights.weight))
            prev = new
        for direction,(_,dst) in PAIRS.items():
            if target!=dst:
                continue
            k = direction+'/'+video
            d = WORD/'count'/(k+'.json')
            assert file_sha(d)==donor['seals'][k]
            counts = {r['key']:r['indices'][0] for r in read(d) if r['view']=='CROP'}
            records = []
            for item in items:
                key = item['key']
                ids = np.array(item['ids'])
                n = len(counts[key])
                sels = [np.flatnonzero(top(x,ids,n)).tolist() for x in np.array(item['scores']).T]
                assert all(len(s)==n for s in sels)
                records.append(dict(**item,n=n,parent=counts[key],selections=sels))
            file = out/(k+'.json')
            file.parent.mkdir(exist_ok=True)
            atomic_json(file,records)
            hashes[k]=file_sha(file)
        audit[target+'/'+video] = history
    assert not guard
    atomic_json(ROOT/'forecast_seal.json',dict(units=hashes,checks=audit,gt=len(guard),cost=costs,
           sensor=file_sha(ROOT/'full_seal.json'),count=file_sha(WORD/'count_seal.json'),modes=MODES))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps, auroc
    seal = read(ROOT/'forecast_seal.json')
    assert seal['gt']==0 and seal['sensor']==file_sha(ROOT/'full_seal.json')
    _,bank = inputs()
    truth, units, parity = {}, {}, {}
    for k,digest in seal['units'].items():
        direction,video = k.split('/')
        file = ROOT/'pred'/(k+'.json')
        assert file_sha(file)==digest
        data = np.zeros((len(MODES),12))
        cached_error = []
        for item in read(file):
            key = item['key']
            meta = bank[key]
            q = (PAIRS[direction][1],video,meta['query'])
            if q not in truth:
                truth[q]=load_eval_gt(gt_root(q[0]),video,q[2])
            gt = truth[q].get(meta['frame'],[])
            boxes = np.asarray(meta['boxes'],float).copy()
            boxes[:,2:]+=boxes[:,:2]
            pos = set(matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes)))))
            y = np.isin(np.arange(len(boxes)),list(pos))
            ids = np.asarray(item['ids'])
            current, archive = np.array(item['soft']),np.array(meta['probabilities']['TEACHER_CROP'])
            cached_error.extend(zip(abs(current-archive),(current>=.5)!=(archive>=.5)))
            sels = [set(s) for s in item['selections']]
            base = sels[0]
            for i,(scores,sel) in enumerate(zip(np.asarray(item['scores']).T,sels,strict=True)):
                hard = scores>=.5
                data[i] += [len(y),((scores-y)**2).sum(),0,0,0,len(sel),len(pos&sel),
                    len((sel-base)&pos),len((base-sel)&pos),len(sel-base),np.sum(hard & y),np.sum(hard)]
                if 0<len(pos)<len(y):
                    data[i,2:5] += [1,auroc(scores,y),y[np.lexsort((ids,-scores))[0]]]
        units[k]=data.tolist()
        parity[k]=np.asarray(cached_error).sum(0).tolist()
    rows, ci = [], []
    for p in PAIRS:
        groups=defaultdict(list)
        for k,data in units.items():
            direction,video=k.split('/')
            if direction==p:
                groups[video.rsplit('_c',1)[0]].append(np.array(data))
        arr=np.stack([sum(g) for g in groups.values()])
        draws=np.random.RandomState(0).randint(len(arr),size=(2000,len(arr)))
        for i,name in enumerate(MODES):
            n,b,nmix,auc,r1,selected,tp,rec,lost,swaps,thr_tp,thr_n=arr[:,i].sum(0)
            rows.append([p,name,int(n),b/n,int(nmix),auc/nmix if nmix else None,r1/nmix if nmix else None,
                         int(selected),int(tp),int(rec),int(lost),int(swaps),int(thr_tp),int(thr_n)])
            for comp in (['YES','SHAM','HALF','YES_REL'] if name=='ADAPT' else ['YES']):
                j=MODES.index(comp)
                for metric,topcol,bottom in [('GT Brier',1,0),('AUROC',3,2),('R@1',4,2),('correct fraction at fixed count',6,5)]:
                    delta=arr[:,i,topcol]-arr[:,j,topcol]
                    den=arr[:,i,bottom]
                    if not den.sum():
                        continue
                    low=high=None
                    if p not in ('C2','C5') and np.count_nonzero(den)>1:
                        z=den[draws].sum(1)
                        low,high=np.percentile(delta[draws].sum(1)[z>0]/z[z>0],[2.5,97.5]).tolist()
                    ci.append([p,name,comp,metric,delta.sum()/den.sum(),low,high])
    name='face_sentence_likelihood_20261201'
    h=['方向','排序','物理格','Brier','混合列表','AUROC','R@1','固定选择数','真匹配','换回真','换失真','换入数','阈值TP','阈值输出']
    safe=lambda rr:[[x if x is not None else '—' for x in r] for r in rr]
    resource=[]
    for target,c in seal['cost'].items():
        histories=[x for k,x in seal['checks'].items() if k.startswith(target+'/')]
        resource.append([target,len(histories),sum(map(len,histories)),int(c['real_calls']),int(c['gray_calls']),
            c['real_forward'],c['gray_forward'],c['real_extraction']+c['gray_extraction'],
            int(c['real_parity_samples']+c['gray_parity_samples']),c['real_parity_seconds']+c['gray_parity_seconds'],
            sum(x['locked_checks'] for hist in histories for x in hist),np.mean([hist[-1]['next_weight'] for hist in histories])])
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,intervals=ci,units=units,archive_absolute_error_and_flips=parity,
               resource=resource,seal=file_sha(ROOT/'forecast_seal.json'),weight_history=seal['checks'],raw_cost=seal['cost']))
    overall='[全部诊断与区间]('+name+'.json) · [先验协议](face_sentence_likelihood_protocol_20261201.md)'
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 原问句的逐词视觉证据与原二值回答',table(h,safe(rows)),
        table(['数据集','视频','帧','原图付费','灰图付费','原图前向秒','灰图前向秒','两路词表提取秒','原始回答一致性检查格数','检查前向秒','上帧锁定复核格数','平均最终权重'],resource),
        'YES 是原提示真实 Yes/No 对数几率。WORD_REL 是减去灰图并在同帧同句跨人中心化的逐词图像证据。YES_RAW 只用原裁剪。SHAM 在同一帧和句子内循环错配人，HALF 用固定半权，ADAPT 只用上一个探针帧锁定的预测拟合到后续独立图像的教师回答。表中每个方向使用相同的强学生逐帧人数。真匹配由封存后的独立 IoU≥0.5 一对一评测得到。新画面由同一教师评价，它的反馈可能带有共同偏差。',
        '物理调用在同一目标上的两个方向共用。提取秒含设备同步和主机拷贝，与前向秒分别计数。统计区间按原视频聚类，2,000 次、seed 0，KITTI 仅点估计。这里测量局部语义信息，轨迹 HOTA 另见全量跟踪报告。全部数据用于开发。',overall])+'\n')


if __name__=='__main__':
    {'predict':predict,'report':evaluate}[sys.argv[1]]()
