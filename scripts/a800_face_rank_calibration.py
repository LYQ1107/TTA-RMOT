"""Prospectively replay soft focal judgements into reciprocal-rank reliability tables."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from flex_uda.a100.mechanism import PAIRS, metadata, margin_bank
from scripts.a800_face_fixation_reach import OUT as REACH, PILOT, LIVE, SEEN, cases, generation_guard, file_sha, atomic_json, PUBLIC, read, table
from scripts.a800_face_transfer_dense_probe import runtime

OUT=REACH.parent/'face_rank_calibration_20261201'
METHODS=('RAW','SIGN','PERSON','QUERY','BOTH','VIDEO_BOTH')


def bins(m):
    def quartiles(axis):
        return np.minimum(3,((rankdata(m,axis=axis)-.5)/m.shape[axis]*4).astype(int))
    sign=(m>0).astype(int)
    person=quartiles(1);query=quartiles(0)
    return [sign,4*sign+person,4*sign+query,16*sign+4*person+query]


def replay(pair):
    guard=generation_guard();model,target=PAIRS[pair]
    meta=metadata(target);native=margin_bank(target,model)
    probes=defaultdict(list)
    for r in runtime():
        if r['target']==target:probes[r['video']].append(r)
    hist=np.zeros((4,2,32),float)
    records=[];paid=[];sources={}
    group=sorted([c for c in cases() if c['pair']==pair],key=lambda c:c['evaluated_video'])
    for c in group:
        v=c['evaluated_video']
        bank=meta['videos'][v];obs=np.asarray(bank['observations'])
        episodes=[e for e in meta['episodes'] if e['video_id']==v]
        qi={e['expression_id']:i for i,e in enumerate(episodes)}
        starts=np.array([e['start'] for e in episodes])
        mapping={int(float(line.split(',')[0])):int(row[0]) for line,row in zip(bank['lines'],obs)}
        checks=defaultdict(list)
        for r in probes[v]:checks[mapping[r['frame']]].append(r)
        src=(PILOT if (pair,v) in SEEN else LIVE)/'active'/pair/v
        journal=src/'answers.jsonl'
        assert file_sha(journal)==read(src/'sealed.json')['files']['answers.jsonl']
        sources[v]=file_sha(journal)
        answers=defaultdict(list)
        for line in journal.read_text().splitlines():
            a=json.loads(line)
            assert max(a['causal_frames'])<=a['frame_id']
            answers[a['frame_id']].append((qi[a['query_id']],a['track_id'],a['probability']))
        video_hist=np.zeros((2,32),float)
        previous=set()
        for f in sorted(set(checks)|set(answers)):
            ix=np.flatnonzero(obs[:,0]==f);tracks=obs[ix,1]
            jx={t:j for j,t in enumerate(tracks)}
            m=native[starts[:,None]+ix].astype(float)
            types=bins(m)
            prob=expit(m)
            forecasts=[prob]+[(2*prob+h[0,idx])/(2+h[1,idx]) for h,idx in zip([*hist,video_hist],[*types,types[-1]])]
            for r in checks[f]:
                q=qi[r['query']];js=[jx[tr] for tr in r['track_ids']]
                records.append(dict(id=r['list_id'],fresh=[(q,tr) not in previous for tr in r['track_ids']],
                                    probs=[a[q,js].tolist() for a in forecasts]))
            for q,tr,y in answers[f]:
                j=jx[tr]
                paid.append(dict(video=v,frame=int(f),fresh=(q,tr) not in previous,y=y,probs=[float(a[q,j]) for a in forecasts]))
            # Answers from the entire frame are revealed together after all forecasts.
            for q,tr,y in answers[f]:
                j=jx[tr]
                for h,idx in zip([*hist,video_hist],[*types,types[-1]]):
                    b=idx[q,j];h[0,b]+=y;h[1,b]+=1
                previous.add((q,tr))
    assert len({r['id'] for r in records})==len(records) and not guard
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/(pair+'.json')
    atomic_json(path,dict(probes=records,paid=paid,sources=sources,GT_open_attempts=0))
    return str(path),file_sha(path)


def summary(phase):
    manifest=OUT/'before_GT.json'
    if phase=='generate':
        with ProcessPoolExecutor(6) as pool:files=dict(pool.map(replay,PAIRS))
        atomic_json(manifest,dict(files=files))
        return
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import matched_pairs, overlaps, load_eval_gt
    from scripts.diag_pf_query_information import auroc
    bank={r['list_id']:r for r in runtime()}
    truth_cache={};results={};rows=[];deltas=[]
    for loc,h in sorted(read(manifest)['files'].items()):
        path=Path(loc); assert file_sha(path)==h
        p=path.stem;d=read(path)
        paid=d['paid'];acc=defaultdict(list)
        for e in d['probes']:
            r=bank[e['id']]
            gtkey=r['target'],r['video'],r['query']
            if gtkey not in truth_cache:truth_cache[gtkey]=load_eval_gt(gt_root(gtkey[0]),*gtkey[1:])
            boxes=np.array(r['boxes'],float);boxes[:,2:]+=boxes[:,:2]
            targets=[b for _,b in truth_cache[gtkey].get(r['frame'],[])]
            y=np.zeros(len(boxes),int)
            y[list(matched_pairs(overlaps(boxes,targets),list(range(len(boxes)))))]=1
            prob=np.array(e['probs'])
            fresh=np.array(e['fresh'],bool)
            for label,mask in [('all',np.ones(len(y),bool)),('fresh',fresh)]:
                if not mask.any():continue
                z=prob[:,mask];yy=y[mask]
                auc=[auroc(s,yy) for s in z] if np.unique(yy).size==2 else [np.nan]*len(z)
                acc[label].append((int(mask.sum()),((z-yy)**2).sum(1),auc,abs(z.sum(1)-(len(targets) if label=='all' else yy.sum()))))
        output={}
        for nm,rows0 in acc.items():
            pred=[a for a in paid if nm=='all' or a['fresh']]
            soft=np.mean([(np.array(a['probs'])-a['y'])**2 for a in pred],axis=0)
            total=sum(a[0] for a in rows0)
            brier=sum(a[1] for a in rows0)/total
            auc=np.nanmean([a[2] for a in rows0],axis=0)
            err=np.mean([a[3] for a in rows0],axis=0)
            output[nm]={}
            for i,m in enumerate(METHODS):
                z=[len(pred),total,*map(float,[soft[i],brier[i],auc[i],err[i]])]
                rows.append([p,nm,m,*z]);output[nm][m]=z
            deltas.append([p,nm,*map(float,[soft[4]-soft[1],brier[4]-brier[1],auc[4]-auc[1],err[4]-err[1]])])
        results[p]=output
    atomic_json(PUBLIC/'face_rank_calibration_20261201.json',dict(results=results,seal=file_sha(manifest),root=str(OUT)))
    (PUBLIC/'face_rank_calibration_report_20261201.md').write_text('\n\n'.join([
        '# 相对证据能否迁移到未问过的身份',
        '六个方向、148 单元的原始真实问答，独立完整候选探针。fresh 表示在该帧回答揭示前尚未问过同句同人。每种估计只用已发生的软答案，其中 VIDEO_BOTH 在视频切换时清零。',
        table(['方向','范围','方案','付费点','探针候选','下一问 Brier','GT Brier','混合列表 AUROC','人数 MAE'],rows),
        table(['方向','范围','二维减符号的下一问 Brier','GT Brier 差','列表 AUROC 差','人数 MAE 差'],deltas),
        '所有候选的数量 MAE 对照官方帧人数，fresh 子集以该子集匹配 GT 的候选数为分母口径。Brier 和 MAE 越低越好，列表 AUROC 越高越好。未问过的句–人仍可能与历史同人或同句相关，不能解释为盲测。付费问答和离线 GT 的误差分开列出；本项未运行新的跟踪解码或教师。[固定方案](face_rank_calibration_protocol_20261201.md) · [机器表](face_rank_calibration_20261201.json)'])+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['generate','report']);summary(ap.parse_args().phase)


