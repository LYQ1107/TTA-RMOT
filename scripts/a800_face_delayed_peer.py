"""Evaluate ordered cross-person forecasts without revealing the receiver's initial answer."""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from flex_uda.a100.mechanism import generation_guard
from scripts.a800_face_chromatic import Reader
from scripts.a800_face_delayed_panel import OUT as PANEL,cases,read,file_sha,atomic_json,PAIRS
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table,ci

OUT=PANEL.parent/'face_delayed_peer_20261201'
ROLES=('original','alternative')
METHODS=('base','peer','color','recursive')


def split(c):
    """Prepare isolated role inputs from independently sealed real VLM observations."""
    guard=generation_guard();p,v=c['pair'],c['evaluated_video']
    d=PANEL/'panel'/p/v
    source=read(d/'sealed.json');f=d/'panel.json'
    assert source['files'][f.name]==file_sha(f) and not source['GT_open_attempts']
    events=read(f)['events']
    for donor,receiver in [ROLES,ROLES[::-1]]:
        dst=OUT/'streams'/p/v/donor
        feeds=defaultdict(lambda:defaultdict(list))
        for r in events:
            if r['role']==donor and r['h']==-1:
                feeds[r['frame']]['observe'].append({k:r[k] for k in ('anchor','q','frame','track','answer','base')})
            if r['role']==receiver and r['h']>=0:
                feeds[r['frame']]['coords'].append({k:r[k] for k in ('anchor','q','frame','track','base','h')})
                feeds[r['frame']]['verify'].append({k:r[k] for k in ('anchor','q','frame','track','answer','h')})
        manifest={}
        for frame,items in sorted(feeds.items()):
            for k,rows in items.items():
                key=f'{frame}/{k}.json';atomic_json(dst/key,rows);manifest[key]=file_sha(dst/key)
        atomic_json(dst/'manifest.json',dict(files=manifest,frames=sorted(feeds),GT_open_attempts=len(guard)))


def descriptor(reader,frame,track):
    tracks=reader.obs[reader.by[frame],1];idx,=np.flatnonzero(tracks==track)
    z=reader(frame,tracks)[idx,:2,:9].astype(float)
    return np.sqrt(z/np.maximum(z.sum(1,keepdims=True),1))


def run(item):
    c,donor=item;guard=generation_guard()
    p,v=c['pair'],c['evaluated_video'];src=OUT/'streams'/p/v/donor
    dst=OUT/'forecasts'/p/v/donor;manifest=read(src/'manifest.json')
    reader=Reader(c);num=np.zeros(3);den=np.ones(3);initial={};seals={}
    def fetch(frame,name):
        key=f'{frame}/{name}.json'
        if key not in manifest['files']:return []
        path=src/key;assert file_sha(path)==manifest['files'][key]
        return read(path)
    for frame in manifest['frames']:
        for row in fetch(frame,'observe'):
            initial[row['anchor']]=row,descriptor(reader,frame,row['track'])
        forecasts=[]
        for row in fetch(frame,'coords'):
            a,anchor_feature=initial[row['anchor']]
            assert a['frame']<frame and a['track']!=row['track'] and a['q']==row['q']
            cur=descriptor(reader,frame,row['track']);k=float((anchor_feature*cur).sum(1).mean())
            assert 0<=k<=1+1e-12
            h=row['h'];innovation=a['answer']-a['base'];b=row['base'];g=float(np.clip(num[h]/den[h],0,1))
            forecasts.append(dict(**row,donor=a['track'],k=k,g=g,innovation=innovation,
                peer=float(np.clip(b+innovation,0,1)),color=float(np.clip(b+k*innovation,0,1)),recursive=float(np.clip(b+g*k*innovation,0,1))))
        if forecasts:
            f=dst/f'{frame}.json';atomic_json(f,forecasts);seals[f.name]=file_sha(f)
            for row,y in zip(forecasts,fetch(frame,'verify'),strict=True):
                assert all(row[t]==y[t] for t in ('q','track','frame','h','anchor'))
                h=row['h'];x=row['k']*row['innovation']
                num[h]+=x*(y['answer']-row['base']);den[h]+=x*x
    assert not guard
    doc=dst/'seal.json';atomic_json(doc,dict(files=seals,stream=file_sha(src/'manifest.json'),anchors=len(initial),GT_open_attempts=0))
    return str(doc),file_sha(doc)


def score(c):
    from scripts.a800_face_delayed_diagnose import Truth
    p,v=c['pair'],c['evaluated_video'];truth=Truth(c['target'],v)
    records=read(PANEL/'panel'/p/v/'panel.json')['events']
    lookup={(r['anchor'],r['role'],r['h']):r for r in records}
    buckets={}
    for donor,receiver in [ROLES,ROLES[::-1]]:
        dst=OUT/'forecasts'/p/v/donor;s=read(dst/'seal.json')
        # Both forecasts and all receipts have already been sealed in a different process.
        for h in range(3):buckets[f'{donor}/{h}']=Counter(anchors=s['anchors'])
        for fname,sha in s['files'].items():
            assert sha==file_sha(dst/fname)
            for r in read(dst/fname):
                h=r['h'];i=r['anchor'];q=r['q'];frame=r['frame'];b=buckets[f'{donor}/{h}']
                own=lookup[i,receiver,h];assert own['role']==receiver and own['track']==r['track']
                gt=int(r['track'] in truth.matches(q,frame));b['visible']+=1;b['GT_pos']+=gt;b['kernel_sum']+=r['k'];b['gain_sum']+=r['g']
                for key,y in [('GT',gt),('teacher',own['answer'])]:
                    for m in METHODS[1:]:
                        b[key+'_'+m]+=(r['base']-y)**2-(r[m]-y)**2
                    if (i,donor,h) in lookup:
                        b[key+'_same_given_both']+=(r['base']-y)**2-(own['full']-y)**2
                        b[key+'_peer_given_both']+=(r['base']-y)**2-(r['peer']-y)**2
                b['both']+=int((i,donor,h) in lookup)
    return p,v,buckets


def evaluate():
    master=read(OUT/'before_GT.json')
    assert all(file_sha(k)==h for k,h in master['units'].items())
    with ProcessPoolExecutor(8) as pool:units=list(pool.map(score,cases()))
    summaries={};main=[]
    for p in PAIRS:
        per={v:x for pair,v,x in units if p==pair};result={}
        for donor in ROLES:
            for h,dt in enumerate((.25,1.,2.)):
                key=f'{donor}/{h}';clusters=defaultdict(Counter)
                for v,x in per.items():clusters[v.rsplit('_c',1)[0] if p in ('C3','C4') else v].update(x[key])
                rows=list(clusters.values());agg=Counter()
                for rec in rows:agg.update(rec)
                out=dict(totals=dict(agg),all_anchors={},visible={},interval={})
                picks=np.random.RandomState(0).randint(len(rows),size=(2000,len(rows)))
                for ref in ('GT','teacher'):
                    for m in METHODS[1:]:
                        field=ref+'_'+m
                        out['all_anchors'][field]=agg[field]/agg['anchors']
                        out['visible'][field]=agg[field]/max(1,agg['visible'])
                        if p not in ('C2','C5'):
                            a=np.array([[z[field],z['anchors']] for z in rows])[picks].sum(1)
                            out['interval'][field]=np.percentile(a[:,0]/np.maximum(a[:,1],1),[2.5,97.5]).tolist()
                result[key]=out
                if h==1:
                    main.append([p,donor,agg['anchors'],agg['visible'],*[out['all_anchors']['GT_'+m] for m in METHODS[1:]],
                        ci(out['interval'].get('GT_recursive')),out['all_anchors']['teacher_recursive'],agg['gain_sum']/max(1,agg['visible']),
                        agg['GT_same_given_both']/max(1,agg['both']),agg['GT_peer_given_both']/max(1,agg['both'])])
        summaries[p]=result
    atomic_json(OUT/'offline_by_video.json',units)
    atomic_json(PUBLIC/'face_delayed_peer_20261201.json',dict(results=summaries,seal=file_sha(OUT/'before_GT.json'),
        raw_path=str(OUT/'offline_by_video.json'),raw_sha=file_sha(OUT/'offline_by_video.json')))
    text=['# 一个身份的反馈能否预测另一人的后续状态',
        '供证人是 original 时，由原人预测同句下另一人；alternative 行对应反方向。受验人的锚点答案仅在事后同人对照时使用。主时间窗为一秒，未再出现的受验人按零收益计入分母。',
        table(['方向','供证人','锚点','受验者可见','GT 直接传递','GT 颜色加权','GT 递归','GT 递归 95% CI','教师递归','问前平均 g','双人在场 同人','双人在场 跨人'],main),
        '表中收益为源学生概率的 Brier 损失减去新预测的损失，正值表示改善。末两列使用共同可见的同批样本。每个视频每个方向最多三个锚点，递归系数从零开始，真实反馈次数有限。所有结果来自已购入的诊断画面；需另外测量真实部署问答的机会成本及 HOTA。[全部时距、可见口径、聚类区间和收据哈希](face_delayed_peer_20261201.json)']
    (PUBLIC/'face_delayed_peer_20261201.md').write_text('\n\n'.join(text)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cmd',choices=['replay','evaluate']);cmd=a.parse_args().cmd
    if cmd=='evaluate':evaluate()
    else:
        cs=cases()
        with ProcessPoolExecutor(8) as pool:list(pool.map(split,cs))
        with ProcessPoolExecutor(8) as pool:pairs=list(pool.map(run,[(c,role) for c in cs for role in ROLES]))
        assert len(pairs)==296
        atomic_json(OUT/'before_GT.json',dict(units=dict(pairs),GT_open_attempts=0))
