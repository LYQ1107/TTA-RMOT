"""Replay one previously measured local question after locking all frame nominations."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from scripts.a800_face_attribute_probe import OUT as ATTR,INPUT as SCENE,PUBLIC,inputs,MODELS,PAIRS,query_rules,evidence,generation_guard,read,file_sha,atomic_json
from scripts.a800_face_scene_count import OUT as BASE
from scripts.a800_face_measurement_tables import table

OUT=ATTR.parent/'face_positive_nomination_20261201'
METHODS=('SOURCE','GAZE','ATTRIBUTE','CONSENSUS','FEEDBACK')


def choose(x,ids,loss):
    n=len(ids)
    ranks=(n-rankdata(-x,axis=1)+.5)/n
    trusted=np.isclose(loss,loss.min(),rtol=0,atol=0)
    options=[*ranks,ranks.mean(0),ranks[trusted].mean(0)]
    return [int(np.lexsort((ids,-a))[0]) for a in options],ranks


def generate():
    raw=ATTR/'before_GT.json';attrseal=read(raw)
    guard=generation_guard();frames,bank=inputs();scene=read(SCENE/'before_GT.json')
    assert not attrseal['GT_open_attempts'] and not scene['GT_open_attempts']
    old=BASE/'counts.json';assert file_sha(old)==read(BASE/'before_GT.json')['counts']
    original={(r['p'],r['id']):r['masks'][0] for r in read(old)}
    loss=defaultdict(lambda:np.zeros(3));decisions=[];validation=0
    for i,f in enumerate(frames):
        af=ATTR/'frames'/f'{i}.json';sf=SCENE/'frames'/f'{i}.json'
        assert file_sha(af)==attrseal['files'][str(af)] and file_sha(sf)==scene['files'][str(sf)]
        a=read(af);sc=read(sf)['rows'];neutral=np.maximum(1e-12,sc[0]['scores']['selected'])
        attributes={k:np.array([r['probability'] for r in a['answers']['forward/'+k]]) for k in a['fields']}
        rules=query_rules([q['text'] for q in f['queries']]);ids=np.array(f['track_ids']);n=len(ids);_,d=evidence(rules,attributes,n)
        locked=[]
        for qi,(q,pan) in enumerate(zip(f['queries'],sc[1:],strict=True)):
            b=bank[q['id']];assert b['track_ids']==ids.tolist() and pan['text']==q['text']
            attention=np.log(np.maximum(1e-12,pan['scores']['selected']))-np.log(neutral)
            for p,(_,t) in PAIRS.items():
                if t!=f['target']:continue
                key=(p,f['video']);old=original[p,q['id']]
                remaining=np.flatnonzero(~np.isin(np.arange(n),old))
                entry=dict(id=q['id'],pair=p,old=old,n=len(remaining),frame_index=i)
                if len(remaining):
                    m=np.array(b['margins'][MODELS[p]],float)
                    stack=np.stack([m,attention,m+d[qi]])[:,remaining]
                    ix,ranks=choose(stack,ids[remaining],loss[key])
                    entry.update(chosen=remaining[ix].tolist(),forecasts=ranks[:,ix[-1]].tolist(),past_loss=loss[key].tolist())
                    locked.append((key,entry))
                decisions.append(entry)
        # Only the selected measurement of the feedback arm enters future nomination.
        for key,entry in locked:
            b=bank[entry['id']]
            entry['paid']=[b['probabilities']['TEACHER_CROP'][j] for j in entry['chosen']]
            loss[key]+=np.square(np.asarray(entry['forecasts'])-entry['paid'][-1]);validation+=1
    assert len(decisions)==7412 and not guard
    OUT.mkdir(parents=True,exist_ok=True);dest=OUT/'decisions.json'
    atomic_json(dest,decisions)
    atomic_json(OUT/'before_GT.json',dict(files={str(dest):file_sha(dest)},GT_open_attempts=0,eligible=validation,
        source_seals={str(f):file_sha(f) for f in (raw,SCENE/'before_GT.json',BASE/'before_GT.json')}))


def report():
    from scripts.a800_face_stay_switch_analysis import load_eval_gt,overlaps,matched_pairs,gt_root
    s=read(OUT/'before_GT.json');dest=OUT/'decisions.json';assert file_sha(dest)==s['files'][str(dest)] and not s['GT_open_attempts']
    _,bank=inputs();gt={};truth={};acc=defaultdict(Counter)
    for r in read(dest):
        b=bank[r['id']];key=b['target'],b['video'],b['query']
        if r['id'] not in truth:
            if key not in gt:gt[key]=load_eval_gt(gt_root(key[0]),*key[1:])
            boxes=np.array(b['boxes'],float);boxes[:,2:]+=boxes[:,:2]
            true=[x for _,x in gt[key].get(b['frame'],[])]
            truth[r['id']]=set(matched_pairs(overlaps(boxes,true),list(range(len(boxes)))))
        missing=truth[r['id']]-set(r['old'])
        for scope in (('all','multiple') if r['n']>1 else ('all',)):
            for j,method in enumerate(METHODS):
                a=acc[r['pair'],scope,method];a.update(lists=1,missing=len(missing),recoverable=int(bool(missing)))
                if r['n']:
                    tr=r['chosen'][j];yes=r['paid'][j]>.5;hit=tr in missing
                    a.update(asked=1,hit=int(hit),yes=int(yes),added=int(hit and yes),wrong=int(not hit and yes))
    rows=[];results={}
    for (p,scope,m),a in sorted(acc.items()):
        ratio=lambda x,y:a[x]/a[y] if a[y] else None
        vals=dict(hit_among_recoverable=ratio('hit','recoverable'),affirmative_precision=ratio('added','yes'),recovered_fraction=ratio('added','missing'))
        rows.append([p,scope,m,a['lists'],a['asked'],a['recoverable'],a['hit'],a['added'],a['wrong'],vals['hit_among_recoverable'],vals['affirmative_precision'],vals['recovered_fraction']])
        results['/'.join([p,scope,m])]=dict(**a,**vals)
    atomic_json(PUBLIC/'face_positive_nomination_20261201.json',dict(results=results,root=str(OUT),seal=file_sha(OUT/'before_GT.json'),new_VLM_calls=0,eligible_lists=s['eligible']))
    (PUBLIC/'face_positive_nomination_report_20261201.md').write_text('\n\n'.join([
       '# 一次真实单人确认能否找回原名单漏选的人',
       f'探针共有 3,706 个表达列表，每列表两个跨域源。{s["eligible"]:,} 个源–列表组合尚有未选候选，每种策略在这些列表各回放一次真实中央确认。获取整句确认前锁定同帧所有动作，只有 FEEDBACK 所选人的软答更新其下一帧的秩预测评分。所有预测先封存。',
       table(['方向','范围','策略','列表','核查','可找回列表','提名命中','确认加对','确认加错','可找回时命中率','确认增补精度','漏选行恢复比例'],rows),
       '全景需要每帧每句一个问题及一份中性图像问答；属性使用先前先导中实付的 3,412 个正序分类问题。真实局部复核另计。密集探针给出了未被原名单选择的候选标签，但它们直到独立离线评测才打开。排序预测的三方误差在已主动选择的候选上估计，可能产生选择偏差。该诊断没有产生 25% 完整 RMOT 分数。[固定方案](face_positive_nomination_protocol_20261201.md) · [机器记录](face_positive_nomination_20261201.json)'])+'\n')
    print('paid evaluations per method',s['eligible'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['generate','report']);globals()[a.parse_args().phase]()

