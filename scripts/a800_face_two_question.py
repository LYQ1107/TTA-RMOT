"""Compare buying two local answers with looking and then verifying one identity."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scripts.a800_face_positive_nomination import OUT as PREV,SCENE,PUBLIC,MODELS,inputs,read,file_sha,atomic_json,generation_guard,table

OUT=PREV.parent/'face_two_question_20261201'
METHODS=('TWO_LOCAL','GAZE_LOCAL','GATED','GAZE_RAW','FEEDBACK')


def generate():
    guard=generation_guard();frames,bank=inputs();seal=read(PREV/'before_GT.json')
    f=PREV/'decisions.json';assert file_sha(f)==seal['files'][str(f)]
    groups=defaultdict(list)
    for r in read(f):
        if r['n']>=2:groups[r['frame_index']].append(r)
    scseal=read(SCENE/'before_GT.json');states={};records=[]
    for i,frame in enumerate(frames):
        scene=SCENE/'frames'/f'{i}.json';assert file_sha(scene)==scseal['files'][str(scene)]
        items=read(scene)['rows'];lookup={q['id']:i+1 for i,q in enumerate(frame['queries'])}
        delayed=defaultdict(lambda:np.zeros(2));ids=np.array(frame['track_ids']);locks=[]
        for r in groups[i]:
            p=r['pair'];key=(p,frame['video']);b=bank[r['id']]
            if key not in states:
                seed=int.from_bytes(sha256(('0|'+p+'|'+key[1]).encode()).digest()[:4],'big')
                states[key]=(np.zeros(2),np.random.RandomState(seed))
            history,rng=states[key];prob=.8*softmax(.1*history)+.1
            arm=int(rng.choice(2,p=prob))
            a=items[lookup[r['id']]]
            pool=np.flatnonzero(~np.isin(np.arange(len(ids)),r['old']))
            order=lambda val:pool[np.lexsort((ids[pool],-np.array(val)[pool]))]
            two=order(b['margins'][MODELS[p]])[:2].tolist()
            raw=int(order(a['scores']['selected'])[0]);focused=r['chosen'][1]
            assert two[0]==r['chosen'][0]
            locks.append((key,b,dict(id=r['id'],pair=p,old=r['old'],selected=[two,[focused],[focused],[raw],two if arm==0 else [raw]],
                              arm=arm,inclusion=float(prob[arm]),frame=i,scene_yes=a['prob']>.5)))
        for key,b,rec in locks:
            ans=b['probabilities']['TEACHER_CROP']
            rec['added']=[[j for j in opts if ans[j]>.5 and (m!='GATED' or rec['scene_yes'])]
                          for m,opts in zip(METHODS,rec['selected'])]
            reward=sum(ans[j] for j in rec['selected'][-1])/2
            delayed[key][rec['arm']]+=reward/rec['inclusion']
            rec['paid_reward']=float(reward);records.append(rec)
        for key,delta in delayed.items():states[key][0][:]+=delta
    assert len(records)==sum(map(len,groups.values())) and not guard
    OUT.mkdir(parents=True,exist_ok=True);f=OUT/'decisions.json';atomic_json(f,records)
    atomic_json(OUT/'before_GT.json',dict(files={str(f):file_sha(f)},eligible=len(records),GT_open_attempts=len(guard),
                          source=file_sha(PREV/'before_GT.json'),scene=file_sha(SCENE/'before_GT.json')))


def report():
    from scripts.a800_face_stay_switch_analysis import load_eval_gt,overlaps,matched_pairs,gt_root
    frames,bank=inputs();s=read(OUT/'before_GT.json');f=OUT/'decisions.json'
    assert file_sha(f)==s['files'][str(f)] and not s['GT_open_attempts']
    groups=defaultdict(lambda:defaultdict(list));seen=defaultdict(set);cache={};truth={};cost=defaultdict(Counter)
    for r in read(f):
        p=r['pair'];b=bank[r['id']];t,v,q=b['target'],b['video'],b['query']
        if r['id'] not in truth:
            key=t,v,q
            if key not in cache:cache[key]=load_eval_gt(gt_root(t),v,q)
            refs=[g for _,g in cache[key].get(b['frame'],[])]
            boxes=np.array(b['boxes'],float);boxes[:,2:]+=boxes[:,:2]
            truth[r['id']]=(len(refs),set(matched_pairs(overlaps(boxes,refs),list(range(len(boxes))))))
        g,pos=truth[r['id']];old=set(r['old']);group=v.split('_c')[0] if t=='SportsMOT' else v
        def f1(mask):return 2*len(pos&mask)/(g+len(mask)) if g+len(mask) else 1.
        for ix,m in enumerate(METHODS):
            added=set(r['added'][ix]);assert not old&added
            loc=len(r['selected'][ix]);wide=2-loc
            c=cost[p,m];c.update(lists=1,local=loc,scene=wide,correct=len(added&pos),wrong=len(added-pos))
            if m in ('GAZE_LOCAL','GATED'):seen[p,m].add(r['frame'])
            groups[p,m][group].append(f1(old|added)-f1(old))
    rows=[];results={}
    for (p,m),g in sorted(groups.items()):
        ref=groups[p,'TWO_LOCAL'];names=sorted(g)
        sums=np.array([sum(g[v]) for v in names]);counts=np.array([len(g[v]) for v in names])
        d=sums-np.array([sum(ref[v]) for v in names])
        assert all(len(ref[v])==len(g[v]) for v in names)
        lohi=None
        if p not in ('C2','C5'):
            ix=np.random.RandomState(0).randint(len(names),size=(2000,len(names)))
            lohi=np.percentile(d[ix].sum(1)/counts[ix].sum(1),[2.5,97.5]).tolist()
        a=cost[p,m];a['neutral']=len(seen[p,m]);assert a['local']+a['scene']==2*a['lists']
        precision=a['correct']/max(1,a['correct']+a['wrong'])
        gain=float(sums.sum()/counts.sum());delta=float(d.sum()/counts.sum())
        rows.append([p,m,a['lists'],a['local'],a['scene'],a['neutral'],a['correct'],a['wrong'],precision,gain,delta,str([round(n,4) for n in lohi]) if lohi else '点估计'])
        results[p+'/'+m]=dict(cost=dict(a),precision=precision,F1_gain=gain,F1_delta_vs_two_local=delta,ci=lohi,video_clusters=len(names))
    atomic_json(PUBLIC/'face_two_question_20261201.json',dict(results=results,root=str(OUT),seal=file_sha(OUT/'before_GT.json'),eligible=s['eligible'],new_calls=0))
    (PUBLIC/'face_two_question_report_20261201.md').write_text('\n\n'.join([
       '# 两问预算下正身份的恢复与误加',
       f'原名单外至少有两人的 {s["eligible"]:,} 个源–列表组合。每臂每个列表使用两个已封存的真实语义回答。TWO_LOCAL、GAZE_RAW、FEEDBACK 的语义问题总数逐列相等。GAZE_LOCAL 与 GATED 另有每个物理帧一个中性问题。表中单列中性费用，跨方向可复用。全部单人核查均取真实 CROP 软答。',
       table(['方向','策略','列表','局部问','全景问','额外中性问','加对','加错','添加精度','相对原名单F1差','比两次局部F1差','配对95% CI'],rows),
       'F1 使用原始 GT 帧总人数，匹配基于固定候选全表的一对一关系，保留原名单。先按列表计算变化，按视频聚类估计不确定性。可在线取得的软肯定收益与真正的身份恢复分别报告。全景和裁剪的问题图像尺寸不同，本试验匹配语义问题数；计时及完整 RMOT 仍需真实视频。该表用于开发诊断。[注册方案](face_two_question_protocol_20261201.md) · [机器表](face_two_question_20261201.json)'])+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['generate','report']);globals()[a.parse_args().phase]()

