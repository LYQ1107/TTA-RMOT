"""Check real two-person measurements with the same visual token budget as two single crops."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from scripts.a800_face_four_state import OUT as ORIGINAL,frame_run,teacher,synthetic,read,file_sha,atomic_json,load_plan,configure_worker,generation_guard,panel,restore,marginals,PUBLIC
from scripts.a800_face_pair_codebook import selected
OUT=ORIGINAL.parent/'face_pair_compact_20261201'


def compact(full,boxes,crops):
    return ImageOps.pad(panel(full,boxes,crops),(320,320),method=Image.Resampling.LANCZOS,color=(70,70,70))


def worker(shard,n):
    configure_worker();guard=generation_guard();frames,bank,groups=load_plan()
    ids=sorted(selected(frames),key=lambda i:-len(groups[i]))
    model=teacher('worker_'+str(shard),OUT)
    for i in ids[shard::n]:frame_run(i,frames[i],bank,groups[i],model,output=OUT,render=compact)
    model.close();assert not guard


def seal():
    guard=generation_guard();src=read(ORIGINAL/'before_GT.json');frames,_,_=load_plan();files={};rows=[];cost=defaultdict(Counter)
    for i in selected(frames):
        f=OUT/'frames'/f'{i}.json';o=ORIGINAL/'frames'/f'{i}.json'
        assert file_sha(o)==src['files'][str(o)]
        a,b=read(f),read(o);files[str(f)]=file_sha(f)
        assert a['tasks']==b['tasks'] and a['image']==b['image']
        for k,h in a['batches'].items():
            assert file_sha(Path(k))==h;files[k]=h
        assert all(r['visual']==100 for r in a['answers'])
        cost[frames[i]['target']].update(calls=len(a['answers']),tokens=sum(r['visual'] for r in a['answers']),seconds=a['seconds'])
        for r in a['tasks']:
            j,k=r['lookup'];ps=[]
            for obs in (a,b):ps+=[obs['answers'][j]['p'],restore(obs['answers'][k]['p']).tolist()]
            rows.append(dict(id=r['id'],pair=r['pair'],old=r['old'],sel=r['sel'],p=ps))
    f=OUT/'decisions.json';atomic_json(f,rows);files[str(f)]=file_sha(f)
    f=OUT/'smoke.json';files[str(f)]=file_sha(f)
    assert len(rows)==1907 and not guard
    atomic_json(OUT/'before_GT.json',dict(files=files,source=file_sha(ORIGINAL/'before_GT.json'),cost=cost,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_four_state_report import load_eval_gt,gt_root,overlaps,matched_pairs,table
    seal=read(OUT/'before_GT.json');assert not seal['GT_open_attempts'] and all(file_sha(Path(k))==h for k,h in seal['files'].items())
    _,bank,_=load_plan();truth={};gt={};stats=defaultdict(Counter);swaps=defaultdict(Counter);video_delta=defaultdict(lambda:defaultdict(list))
    for r in read(OUT/'decisions.json'):
        b=bank[r['id']];key=(b['target'],b['video'],b['query']);p=r['pair'];old=set(r['old'])
        if r['id'] not in truth:
            if key not in gt:gt[key]=load_eval_gt(gt_root(key[0]),key[1],key[2])
            actual=[box for _,box in gt[key].get(b['frame'],[])]
            boxes=np.array(b['boxes'],float);boxes[:,2:]+=boxes[:,:2]
            truth[r['id']]=(len(actual),set(matched_pairs(overlaps(boxes,actual),list(range(len(boxes))))))
        g,pos=truth[r['id']];idx=r['sel'];y=np.array([j in pos for j in idx]);a,ra,large,rl=np.asarray(r['p'])
        swaps[p].update(n=1,compact=int(a.argmax()==ra.argmax()),large=int(large.argmax()==rl.argmax()))
        strategies=dict(TWO_SINGLE=np.array(b['probabilities']['TEACHER_CROP'])[idx],SMALL_ONE=marginals(a),SMALL_TWO=marginals((a+ra)/2),BIG_ONE=marginals(large),BIG_TWO=marginals((large+rl)/2))
        def f1(s):return 2*len(s&pos)/(g+len(s)) if g+len(s) else 1.
        for name,probs in strategies.items():
            bits=probs>.5;add={k for k,a in zip(idx,bits) if a};gain=f1(old|add)-f1(old)
            stats[p,name].update(n=1,exact=int(np.array_equal(bits,y)),tp=len(add&pos),fp=len(add-pos),brier=float(np.mean((probs-y)**2)),gain=gain)
            v=b['video'].split('_c')[0] if b['target']=='SportsMOT' else b['video'];video_delta[p,name][v].append(gain)
    rows=[];tokens={'TWO_SINGLE':200,'SMALL_ONE':100,'SMALL_TWO':200,'BIG_ONE':420,'BIG_TWO':840}
    for (p,k),s in sorted(stats.items()):
        n=s['n'];values=video_delta[p,k];ref=video_delta[p,'TWO_SINGLE'];videos=sorted(values)
        counts=np.array([len(values[v]) for v in videos]);delta=np.array([sum(values[v])-sum(ref[v]) for v in videos]);interval=None
        if p not in ('C2','C5'):
            ix=np.random.RandomState(0).randint(len(videos),size=(2000,len(videos)))
            interval=np.percentile(delta[ix].sum(1)/counts[ix].sum(1),[2.5,97.5]).tolist()
        rows.append([p,k,n,tokens[k],s['exact']/n,s['tp'],s['fp'],s['brier']/n,s['gain']/n,delta.sum()/counts.sum(),interval])
    swap=[[p,z['compact']/z['n'],z['large']/z['n']] for p,z in sorted(swaps.items())]
    smoke=read(OUT/'smoke.json')['pred']
    atomic_json(PUBLIC/'face_pair_compact_20261201.json',dict(rows=rows,swap=swap,smoke=smoke,cost=seal['cost'],root=str(OUT),seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_pair_compact_report_20261201.md').write_text('\n\n'.join(['# 两次中央裁剪的视觉预算能否支持两次联合注视',
       '合成四态期望 [0,1,2,3]，320 方形实测 '+str(smoke)+'。实际处理器的每张小面板视觉 token 数为 100。',
       table(['方向','读出','列表','视觉 token/列表','双人判对','加对','加错','边际 Brier','原名单 F1 差','比两单人差','聚类区间'],rows),
       table(['方向','小面板换位一致','大面板换位一致'],swap),
       'SMALL_TWO 与 TWO_SINGLE 均为两次冻结问答、200 个视觉 token。面板和单人问法的文本长度不同。重复方向的物理问答按缓存实测另列；此处无法估计正式视频的端到端时间。[结果与实测前向时间](face_pair_compact_20261201.json) · [登记](face_pair_compact_protocol_20261201.md)'])+'\n')
    print(swap,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase');ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int);a=ap.parse_args()
    if a.phase=='smoke':synthetic(OUT,render=compact)
    elif a.phase=='launch':
        from scripts.a800_face_dual_question_launch import main
        main(OUT,'scripts.a800_face_pair_compact',max_cards=2)
    elif a.phase=='worker':worker(a.shard,a.workers)
    elif a.phase=='seal':seal()
    elif a.phase=='eval':evaluate()
    else:ap.error('unknown phase')

