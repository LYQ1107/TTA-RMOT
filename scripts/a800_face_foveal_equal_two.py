"""Replay three fixed two-response gaze policies on the same paid anchor pairs."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.a800_face_foveal_exchange import OUT as EX, cases,read,file_sha,atomic_json, generation_guard,PUBLIC,table
from scripts.a800_face_delayed_aligned import PREVIOUS,mask_from_seal,subset_metadata

OUT=EX.parent/'face_equal_two_20261201'
ARMS={'NATURAL':(0,3),'COMMON_A':(0,1),'COMMON_B':(2,3)}


def export():
    guard=generation_guard();master=read(EX/'before_GT.json');assert master['calls']==1712
    for c in cases():
        p,v,t=c['pair'],c['evaluated_video'],c['target'];src=EX/'units'/p/v
        assert file_sha(src/'sealed.json')==master['units'][str(src)]
        md=subset_metadata(t,v);mask=mask_from_seal(PREVIOUS/'online'/'B0'/p/v/'VISUAL',md)
        ix={tuple(map(int,row)):i for i,row in enumerate(md['videos'][v]['observations'])}
        docs={arm:[] for arm in ARMS}
        for f,h in read(src/'sealed.json')['files'].items():
            assert file_sha(src/f)==h
            z=read(src/f);q=z['q'];indices=[ix[z['frame'],k] for k in z['tracks']]
            for arm,(a,b) in ARMS.items():
                docs[arm].append(dict(frame=z['frame'],q=q,tracks=z['tracks'],strong=mask[q,indices].astype(int).tolist(),
                    first=z['p'][a],second=z['p'][b],route=z['route']))
        for arm,rows in docs.items():atomic_json(OUT/'inputs'/arm/p/(v+'.json'),rows)
    assert not guard


def predict(arm):
    guard=generation_guard();files={};n=0
    for c in cases():
        p,v=c['pair'],c['evaluated_video'];src=OUT/'inputs'/arm/p/(v+'.json')
        rows=read(src)
        for row in rows:
            base=row['strong'];a,b=row['first'],row['second'];out=base.copy()
            if sum(base)==1 and a!=b:out=[int(a>b),int(b>a)]
            assert sum(out)==sum(base);row['out']=out
        f=OUT/'arms'/arm/p/(v+'.json');atomic_json(f,rows);files[str(f)]=file_sha(f);n+=len(rows)
    assert not guard and n==428
    atomic_json(OUT/'arms'/arm/'seal.json',dict(files=files,GT_open_attempts=0,paid=2*n))


def evaluate():
    from scripts.a800_face_delayed_diagnose import Truth
    for arm in ARMS:
        s=read(OUT/'arms'/arm/'seal.json');assert not s['GT_open_attempts'] and all(file_sha(f)==h for f,h in s['files'].items())
    summed={};lines=[]
    for c in cases():
        p,v,t=c['pair'],c['evaluated_video'],c['target'];truth=Truth(t,v)
        for arm in ARMS:
            for row in read(OUT/'arms'/arm/p/(v+'.json')):
                labels=truth.matches(row['q'],row['frame']);y=[int(tr in labels) for tr in row['tracks']]
                base=row['strong'];out=row['out'];a,b=row['first'],row['second']
                for group in ['all']+(['k1'] if sum(base)==1 else []):
                    z=summed.setdefault((p,arm,group),Counter());z['n']+=1;z['original_both_correct']+=base==y;z['both_correct']+=out==y
                    z['corrected']+=int(base!=y and out==y);z['damaged']+=int(base==y and out!=y)
                    z['swapped']+=int(out!=base);z['opportunities']+=int(sum(y)==1 and sum(base)==1 and base!=y)
                    if sum(y)==1:
                        z['mixed']+=1;z['rank_correct']+=.5 if a==b else float((a>b)==bool(y[0]))
    for (p,arm,g),s in sorted(summed.items()):
        if g=='k1':lines.append([p,arm,s['n'],s['mixed'],s['opportunities'],s['swapped'],s['corrected'],s['damaged'],
            s['corrected']-s['damaged'],s['both_correct']/s['n'],s['rank_correct']/s['mixed'] if s['mixed'] else '—'])
    atomic_json(PUBLIC/'face_foveal_equal_two_20261201.json',dict(groups={'/'.join(k):dict(z) for k,z in summed.items()},
        seals={a:file_sha(OUT/'arms'/a/'seal.json') for a in ARMS}))
    (PUBLIC/'face_foveal_equal_two_20261201.md').write_text('# 相同两次付费下是否能换回正确的人\n\n'+
        table(['方向','观察','原名单恰选一人','一真一假','原本可纠正','换人','改对','改错','净恢复','两人均正确率','混合对排名正确率'],lines)+
        '\n\n每种策略各 428 对、856 次逻辑问答，从同批四格试验的 1,712 个实问中按预定路径取两次。操作前各策略分别封存，两人总数固定，看到 GT 后只统计归因。原名单选零人或两人的对在全样本统计中原样计入。本微型决策的净恢复只覆盖被抽中的两个人，没有测量整视频 HOTA 或同机加速。[全体样本与原名单的机器表](face_foveal_equal_two_20261201.json)\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd',choices=('export','predict','evaluate'));ap.add_argument('--arm',choices=tuple(ARMS))
    a=ap.parse_args()
    if a.cmd=='export':export()
    elif a.cmd=='predict':predict(a.arm)
    else:evaluate()
