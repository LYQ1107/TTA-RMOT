"""Measure how the torso and shorts criteria affect mixed-pair coverage."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_sports_part_contrast as parts

NAME=parts.NAME+'_SUPPORT'
OUT=parts.OUT.with_name(parts.NAME+'_support')
gaze,read,sha,write=parts.gaze,parts.read,parts.sha,parts.write
MODES=('ANY', 'TORSO', 'TWO_PART', 'PRIOR_CONTRAST')
BASE='PART_PROPOSED'


def addresses(k, rows, job):
    guard=gaze.generation_guard()
    d,video=k.split('/')
    md=gaze.subset_metadata(parts.previous.TARGET,video)
    bank=md['videos'][video]
    obs=np.asarray(bank['observations'])
    boxes=np.asarray([s.split(',')[2:6] for s in bank['lines']],float)
    frames=gaze.by_frame(obs)
    qids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    body=parts.color_slots(parts.previous.rules([q['query_text'] for q in md['episodes']]))
    folder=Path(job['formal']['folder'])
    assert sha(folder/'predictions_seal.json')==job['formal_sha']
    base=gaze.mask_from_seal(folder,md)
    bank_margin=gaze.margin_bank(parts.previous.TARGET,gaze.PAIRS[d][0])
    manifest=[a for a in gaze.metadata(parts.previous.TARGET)['episodes'] if a['video_id']==video]
    assert [a['expression_id'] for a in manifest]==list(qids)
    margin=np.stack([bank_margin[a['start']:a['stop']] for a in manifest])
    image=parts.pilot.paths(bank['image_root'],parts.previous.TARGET)
    results=[]
    for r in rows:
        f,q=r['frame'],qids[r['query']]
        ix=frames[f]
        hist=parts.pilot.observe(np.asarray(image(f)),boxes[ix])
        valid=(hist[:,:2,10]>=32).all(1)
        h=(hist[:,:2,:9]+.5)/(hist[:,:2,10:11]+4.5)
        a,b=body[q]
        upper,lower=h[:,0,a],h[:,1,b]
        left,right=np.triu_indices(len(ix),1)
        profile=np.sqrt(h[:,0])
        close=(np.square(profile[left]-profile[right]).sum(1)/2<=.12)
        torso=valid[left]&valid[right]&(upper[left]>=.12)&(upper[right]>=.12)&close
        full=torso&(((lower[left]>=.24)&(lower[right]<=.14))|((lower[right]>=.24)&(lower[left]<=.14)))
        prior={int(obs[j,1]):j for j in frames.get(f-1,[])}
        picked=np.array([base[q,prior[int(obs[j,1])]] if int(obs[j,1]) in prior else False for j in ix])
        options={'ANY':np.ones(len(left),bool),'TORSO':torso,'TWO_PART':full,
                 'PRIOR_CONTRAST':picked[left]!=picked[right]}
        envelope={arm:np.stack((ix[left[m]],ix[right[m]]),axis=1).tolist() for arm,m in options.items()}
        given=r['box_indices']
        assert sorted(given) in envelope['TWO_PART']
        alt={}
        for arm, candidates in envelope.items():
            if candidates:
                alt[arm]=min(candidates,key=lambda x: (bool(base[q,prior[int(obs[x[0],1])]]==
                    base[q,prior[int(obs[x[1],1])]]) if all(int(obs[j,1]) in prior for j in x) else True,
                    abs(float(margin[q,x[0]]-margin[q,x[1]])),x))
        results.append(dict(frame=f,query_id=q,proposed=given,pairs=envelope,alt=alt))
    assert not guard
    return k,results


def prepare():
    guard=gaze.generation_guard()
    plan=parts.OUT/'plan.json'
    data=read(plan)
    source,jobs=parts.previous.source()
    assert not data['GT_open_attempts'] and data['source']==sha(source)
    jobs={f"{j['case']['pair']}/{j['case']['evaluated_video']}":j for j in jobs}
    keys=list(data['units'])
    with ProcessPoolExecutor(6) as pool:
        out=dict(pool.map(addresses,keys,[data['units'][k] for k in keys],[jobs[k] for k in keys]))
    assert not guard
    write(OUT/'before_GT.json',dict(source=sha(plan),units=out,GT_open_attempts=0))
    print('SEALED',len(out),flush=True)


def report():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    registry=read(p)
    plan=parts.OUT/'plan.json'
    teacher=parts.OUT/'before_GT.json'
    assert not registry['GT_open_attempts'] and registry['source']==sha(plan)
    assert read(teacher)['plan']==sha(plan)
    directions=defaultdict(lambda:defaultdict(Counter))
    for k,batch in registry['units'].items():
        d,v=k.split('/')
        md=gaze.subset_metadata(parts.previous.TARGET,v)
        t=truth(md,parts.previous.TARGET,v)
        for item in batch:
            y=t[item['query_id']]
            for arm, pairs in item['pairs'].items():
                if not pairs:
                    continue
                uv=np.asarray(pairs)
                mixed=y[uv[:,0]]^y[uv[:,1]]
                values=directions[d][arm]
                values.update(eligible_lists=1,pair_count=len(mixed),mixed_pairs=int(mixed.sum()),
                              mixed_lists=int(mixed.any()),
                              selected_mixed=int(y[item['alt'][arm]].sum()==1))
            directions[d][BASE].update(eligible_lists=1,selected_mixed=int(y[item['proposed']].sum()==1))
    rows=[[d,a,*[z[k] for k in ('eligible_lists','pair_count','mixed_pairs','mixed_lists','selected_mixed')]]
          for d,sets in sorted(directions.items()) for a,z in sorted(sets.items())]
    name=parts.pilot.PUBLIC/NAME
    write(name.with_suffix('.json'),dict(rows=rows,source=sha(p),teacher=sha(teacher),GT_open_attempts=0))
    name.with_suffix('.md').write_text('\n\n'.join((
        '# SportsMOT 服装部位实验的对比支持',
        '【离线诊断】对原来 37 个已封存地址逐帧列举固定候选。先按各条件封存所有候选对，'
        '再读取目标的一对一匹配标签。ANY 用所有同帧候选。TORSO 要求服装上半部分颜色近似。'
        'TWO_PART 再要求下装相反颜色证据。PRIOR_CONTRAST 要求上一帧父名单一入一出。'
        '每种候选池的定值选择均优先前一帧一入一出及源分数接近，原确实询问的对在 PART_PROPOSED。'
        '没有新选题调用教师。',
        parts.pilot.table(['方向','池','有候选的帧句','可用对','其中一真一假','含混合对的帧句',
                           '确定性选择的一真一假'],rows),
        '若一个现场本来没有正负混合候选，多次问同帧不能解决身份排序评估的样本缺口。'
        '混合候选数量是事后上界。未用其选择在线策略或修改本轮决策。'
        ' [部位反证](face_sports_part_contrast_20261203.md)',
    ))+'\n',encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('prepare','report'))
    globals()[ap.parse_args().phase]()
