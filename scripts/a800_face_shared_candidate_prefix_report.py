"""Independent GT evaluation of sealed shared-scene teacher observations."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.a800_face_shared_candidate_prefix import OUT,PUBLIC,ARMS,DOMAINS,read,file_sha,atomic_json
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_roster_choice import STRICT,PAIRS,task
from scripts.a800_face_entailment import mask_from_seal
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_predicate_ceiling import predicate

NAME='face_shared_candidate_prefix_20261201'


def outcome(stats,y,p):
    chosen=p>.5
    tp=int((chosen & y).sum());fp=int((chosen & ~y).sum());fn=int((~chosen & y).sum())
    den=2*tp+fp+fn
    stats.update(samples=len(y),lists=1,tp=tp,fp=fp,fn=fn,macro=2*tp/den if den else 1.,
                 brier=float(np.square(p-y).sum()),mae=abs(int(chosen.sum())-int(y.sum())),present=int(chosen.any()==y.any()))


def f1(s):
    den=2*s['tp']+s['fp']+s['fn']
    return 2*s['tp']/den if den else 1.


@lru_cache(maxsize=24)
def load(t,v):
    truth=Truth(t,v)
    qmap={q['expression_id']:i for i,q in enumerate(truth.md['episodes'])}
    index={(f,tr):i for i,(f,tr) in enumerate(truth.obs)}
    maps={p:mask_from_seal(Path(task(STRICT/p/v,'STRICT')['folder']),truth.md) for p,(_,target) in PAIRS.items() if target==t}
    return truth,qmap,index,maps


def main():
    ledger=read(OUT/'before_GT.json');plan=read(OUT/'plan.json')
    assert ledger['gt']==0 and ledger['plan']==file_sha(OUT/'plan.json')
    assert len(ledger['files'])==plan['items']
    quality=defaultdict(Counter);costs=defaultdict(Counter);sorting=defaultdict(Counter)
    diagnostics=defaultdict(Counter);by_group=defaultdict(Counter);errors=defaultdict(list)
    for name,h in ledger['files'].items():
        path=Path(name);assert file_sha(path)==h
        packet=read(path);x=packet['item'];arms=packet['arms']
        t,v=x['target'],x['video'];f=x['t'];ids=x['tracks']
        truth,qmap,ix,parents=load(t,v);q=qmap[x['query']]
        matched=truth.matches(q,f);y=np.isin(ids,list(matched));cols=[ix[f,i] for i in ids]
        assert truth.offset+f==x['frame'] and all(len(ts)>0 and max(ts)<=f for ts in packet['causal_frames'])
        p={a:np.array([r['p'] for r in arms[a]['rows']]) for a in ARMS}
        assert all(len(a)==len(ids) for a in p.values())
        e=diagnostics[t];e['n']+=len(ids);e['flips']+=int(((p['PACK']>.5)!=(p['BRANCH']>.5)).sum())
        e['swap_flips']+=int(((p['BRANCH']>.5)!=(p['SWAP']>.5)).sum())
        errors[t].extend(abs(p['BRANCH']-p['PACK']).tolist())
        group=predicate(x['text'])
        for a,arr in p.items():
            outcome(quality[t,a],y,arr)
            outcome(by_group[t,group,a],y,arr)
            z=arms[a]['cost'];s=costs[t,a]
            s.update({k:z[k] for k in ('total','wall','model','prep','encoded_images','visual_tokens','questions')})
            s['peak']=max(s['peak'],z['peak'])
        for pkey,parent in parents.items():
            m=parent[q,cols];count=int(m.sum())
            sorting[pkey,'PARENT'].update(n=1,objects=count,tp=int((m&y).sum()))
            for arm,arr in p.items():
                k=np.lexsort((ids,-arr))[:count]
                sorting[pkey,arm].update(n=1,objects=count,tp=int(y[k].sum()))
    rows=[];lists=[];stats=[];categories=[];gate={}
    for t in DOMAINS:
        e=diagnostics[t];n=e['n'];assert n>=100
        e['mean_abs']=float(np.mean(errors[t]));e['max_abs']=max(errors[t])
        e['p95_abs']=float(np.quantile(errors[t],.95))
        branch=costs[t,'BRANCH']['total'];crop=costs[t,'CROP']['total'];pack=costs[t,'PACK']['total']
        gain=f1(quality[t,'BRANCH'])-f1(quality[t,'CROP'])
        gate[t]=dict(precision=e['flips']/n<.02,quality_delta=gain,branch_over_crop=branch/crop,branch_over_pack=branch/pack,
                     pass_goal=e['flips']/n<.02 and gain>=-.02 and branch/crop<=.75)
        stats.append([t,n,e['flips'],e['mean_abs'],e['p95_abs'],e['max_abs'],e['swap_flips'],gain,pack/branch,crop/branch])
        for arm in ARMS:
            q=quality[t,arm];c=costs[t,arm]
            rows.append([t,arm,q['lists'],q['samples'],q['tp'],q['fp'],q['fn'],f1(q),q['macro']/q['lists'],
                         q['brier']/q['samples'],q['mae']/q['lists']])
            lists.append([t,arm,*[c[k] for k in ('questions','encoded_images','visual_tokens','prep','model','total')],c['peak']/2**30])
        for k,z in sorted(by_group.items()):
            if k[0]==t:
                categories.append([*k,z['lists'],z['tp'],z['fp'],z['fn'],f1(z)])
    rank=[[p,*[sorting[p,a]['tp'] for a in ('PARENT',*ARMS)],sorting[p,'PARENT']['objects']] for p in PAIRS]
    passed=sum(g['pass_goal'] for g in gate.values())
    total_questions=sum(z['questions'] for z in costs.values())
    store=lambda d:{'/'.join(k):dict(v) for k,v in d.items()}
    chosen_frames={(read(Path(p))['item']['target'],read(Path(p))['item']['video'],read(Path(p))['item']['t']) for p in ledger['files']}
    atomic_json(PUBLIC/(NAME+'.json'),dict(by_target=store(quality),by_category=store(by_group),costs=store(costs),
        ranking=store(sorting),numerics=diagnostics,gate=gate,passed=passed>=2,total_questions=total_questions,
        frames=len(chosen_frames),cards=plan['cards'],source=file_sha(OUT/'before_GT.json')))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 共享全场画面，同时隔离每一条问题的高清视觉输入',
        f'冻结 Qwen 在 {len(chosen_frames)} 个已登记开发帧上实际回答 {total_questions:,} 个二元问题，含相同输入的工程对照和换字母布局。每个独立回答均计费。扩展门槛通过 {passed}/3 个目标。',
        table(['目标','问题数','PACK/BRANCH 翻转','平均绝对差','p95','最大差','倒转字母后翻转','相对单框 F1 差','等像素合批/分支倍数','原单框/分支倍数'],stats),
        table(['目标','臂','名单','候选','TP','FP','FN','微平均 F1','列表平均 F1','Brier','人数 MAE'],rows),
        table(['方向','父命中','原单框命中','同像素普通合批','同像素分支','换字母分支','父人数固定后总入选'],rank),
        table(['目标','臂','逻辑问题','编码图数','视觉 token','预处理秒','模型秒','含读取与裁剪秒','峰值 GiB'],lists),
        table(['目标','语义类','臂','名单','TP','FP','FN','微平均 F1'],categories),
        '全场各候选的运动标记只使用当前及更早 MOT 坐标。当前高清图只显示该问题自己的物理对象。运动画面和裁剪在本次重新生成。耗时为工作量之和，包含当前图片读取、渲染、图文预处理和真实模型前向。模型加载与前端跟踪另计。机器表保留全部三域，六个方向通过各自原名单取同样人数来评估排序。只在封存后访问 GT，全部是开发集探针，指标是候选判断和帧名单精度。[预注册与 A1 修订](face_shared_candidate_prefix_protocol_20261201.md) · [机器表](face_shared_candidate_prefix_20261201.json)'
    ])+'\n')


if __name__=='__main__':main()
