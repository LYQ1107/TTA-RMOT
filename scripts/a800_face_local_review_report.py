"""Official full-cohort locality effects and independent readout validation."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_first_identity_tracking import result
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_local_review import ARMS, MODES, OUT, SLOT_OUT
from scripts.a800_face_local_review_buy import BUY, NAME
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_stream25_report import hota, official
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata

EFFECTS=(
    ('LOCAL_RAW','DROP'),('LOCAL_RAW','FIXED'),('LOCAL_BLEND','KEEP'),
    ('LOCAL_BLEND','LOCAL_RAW'),('ROUTE_ADAPT','ROUTE_FIXED'),
)
FIELDS=('HOTA','DetA','AssA','IDF1','DetRe','IDSW','rows')


def audit(item):
    from scripts.a800_face_proxy_risk import truth

    d,v,pin=item
    folder=OUT/'predictions'/d/v
    leaf=folder/'sealed.json'
    assert file_sha(leaf)==pin
    reg=read(leaf)
    assert not reg['GT_open_attempts']
    info={x['method']:x for x in reg['tasks']}
    data=read(BUY/'plan'/d/(v+'.json'))
    values=defaultdict(Counter)
    modes=defaultdict(Counter)
    if not reg['methods']:
        return d,v,values,modes,reg['cost']
    target=data['target']
    md=subset_metadata(target,v)
    coords={tuple(o):i for i,o in enumerate(md['videos'][v]['observations'])}
    qi={r['expression_id']:i for i,r in enumerate(md['episodes'])}
    gt=truth(md,target,v)
    parent=Path(info['DROP']['folder'])
    baseline=mask_from_seal(parent,md)
    source=Path(data['source'])
    assert file_sha(source)==data['source_sha']
    original=read(source)
    fixed={r['i']:r['view'] for r in reg['methods']['ROUTE_FIXED']['routes']}
    for method,row in reg['methods'].items():
        out=mask_from_seal(Path(info[method]['folder']),md)
        add,remove=out&~baseline,baseline&~out
        assert int(add.sum())==row['add'] and int(remove.sum())==row['remove']
        modes[method].update(footprint=row['footprint'],added_true=int((add&gt).sum()),
           added_false=int((add&~gt).sum()),lost_true=int((remove&gt).sum()),lost_false=int((remove&~gt).sum()))
        assert int(add.sum()+remove.sum())<=row['footprint']
        for e in row['routes']:
            k=e['i']
            p=e['p']
            prev=data['appointments'][k]
            first=original[prev['initial']]
            q=qi[e['query']]
            a=bool(gt[q,coords[first['frame_id'],first['track_id']]])
            b=bool(gt[q,coords[e['frame'],e['track']]])
            for label in (prev['family'],'all'):
                values[label,method].update(n=1,linked=int(e['view']=='LINKED'),changed=int(e['view']!=fixed[k]),
                    gt_changes=int(a!=b),proxy_brier=e['proxy_loss'],gt_brier=(p-b)**2,
                    positive=int(b),tp=int(b and p>.5),fp=int(not b and p>.5))
    return d,v,values,modes,reg['cost']


def compare(tasks, modes=MODES, effects_list=EFFECTS):
    dirs=defaultdict(lambda:defaultdict(list))
    for unit in tasks:
        dirs[unit['pair']][unit['method']].append(unit)
    summary,exact,effects={},{},{}
    for d,groups in sorted(dirs.items()):
        summary[d],effects[d]={},{}
        raw=defaultdict(dict)
        for mode,tests in groups.items():
            score=result(tests)
            vendor=aggregates(tests)
            exact[d+'/'+mode]=abs(score['HOTA']-vendor)
            assert exact[d+'/'+mode]<1e-9
            summary[d][mode]=score
            for t in tests:
                origin=t['video'].rsplit('_c',1)[0]
                state=raw[origin].setdefault(mode,np.zeros((2,19)))
                state+=official([t])
        n=len(raw)
        packed={mode:np.array([r[mode] for r in raw.values()]) for mode in modes}
        for mode,r in packed.items():
            assert abs(float(hota(r.sum(0)))-summary[d][mode]['HOTA'])<1e-9
        choice=np.random.RandomState(0).randint(n,size=(2000,n)) if d not in ('C2','C5') else None
        for a,b in effects_list:
            l,r=packed[a],packed[b]
            boot=None if choice is None else np.quantile(hota(l[choice].sum(1))-hota(r[choice].sum(1)),[.025,.975]).tolist()
            effects[d][a+'-'+b]=dict(hota=summary[d][a]['HOTA']-summary[d][b]['HOTA'],
               det_re=summary[d][a]['DetRe']-summary[d][b]['DetRe'],ci=boot,
               improved=int((hota(l)>hota(r)).sum()),video_groups=n)
    return summary,exact,effects


def main():
    path=OUT/'before_GT.json'
    doc=read(path)
    assert len(doc['units'])==148 and doc['episodes']==3506 and not doc['gt']
    vendor=read(OUT/'official.json')
    evaluation=OUT/'official_inputs.json'
    assert vendor['seal']==file_sha(evaluation) and read(evaluation)['all_manifest']==file_sha(path)
    assert doc['baseline']==file_sha(SLOT_OUT/'tracking_before_GT.json')
    summary,errors,effects=compare(doc['tasks'])
    inputs=[(*Path(q).parts[-2:],p) for q,p in doc['units'].items()]
    with ProcessPoolExecutor(8) as pool:
        shards=list(pool.map(audit,inputs))
    online=defaultdict(Counter)
    rows=defaultdict(Counter)
    costs=defaultdict(Counter)
    for d,v,yt,yp,z in shards:
        for (expr,mode),a in yt.items():
            online[d,expr,mode].update(a)
        for k,c in yp.items():
            rows[d,k].update(c)
        costs[d].update(z)
    precision=['n','linked','changed','gt_changes','positive','tp','fp']
    cal=[[d,q,m,*[x[k] for k in precision],x['proxy_brier']/x['n'],x['gt_brier']/x['n']]
         for (d,q,m),x in sorted(online.items())]
    names=('footprint','added_true','added_false','lost_true','lost_false')
    row_data=[[d,m,*[x[k] for k in names]] for (d,m),x in sorted(rows.items())]
    mean={m:{k:float(np.mean([a[m][k] for a in summary.values()])) for k in FIELDS} for m in MODES}
    gate={}
    for a,b,k,n,margin in [('LOCAL_BLEND','KEEP','local',5,.5),('ROUTE_ADAPT','ROUTE_FIXED','route',4,.2)]:
        delta=mean[a]['HOTA']-mean[b]['HOTA']
        re=mean[a]['DetRe']-mean[b]['DetRe']
        pos=sum(summary[d][a]['HOTA']>summary[d][b]['HOTA'] for d in summary)
        gate[k]=dict(delta=delta,det_re=re,positive_directions=pos,
                     passed=pos>=n and delta>=margin and (k!='local' or re>=0))
    root=OUT/'before_GT_answers.json'
    measured=read(root)
    assert doc['answer']==file_sha(root) and not measured['GT_open_attempts']
    assert sum(z['appointments'] for z in costs.values())==1171
    assert all(x['current_tokens']==x['linked_tokens'] for x in costs.values())
    changed=sum(r[5] for r in cal if r[1]=='all' and r[2]=='ROUTE_ADAPT')
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(path),official=file_sha(OUT/'official.json'),
                 base=file_sha(SLOT_OUT/'tracking_before_GT.json'),results=summary,mean=mean,errors=errors,
                 effects=effects,gate=gate,cost=costs,teacher_wall=measured['wall'],readout_wall=doc['wall'],
                 row_attribution=row_data,routing=cal,changed=changed,episodes=3506,GT_open_attempts=0))
    labels={'KEEP':'KEEP','DROP':'DROP','FIXED':'GLOBAL_VERIFY',**{x:x for x in ARMS}}
    metrics=[[d,labels[m],*[s[m][k] for k in FIELDS]] for d,s in (*summary.items(),('六向均值',mean)) for m in MODES]
    delta=[]
    for d,e in effects.items():
        for n,x in e.items():
            a,b=n.split('-')
            c=x['ci']
            delta.append([d,labels[a]+'−'+labels[b],x['hota'],x['det_re'],x['improved'],x['video_groups'],
                          '—' if c is None else f'[{c[0]:+.3f}, {c[1]:+.3f}]'])
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 限域复核与等视觉 token 的单答复反馈',
        '148 个方向–视频、3,506 表达全部进入每项比较。原初问封存不动，任一臂仅在实际预约槽读取一个当前或历史视图。'
        f'ROOT 级因果封存通过，官方 TP 加权复算最大绝对误差 {max(errors.values()):.3g}。'
        '限域臂对原 DROP 状态仅在当前及之后不超过 0.6 秒的同句同轨范围内写入。跟踪断开和普通新答截断覆盖。',
        f'LOCAL_BLEND 对 KEEP 的宏平均 HOTA {gate["local"]["delta"]:+.5f}，'
        f'{gate["local"]["positive_directions"]}/6 方向提升。'
        f'学习路由相对固定路由 {gate["route"]["delta"]:+.5f}，'
        f'{gate["route"]["positive_directions"]}/6 方向提升，实际改选 {changed} 次。'
        f'预登记限域和反馈门槛分别{"通过" if gate["local"]["passed"] else "未通过"}、'
        f'{"通过" if gate["route"]["passed"] else "未通过"}。',
        table(['方向','臂',*FIELDS],metrics),
        table(['方向','比较','Δ HOTA','Δ DetRe','改善原录像','原录像','95% 区间'],delta),
        '## 路由校准与同址限定改动',
        '代理 Brier 以无重叠像素的早先教师答复为参照。当前 GT Brier 独立后验评估。'
        '两时点标签变化不依赖路由选择。反馈每帧末只消费该槽所选的真实答复。',
        table(['方向','语言家族','臂','复核','历史','相对固定改选','两时点 GT 变化','当前正类','真 Yes','假 Yes',
               '代理 Brier','当前真实 Brier'],cal),
        table(['方向','臂','有效覆盖行','加入真行','加入假行','移除真行','移除假行'],row_data),
        '## 真实费用',
        table(['方向','新历史答复','原当前视觉 token','历史视觉 token','原实测前向秒','历史实测前向秒'],
              [[d,*[x[k] for k in ('appointments','current_tokens','linked_tokens','current_forward','linked_forward')]]
               for d,x in sorted(costs.items())]),
        f'新增历史购答墙钟 {measured["wall"]:.2f} 秒，预测限域运行墙钟 {doc["wall"]:.2f} 秒。'
        '两种视图在同一批槽逐条配平调用和视觉 token。原当前答复在既有研究批实测，'
        '未替换槽共用封存答复。结果不能作为新方案 fresh 冷启动对照。',
        '[预登记](face_local_review_protocol_20261202.md) · [机器表](face_local_review_20261202.json)',
    ])+'\n')
    print(gate,changed,flush=True)


if __name__=='__main__':
    main()
