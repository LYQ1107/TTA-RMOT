"""Compare packed and direct observations without mixing GT into the replay."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

from scripts.a800_face_parallel_ballot import ARMS, OUT, atomic_json, file_sha, generation_guard, read
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_roster_choice import PAIRS, STRICT, mask_from_seal, task
from scripts.a800_face_measurement_tables import PUBLIC, table, ci
from scripts.a800_face_shared_candidate_prefix_report import f1, outcome

NAME = 'face_parallel_ballot_20261201'
READS = ('PARENT','ONE','TWO','JOINT','FIXED','RECURSIVE','DENSE')
DOMAINS = ('Dance','KITTI-V2','SportsMOT')
QUANTITIES = ('total','wall','model','prep','encoded_images','visual_tokens','language_tokens','questions','forwards','readouts')


def full_prediction(score, prior):
    return np.where(score==.5,prior,score>.5)


@lru_cache(maxsize=24)
def parents(target,video):
    from scripts.a800_face_track_allocation import subset_metadata
    md = subset_metadata(target,video)
    d = (p for p,(_,t) in PAIRS.items() if t==target)
    sealed = read(STRICT/'full_seal.json')
    bank = {}
    for p in d:
        root = STRICT/p/video
        assert file_sha(root/'sealed.json')==sealed['units'][str(root)]
        bank[p] = mask_from_seal(Path(task(root,'STRICT')['folder']),md)
    obs = np.array(md['videos'][video]['observations'])
    episodes = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    return bank,obs,episodes


def apply(parent,p,index):
    choice = parent.copy()
    choice[index] = full_prediction(np.array(p),choice[index])
    return choice


def probabilities(packet, name):
    return np.array([r['p'] for r in packet['arms'][name]['rows']])


def read_packets():
    physical = read(OUT/'physical_seal.json')
    plan = read(OUT/'plan.json')
    assert physical['gt']==0 and physical['plan']==file_sha(OUT/'plan.json')
    rows = []
    for path,h in physical['files'].items():
        p = Path(path)
        assert file_sha(p)==h
        packet = read(p)
        item=packet['item']
        assert all(t and max(t)<=item['t'] for t in packet['frames'])
        a = packet['arms']
        assert a['JOINT']['canvas']==a['REVERSE']['canvas']==a['CANVAS']['canvas']
        assert a['ONE']['indices'][0]==a['TWO']['indices'][0]
        assert all(b['cost']['readouts']==len(b['rows']) for b in a.values())
        assert len({len(a[m]['rows']) for m in ('CROP','CANVAS','JOINT','REVERSE')})==1
        rows.append(packet)
    return sorted(rows,key=lambda x:(x['item']['target'],x['item']['video'],x['item']['t'],x['item']['query']))


def replay(items, cutoff=None):
    first = items[0]['item']
    t,v = first['target'],first['video']
    base,obs,queries = parents(t,v)
    raw = {}
    num = {p:.5 for p in base}
    den = {p:1. for p in base}
    for f, packets in groupby(items,key=lambda p:p['item']['t']):
        if cutoff is not None and f>cutoff:
            break
        # Count all of a frame's independent responses only after every forecast is fixed.
        increments = {p:np.zeros(2) for p in base}
        for packet in packets:
            item = packet['item']
            assert (item['target'],item['video'])==(t,v)
            cols = np.flatnonzero(obs[:,0]==f)
            ids = obs[cols,1]
            where = np.array([np.flatnonzero(ids==i).item() for i in item['tracks']])
            q = queries[item['query']]
            joint = probabilities(packet,'JOINT')
            dense = probabilities(packet,'CROP')
            local = probabilities(packet,'ONE')
            two = probabilities(packet,'TWO')
            one_index = packet['arms']['ONE']['indices']
            two_index = packet['arms']['TWO']['indices']
            assert one_index==two_index[:1] and len(set(two_index))==2
            j = one_index[0]
            one_called = where[one_index]
            both_called = where[two_index]
            scores = {}
            for direction, matrix in base.items():
                parent = matrix[q,cols]
                small = parent[where]
                prior = np.where(small,.75,.25)
                w = float(np.clip(num[direction]/den[direction],0,1))
                reads = dict(PARENT=parent.tolist(),
                             ONE=apply(parent,local,one_called).tolist(),
                             TWO=apply(parent,two,both_called).tolist(),
                             JOINT=apply(parent,joint,where).tolist(),
                             FIXED=apply(apply(parent,.5*prior+.5*joint,where),local,one_called).tolist(),
                             RECURSIVE=apply(apply(parent,prior+w*(joint-prior),where),local,one_called).tolist(),
                             DENSE=apply(parent,dense,where).tolist())
                match_count = small.sum()
                order = np.lexsort((ids[where],-joint))[:match_count]
                perm = parent.copy()
                perm[where] = False
                perm[where[order]] = True
                scores[direction] = dict(masks=reads,weight=w,count_parent=int(parent.sum()),count_matched=perm.tolist())
                increment = joint[j]-prior[j]
                increments[direction] += [increment*(local[0]-prior[j]),increment**2]
            raw[item['key']] = dict(target=t,video=v,t=f,query=item['query'],tracks=ids.tolist(),
                  inputs=where.tolist(),methods=scores,physical_sample=[int(ids[one_called[0]])])
        for direction,z in increments.items():
            num[direction]+=z[0]
            den[direction]+=z[1]
    return raw


def generate():
    guard = generation_guard()
    p = read_packets()
    assert len(p)==192
    files = {}
    count = 0
    for (t,v), samples in groupby(p,key=lambda f:(f['item']['target'],f['item']['video'])):
        samples=list(samples)
        out=replay(samples)
        f=int(np.median(np.unique([row['item']['t'] for row in samples])))
        prefix=replay(samples,cutoff=f)
        expected={key:r for key,r in out.items() if r['t']<=f}
        assert prefix==expected
        count += len(prefix)
        d=OUT/'replay'/t/(v+'.json')
        d.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(d,out)
        files[str(d)]=file_sha(d)
    assert not guard
    atomic_json(OUT/'before_GT.json',dict(output=files,physical=file_sha(OUT/'physical_seal.json'),
                half_prefix= count,gt=len(guard)))


@lru_cache(maxsize=24)
def truths(t,v):
    y = Truth(t,v)
    return y,{q['expression_id']:i for i,q in enumerate(y.md['episodes'])}


def audited_truth(t,v,q,f,ids):
    truth, qmap = truths(t,v)
    return np.isin(ids,list(truth.matches(qmap[q],f)))


def f1_array(x):
    den = 2*x[...,0]+x[...,1]+x[...,2]
    return np.divide(2*x[...,0],den,out=np.ones_like(den,dtype=float),where=den!=0)


def cluster_difference(d, metric, clusters):
    if PAIRS[d][1]=='KITTI-V2':
        return None
    units=sorted(clusters[d])
    a=np.array([[clusters[d][v][metric][i] for i in ('tp','fp','fn')] for v in units])
    b=np.array([[clusters[d][v]['TWO'][i] for i in ('tp','fp','fn')] for v in units])
    idx=np.random.RandomState(0).randint(len(units),size=(2000,len(units)))
    return np.percentile(f1_array(a[idx].sum(1))-f1_array(b[idx].sum(1)),[2.5,97.5]).tolist()


def report():
    seal=read(OUT/'before_GT.json')
    assert not seal['gt'] and seal['physical']==file_sha(OUT/'physical_seal.json')
    packets=read_packets()
    records={}
    for path,h in seal['output'].items():
        p=Path(path)
        assert h==file_sha(p)
        records.update(read(p))
    assert len(records)==len(packets)==192
    quality,costs,number,main=(defaultdict(Counter) for _ in range(4))
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    response_order=defaultdict(Counter)
    by_slot=defaultdict(Counter)
    for packet in packets:
        i=packet['item']
        t,v=i['target'],i['video']
        x=records[i['key']]
        ids=np.array(x['tracks'])
        y=audited_truth(t,v,i['query'],i['t'],ids)
        subset=np.array(x['inputs'])
        assert ids[subset].tolist()==i['tracks']
        gold=y[subset]
        a,b=probabilities(packet,'JOINT'),probabilities(packet,'REVERSE')
        gap=np.abs(a-b)
        response_order[t].update(n=len(a),disagreements=int(((a>.5)!=(b>.5)).sum()),l1=float(gap.sum()))
        ordered=sorted(packet['arms']['JOINT']['rows'], key=lambda z:z['position'])
        for j,row in enumerate(ordered):
            val=float(row['p'])
            by_slot[t,j+1].update(n=1,candidate_pos=int(gold[j]),predicted_pos=int(val>.5),
                                  correct=int((val>.5)==gold[j]),brier=(val-float(gold[j]))**2)
        for name in ARMS:
            d=packet['arms'][name]
            stat=costs[t,name]
            c=d['cost']
            stat.update({k:c[k] for k in QUANTITIES})
            stat['peak']=max(stat['peak'],c['peak'])
            if name in ('ONE','TWO'):
                continue
            probability=probabilities(packet,name)
            outcome(quality[t,name],gold,probability)
            quality[t,name]['exact']+=int(np.array_equal(probability>.5,gold))
        for d,model in x['methods'].items():
            for name,mask in model['masks'].items():
                cluster=v.rsplit('_c',1)[0] if t=='SportsMOT' else v
                for stat in (main[d,name],grouped[d][cluster][name]):
                    outcome(stat,y,np.array(mask,float))
            held=np.array(model['count_matched'],bool)
            base=np.array(model['masks']['PARENT'],bool)
            assert held.sum()==base.sum()==model['count_parent']
            number[d].update(rows=int(base.sum()),parent_tp=int((base&y).sum()),joint_tp=int((held&y).sum()))
    c=read(OUT/'physical_seal.json')
    toys={}
    for name,h in c['synthetic'].items():
        p=OUT/f'synthetic_{name}.json'
        assert file_sha(p)==h
        toys[name]={q:{z['label']:z['p'] for z in sample['rows']} for q,sample in read(p).items()}
    costs_table=[]
    raw_rows=[]
    for t in DOMAINS:
        for a in ARMS:
            stat=costs[t,a]
            costs_table.append([t,a,*[stat[k] for k in ('questions','forwards','readouts','visual_tokens','language_tokens',
                                       'total','model')],stat['peak']/2**30])
            if (t,a) in quality:
                q=quality[t,a]
                raw_rows.append([t,a,q['samples'],q['tp'],q['fp'],q['fn'],f1(q),q['brier']/q['samples'],q['exact']/q['lists']])
    comparison=[]
    intervals={}
    gates={}
    for d in PAIRS:
        for m in READS:
            a=main[d,m]
            diff=f1(a)-f1(main[d,'TWO'])
            iv=cluster_difference(d,m,grouped) if m!='TWO' else None
            if m=='RECURSIVE':
                intervals[d]=iv
            comparison.append([d,m,a['lists'],a['tp'],a['fp'],a['fn'],f1(a),a['macro']/a['lists'],diff,ci(iv)])
    for t in DOMAINS:
        directions=[d for d,(_,target) in PAIRS.items() if target==t]
        old=costs[t,'TWO']['total']
        wall=(costs[t,'JOINT']['total']+costs[t,'ONE']['wall'])/old
        standalone=(costs[t,'JOINT']['total']+costs[t,'ONE']['total'])/old
        micro=all(f1(main[d,'RECURSIVE'])>=f1(main[d,'TWO']) for d in directions)
        wins=all(main[d,'RECURSIVE']['macro']>main[d,'TWO']['macro'] for d in directions)
        gates[t]={'ratio':wall,'ratio_without_shared_preprocessing':standalone,'higher_list_mean':wins,'micro_nonnegative':micro,
                  'pass_gate':bool(wall<=1.10 and micro and wins and t!='Dance')}
    flags=any(r['pass_gate'] for r in gates.values())
    by_target=lambda obj:{'/'.join(map(str,k)):dict(v) for k,v in sorted(obj.items())}
    total_forward=sum(v['forwards'] for v in costs.values())
    total_sample=sum(v['questions'] for v in costs.values())
    total_read=sum(v['readouts'] for v in costs.values())
    calibration=sum(1 for p in packets if p['prefix_control'] is not None)
    data=dict(quality=by_target(quality),costs=by_target(costs),tracking=by_target(main),
              order=response_order,slot=by_target(by_slot),fixed_count=number,gate=gates,passed=flags,
              synthetic=toys,probe_calls=len(toys)*2,prefix_checks=calibration,calls=total_sample,forwards=total_forward,
              labels=total_read,paired=intervals,frames=96,lists=192,gt_open_attempts=0,source=file_sha(OUT/'before_GT.json'))
    atomic_json(PUBLIC/(NAME+'.json'),data)
    lines=[
        '# 同一接触表上，独立读取多个物理候选的二元答位',
        f'96 帧、192 个开发列表，六种真实物理臂合计 {total_sample:,} 个样本、{total_forward:,} 次模型批次调用、{total_read:,} 项判断。'
        f'成本另计 {len(toys)*2} 次合成前向和 {calibration} 次第一个答位前缀核对。'
        f'与双单框比较的闭环扩展规则{"通过" if flags else "未通过"}。生成阶段 GT 打开 0。',
        table(['目标','读出','候选','TP','FP','FN','微 F1','Brier','名单完全正确率'],raw_rows),
        table(['目标','正常逆序判断数','决定翻转','平均绝对概率差'],
              [[t,b['n'],b['disagreements'],b['l1']/b['n']] for t,b in response_order.items()]),
        table(['目标','答位','候选数','真匹配','软答判正','判对','Brier'],
              [[t,pos,a['n'],a['candidate_pos'],a['predicted_pos'],a['correct'],a['brier']/a['n']] for (t,pos),a in sorted(by_slot.items())]),
        '## 同费名额和名单',
        table(['方向','读出','列表','TP','FP','FN','完整候选微 F1','平均列表 F1','减双单框微 F1','视频聚类 CI'],comparison),
        table(['方向','保持原人数','父名单 TP','联合重排 TP'],[[d,*[number[d][k] for k in ('rows','parent_tp','joint_tp')]] for d in PAIRS]),
        '## 实测费用',
        table(['目标','臂','独立样本','实际模型批次','答位','视觉 token','语言 token','含预处理墙秒','模型秒','峰值 GiB'],costs_table),
        table(['目标','共享裁剪下联合+一问时延比','独立准备时延比','两源列表均值均赢','两源微 F1 均不降','扩展'],
              [[t,g['ratio'],g['ratio_without_shared_preprocessing'],g['higher_list_mean'],g['micro_nonnegative'],g['pass_gate']] for t,g in gates.items()]),
        '联合臂从同一序列的三个或四个答位取 logits。靠后的答位只接收固定占位，不接收前项教师预测。'
        '逆序重排保留相同图像，修改问题中明示的顺序及预填的答位顺序。'
        '用全体官方候选的一对一匹配作真值。CROP/CANVAS 等原始探针质量只在面板内比较，完整名单评测保留面板外父输出。'
        'TWO 合批一遍，联合加一问分两遍前向，对两者同时报告实际样本与 GPU 批次。'
        '组合时延以共享已准备好的对应单人裁剪计算，并列报告不共享的费用。双单框分摊了整个面板所有裁剪的准备费用，总耗时比对联合方案偏有利。主表属于共享卡开发帧探针，完整长视频 HOTA 和冷启动需另测。',
        '[预注册](face_parallel_ballot_protocol_20261201.md) · [机器结果](face_parallel_ballot_20261201.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    print(gates, flush=True)


if __name__=='__main__':
    {'generate':generate,'report':report}[sys.argv[1]]()
