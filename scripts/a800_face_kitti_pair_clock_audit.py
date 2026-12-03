"""Separate local teacher confirmation from propagation in the sealed pair-clock run."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_pair_clock as run
from scripts.a800_face_kitti_boundary_comparison import group_queries
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_proxy_risk import truth

OUT=run.OUT
REPORT=run.REPORT.with_name(run.NAME+'_AUDIT')
read,write,sha=run.read,run.write,run.sha
gaze=run.gaze


def changed_locations(obs,queries,replace):
    """The current and ten later frames of a continuous queried identity."""
    positions=defaultdict(dict)
    for i,(f,t) in enumerate(obs):
        positions[int(t)][int(f)]=i
    now=np.zeros((queries,len(obs)),bool)
    window=np.zeros_like(now)
    for q,f,t in replace:
        frame_to_index=positions[t]
        now[q,frame_to_index[f]]=True
        for u in range(f,f+11):
            if u not in frame_to_index:
                break
            window[q,frame_to_index[u]]=True
    return now,window


def unit(item):
    file,h=item
    p=Path(file)
    assert sha(p)==h
    record=read(p)
    assert not record['GT_open_attempts']
    root=p.parent
    d,v=record['key'].split('/')
    proof=read(root/'paid_seal.json')
    for n,name in proof['files'].items():
        assert sha(root/n)==name
    paid=run.balanced.packed_read(root/'answers.json.gz')
    proposals=run.balanced.packed_read(root/'proposals.json.gz')
    m=gaze.subset_metadata(run.TARGET,v)
    obs=np.asarray(m['videos'][v]['observations'])
    y=truth(m,run.TARGET,v)
    labels=[x['expression_id'] for x in m['episodes']]
    cols={tuple(r):i for i,r in enumerate(obs)}
    groups=group_queries(m)
    original=gaze.mask_from_seal(Path(record['tasks']['P']['folder']),m)
    improvement=run.official.fair.source_mask(record['tasks']['PAIR'],record['pins']['PAIR'],m)
    fixed=run.official.fair.source_mask(record['tasks']['PAIR_AT_P'],record['pins']['PAIR_AT_P'],m)
    witness={(int(x['frame_id']),x['query_id'],int(x['track_id'])):float(x['probability']) for x in paid}
    pair_out=defaultdict(Counter)
    pair_addr=[]
    for r in proposals:
        f,q,j,k = r['frame'],r['query'],r['inc'],r['out']
        j0,k0=cols[f,j],cols[f,k]
        a,b=bool(y[q,j0]),bool(y[q,k0])
        p,jp=r['qwen_inside'],r['qwen_outside']
        assert p==witness[f,labels[q],j] and jp==witness[f,labels[q],k]
        acts=jp>p
        pair_addr.extend((q,f,t) for t in set(r['old'])|{j,k})
        categories=(('ALL','DONOR_RECENT') if r['strong_repeat'] else ('ALL','NO_RECENT_DONOR'))
        for tag in (*categories,*groups[labels[q]]):
            out=pair_out[tag]
            out.update(pairs=1,mixed=int(a!=b),can_improve=int(b and not a),
                       correct_order=float(acts==(b and not a)) if a!=b and jp!=p else .5 if a!=b else 0.,
                       same_sig=int(jp>=.8 and p<=.2),strong_improve=int(jp>=.8 and p<=.2 and b and not a),
                       strong_damage=int(jp>=.8 and p<=.2 and a and not b),
                       new_both=int(improvement[q,j0] and improvement[q,k0]),
                       new_swap=int(not improvement[q,j0] and improvement[q,k0]))
    assert len(proposals)==pair_out['ALL']['pairs']==record['audit']['policy'].get('pairs',0)
    now,short=changed_locations(obs,len(y),pair_addr)
    edits={}
    for name,bits in (('PAIR',improvement),('PAIR_AT_P',fixed)):
        gain,lose=bits&~original,original&~bits
        edits[name]={
            scope:[int(o[where].sum()) for o in (gain&y,lose&y,gain&~y,lose&~y)]
            for scope,where in (('AT_CHANGED_PAIR',now),('CONTINUOUS_10',short&~now),('OUTSIDE',~short))
        }
    return d,v,{k:dict(r) for k,r in pair_out.items()},edits


def evaluate():
    p=OUT/'before_GT.json'
    m=read(p)
    r=read(OUT/'official_receipts.json')
    assert not m['GT_open_attempts'] and r['predictions']==sha(p) and r['exact_recompute_error']==0
    assert all(sha(Path(k))==v for k,v in r['files'].items())
    with ProcessPoolExecutor(8) as pool:
        outcomes=list(pool.map(unit,sorted(m['units'].items())))
    aggregate=defaultdict(Counter)
    gain=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    for d,v,groups,edits in outcomes:
        for group,x in groups.items():
            for k in ('all',v):
                aggregate[d,k,group].update(x)
        for mode,scopes in edits.items():
            for tag,values in scopes.items():
                gain[d,mode,tag]+=values
    counts=[]
    for (d,v,scope),a in sorted(aggregate.items()):
        n=a['mixed']
        counts.append([d,v,scope,*[a[k] for k in ('pairs','mixed','can_improve','strong_improve','strong_damage','new_swap')],
                       a['correct_order']/n if n else None])
    edits=[[d,mode,tag,*v.tolist()] for (d,mode,tag),v in sorted(gain.items())]
    write(REPORT.with_suffix('.json'),dict(counts=counts,edits=edits,official_sha256=sha(OUT/'official_receipts.json'),
          source=sha(p),teacher_additional_calls=0,GT_diagnostic_only=True))
    body=[
        '# 原预算成对核验的直接与扩散作用',
        '【GT，仅诊断】所有换过的原地址与新地址均参与局部证据归因。已购教师的原生 Yes/No 软分不重新请求。',
        table(['方向','视频','查询与槽范围','提名对','一真一假','榜外真榜内假','强答可改对','强答可改错','新名单实际换位','有真假的教师顺序正确率'],counts),
        table(['方向','方法','影响范围','增加真','删真','增加假','删假'],edits),
        '所有改动相对原独立 F25。前十帧范围要求同物理 ID 连续可见。范围之外的变化包括闭式传播以及随后因果状态的变化。'
        '官方评测与名单诊断均已在预测封存后执行。',
        f'[主实验]({run.REPORT.name}.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    print('AUDIT',[x for x in counts if x[1]=='all' and x[2]=='ALL'],edits,flush=True)


if __name__=='__main__':
    evaluate()
