"""Measure a joint spatial and residual predicate readout at matched visual cost."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import softmax

from scripts import a800_face_kitti_clause_probe as clause
from scripts import a800_face_kitti_reference_line as probe
from scripts.a800_face_kitti_foreground_flow import sources
from scripts.a800_face_kitti_compound_halfspace import witnesses

NAME = 'face_kitti_categorical_clause_20261203'
OUT = clause.OUT.with_name(NAME)
ASK = ('JOINT','RESIDUAL','CATEGORICAL')
ARMS = ('JOINT','JOINT_GEOM','RESIDUAL_GEOM','CATEGORICAL','CATEGORICAL_GEOM')
HEADER = 'Look at the central boxed individual in the two views.'
LETTERS = 'ABCD'
STATEMENTS = (
    'The individual does not satisfy the description.',
    'The individual satisfies the description and is on the left of the first image.',
    'The individual satisfies the description and is on the right of the first image.',
    'The individual satisfies the description but the side cannot be determined.',
)
gaze, read, sha, write = clause.gaze, clause.read, clause.sha, clause.write


def permutation(frame, qid):
    seed = int(probe.digest('categorical',frame,qid)[:8],16)
    return np.random.RandomState(seed).permutation(len(LETTERS))


def render(arm,row,images,prompt,info,teacher):
    if arm != 'CATEGORICAL':
        return clause.variant(arm,row,images,prompt)
    order = permutation(row['frame'],row['query']['query_id'])
    choices = ' '.join(f'{label}. {STATEMENTS[i]}' for label,i in zip(LETTERS,order,strict=True))
    return images, f'{HEADER} Description: {row["residual"]}. {choices} Answer with one letter only.'


def observe(backend):
    tokenized = [backend.processor.tokenizer.encode(a,add_special_tokens=False) for a in LETTERS]
    assert all(len(item)==1 for item in tokenized)
    ids = [item[0] for item in tokenized]
    forward = backend.forward

    def scored(images,prompts):
        if not prompts[0].startswith(HEADER):
            rows = forward(images,prompts)
            for row in rows:
                row['extra_evidence'] = dict(language_tokens=row['language_tokens'])
            return rows
        values = []

        def capture(_,args,kwargs,output):
            values.extend(output.logits[:,-1,ids].detach().float().cpu().tolist())

        hook = backend.model.register_forward_hook(capture,with_kwargs=True)
        try:
            rows = forward(images,prompts)
        finally:
            hook.remove()
        assert len(rows)==len(values)
        for row,v in zip(rows,values,strict=True):
            row['extra_evidence'] = dict(logits=v,language_tokens=row['language_tokens'])
        return rows

    backend.forward = scored


def candidates(video,obs,queries,excluded):
    frames = gaze.by_frame(obs)
    available = [int(t) for t,rows in frames.items() if len(rows)>=2 and t not in excluded]
    spans = np.linspace(int(obs[:,0].min()),int(obs[:,0].max())+1,13)
    pool = defaultdict(list)
    texts = [q['query_text'] for q in queries]
    for i,(kind,side,*_) in clause.compound.clauses(texts).items():
        residual = clause.residual(texts[i])
        if residual is not None:
            pool[side].append((queries[i],residual,kind))
    output,empty = [],0
    for lo,hi in zip(spans[:-1],spans[1:],strict=True):
        in_span = [t for t in available if lo<=t<hi]
        if not in_span:
            empty += 1
            continue
        t = min(in_span,key=lambda a:(abs(a-.5*(lo+hi)),a))
        tracks = sorted(int(k) for k in obs[frames[t],1])
        for side in (-1,1):
            query,residual,kind = min(pool[side],key=lambda q:probe.digest(video,t,side,q[0]['query_id']))
            output.append(dict(frame=t,query=query,residual=residual,kind=kind,side=side,tracks=tracks))
    assert len(output)==2*(12-empty) and not ({r['frame'] for r in output}&excluded)
    return output,empty


def reorder(logits,frame,qid):
    return softmax(np.asarray(logits,dtype=float)[...,np.argsort(permutation(frame,qid))],axis=-1)


def contract():
    frame,qid = 42,'people-left'
    order = permutation(frame,qid)
    expected = np.log([.3,.4,.2,.1])
    np.testing.assert_allclose(reorder(expected[order],frame,qid),[.3,.4,.2,.1])
    row = dict(frame=frame,query=dict(query_id=qid),residual='blue cars')
    pixels = ['peri','fovea']
    out,text = render('CATEGORICAL',row,pixels,'',None,None)
    assert out is pixels and 'blue cars' in text and all(state in text for state in STATEMENTS)
    print('PASS letter permutation, probability mass including UNKNOWN, and identical views',flush=True)


def plan():
    guard = gaze.generation_guard()
    contract()
    prior = clause.OUT/'plan.json'
    old = read(prior)
    pins = read(clause.OUT/'before_GT.json')
    assert not pins['GT_open_attempts'] and pins['plan']==sha(prior)
    asset = clause.compound.full.OUT/'plan.json'
    cases = {}
    for u in read(asset)['cases']:
        c = u['case']
        if c['pair'] != 'C2':
            continue
        v = c['evaluated_video']
        p = Path(c['temporal_queries'])
        assert sha(p)==c['temporal_queries_sha256']
        meta = gaze.subset_metadata(probe.TARGET,v)
        obs = np.asarray(meta['videos'][v]['observations'])
        queries = read(p)['queries']
        assert [q['query_id'] for q in queries]==[e['expression_id'] for e in meta['episodes']]
        lists,empty = candidates(v,obs,queries,{r['frame'] for r in old['cases'][v]['lists']})
        cases[v] = dict(lists=lists,empty_intervals=empty,query_sha=sha(p))
    assert len(cases)==4 and not guard
    write(OUT/'plan.json',dict(cases=cases,upstream=sha(asset),exclusion=sha(prior),GT_open_attempts=0))
    print({v:(len(r['lists']),sum(len(q['tracks']) for q in r['lists'])) for v,r in cases.items()},flush=True)


def worker(video):
    probe.worker(video,output=OUT,arms=ASK,render=render,observe=observe)


def launch():
    probe.launch(output=OUT,module='scripts.a800_face_kitti_categorical_clause')


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    seal = OUT/'before_GT.json'
    ledger = read(seal)
    plan_path = OUT/'plan.json'
    assert ledger['plan']==sha(plan_path) and not ledger['GT_open_attempts']
    plans, parent = read(plan_path)['cases'], sources()[0]
    by, costs, unknown = {}, [], {}
    for video,pin in ledger['pins'].items():
        folder = OUT/video
        receipt = folder/'sealed.json'
        z = read(receipt)
        assert sha(receipt)==pin and not z['GT_open_attempts']
        assert sha(folder/'scores.json')==z['scores_sha'] and z['plan']==ledger['plan']
        md = gaze.subset_metadata(probe.TARGET,video)
        bank = md['videos'][video]
        obs = np.asarray(bank['observations'])
        side, kinds, *_ = witnesses(video,bank,obs)
        ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
        addresses = {tuple(x):i for i,x in enumerate(obs)}
        official = {}
        for d in ('C2','C5'):
            path, pin = parent[d,video]
            assert sha(Path(path))==pin
            unit = read(Path(path))['unit']
            pred = Path(unit['task']['folder'])
            assert sha(pred/'predictions_seal.json')==unit['seal_sha256']
            official[d] = gaze.mask_from_seal(pred,md)
        labels = truth(md,probe.TARGET,video)
        rules = {(row['frame'],row['query']['query_id']):row for row in plans[video]['lists']}
        grouped = defaultdict(list)
        language = dict.fromkeys(ASK,0)
        for row in read(folder/'scores.json'):
            arms = row['arms']
            assert len({(arm['visual'],arm['tokens']) for arm in arms.values()})==1
            for key,a in arms.items():
                language[key] += a['language_tokens']
            grouped[row['frame_id'],row['query_id']].append(row)
        assert set(grouped)==set(rules)
        lists = []
        uncertainties = []
        for (t,q),items in grouped.items():
            rr = rules[t,q]
            tracks = [r['track_id'] for r in items]
            ix = [addresses[t,k] for k in tracks]
            i = ids[q]
            allowed = (side[ix]!=-rr['side']) & (kinds[ix]==rr['kind'])
            a,b = (np.array([r['arms'][key]['prob'] for r in items]) for key in ASK[:2])
            c = reorder([r['arms']['CATEGORICAL']['logits'] for r in items],t,q)
            direct = c[:,1 if rr['side']==-1 else 2]
            geom = c[:,1:].sum(axis=1)*allowed
            uncertainties.extend(c[:,3])
            lists.append(dict(truth=np.asarray(labels[i,ix],bool),track_ids=tracks,
                              counts={d:int(mask[i,ix].sum()) for d,mask in official.items()},
                              prob=dict(zip(ARMS,(a,a*allowed,b*allowed,direct,geom),strict=True))))
        by[video] = lists
        unknown[video] = dict(candidates=len(uncertainties),unknown_mass=float(np.mean(uncertainties)),
                              uncertain=int((np.asarray(uncertainties)>=.5).sum()),
                              empty_intervals=plans[video]['empty_intervals'])
        for arm,a in z['costs'].items():
            costs.append([video,arm,z['physical_gpu'],a['samples'],a['tokens'],language[arm],a['forward'],a['wall']])

    merged = probe.metrics([r for rows in by.values() for r in rows],ARMS)
    stats = {'全部':merged, **{v:probe.metrics(r,ARMS) for v,r in by.items()}}
    a,b = (merged[f'{k}_GEOM'] for k in ('CATEGORICAL','RESIDUAL'))
    gates = dict(Brier=a['Brier']<b['Brier'],TP=a['TP']>=b['TP'],
                 **{d:a['matches'][d]>b['matches'][d] for d in ('C2','C5')})
    result = dict(metrics=stats,cost=costs,unknown=unknown,gates=gates,
                  passed=all(gates.values()),before_GT=sha(seal),GT_open_attempts=0)
    public = clause.compound.full.run.PUBLIC/NAME
    write(public.with_suffix('.json'),result)
    table = probe.table
    public.with_suffix('.md').write_text('\n\n'.join([
        '# KITTI 联合谓词的单次四态读出',
        f'四个 DEV 视频，未使用旧剩余谓词探针的检查帧。预注册晋级结果为 {result["passed"]}。'
        '固定人数来自两向已封存正式名单。',
        table(['范围','臂','Brier','帧内 AUROC','TP','FP','FN','固定 C2 命中','固定 C5 命中'],
              [[location,k,m['Brier'],m['macro_AUC'],m['TP'],m['FP'],m['FN'],m['matches']['C2'],m['matches']['C5']]
               for location,rows in stats.items() for k,m in rows.items()]),
        table(['视频','问法','GPU','调用','视觉 token','语言 token','forward 秒','墙钟秒'],costs),
        table(['视频','候选','平均未知概率','未知概率 ≥0.5','空区间'],
              [[v,*z.values()] for v,z in unknown.items()]),
        '问答先封存再匹配，生成 GT 打开为零。各臂按原帧号、同视野哈希和视觉 token 对齐。'
        '本结果只用于诊断真实答复和同帧排名，没有产生完整视频追踪成绩。',
        f'[原登记]({NAME}_PROTOCOL.md)'
    ])+'\n')
    print(merged,gates,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('plan','launch','worker','evaluate'))
    parser.add_argument('video',nargs='?')
    args = parser.parse_args()
    if args.phase == 'worker':
        worker(args.video)
    else:
        globals()[args.phase]()
