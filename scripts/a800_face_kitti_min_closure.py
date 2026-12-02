"""Causal weighted closure on the explicit KITTI query lattice."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from scripts import a800_face_causal_pareto_counts as order
from scripts import a800_face_kitti_coverage_audit as inputs
from scripts import a800_face_kitti_entailment_scope as language
from scripts.a800_face_causal_count_transport import native_scores
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_kitti_crossfit import direct_cells
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_observable_clock import blocks

NAME = 'face_kitti_min_closure_20261202'
OUT = inputs.OUT.with_name(NAME)
REPORT = inputs.REPORT.with_name(NAME)
gaze, read, write, sha = inputs.gaze, inputs.read, inputs.write, inputs.sha
ARMS = ('FIXED','ADAPT','SHAM','ADAPT_AT_P','P_AT_ADAPT')


def lattice(texts):
    detailed = [language.predicate(text) for text in texts]
    tags = []
    for tag,text in zip(detailed,texts,strict=True):
        if tag and any(x.startswith('position:') for x in tag) and inputs.side.cue(text) is None:
            tag = None
        tags.append(tag)
    edges = [(a,b) for a,x in enumerate(tags) if x
             for b,y in enumerate(tags) if y and a!=b and x>=y]
    group = []
    for tag in tags:
        if not tag:
            group.append(('other','other'))
            continue
        family = ('motion' if tag & {'moving','stationary'} else
                  'side' if any(x.startswith('position:') for x in tag) else
                  'generic' if tag <= {'vehicle','car','person'} else 'appearance')
        group.append(('vehicle' if 'vehicle' in tag else 'person',family))
    return tags, np.asarray(edges,dtype=int).reshape(-1,2), group


def sham_edges(edges,groups,video):
    selected = set(edges.ravel())
    permutation = np.arange(len(groups))
    seed = int(video)
    for kind in ('vehicle','person'):
        nodes = np.array([i for i,g in enumerate(groups) if i in selected and g[0]==kind],dtype=int)
        sequence = np.random.RandomState(seed).permutation(nodes)
        permutation[sequence] = np.roll(sequence,1)
    return permutation[edges]


def minimum_closure(prior, weight, locked, edges):
    # The graph includes transitive edges. A node lies in a contradictory region
    # iff reachable from a locked yes and can reach a locked no.
    u,v = edges.T
    forced_yes = locked & prior
    forced_no = locked & ~prior
    yes, no = forced_yes.copy(), forced_no.copy()
    yes[v[forced_yes[u]]] = True
    no[u[forced_no[v]]] = True
    conflict = yes & no
    valid = ~(conflict[u] | conflict[v])
    u,v = u[valid],v[valid]
    if not np.any(prior[u] & ~prior[v]):
        return prior.copy(),int(conflict.sum())
    n = len(prior)
    source, sink = n,n+1
    nodes = np.arange(n)
    hard = int(weight.sum())+1
    capacity = np.where(locked | conflict,hard,weight)
    start = np.where(prior,source,nodes)
    end = np.where(prior,nodes,sink)
    matrix = csr_matrix((np.r_[capacity,np.repeat(hard,len(u))],(np.r_[start,u],np.r_[end,v])),
                        shape=(n+2,n+2),dtype=np.int64)
    residual = matrix - maximum_flow(matrix,source,sink).flow
    residual.eliminate_zeros()
    reach = breadth_first_order(residual,source,directed=True,return_predecessors=False)
    mask = np.zeros(n,dtype=bool)
    mask[reach[reach<n]] = True
    assert np.array_equal(mask[locked|conflict],prior[locked|conflict])
    assert not np.any(mask[u] & ~mask[v])
    return mask,int(conflict.sum())


class Agreement:
    def __init__(self,group):
        self.group = group
        self.total = defaultdict(lambda:np.zeros(2))
        self.own = defaultdict(lambda:np.zeros(2))

    def factor(self,track,signs):
        keys = [(g,bool(y)) for g,y in zip(self.group,signs,strict=True)]
        values = {}
        for key in set(keys):
            others = self.total[key] - self.own.get((key,track),0.)
            values[key] = .5 + (2.+others[0])/(4.+others[1])
        return np.array([values[k] for k in keys])

    def add(self,query,track,decision,answer):
        key = self.group[query],bool(decision)
        point = [answer if decision else 1.-answer,1.]
        self.total[key] += point
        self.own[key,track] += point


def replay(obs,base,source,locked,events,edges,wrong,groups):
    result = {arm:base.copy() for arm in ARMS[:3]}
    affected = Counter()
    agreement = Agreement(groups)
    _,run,_ = blocks(obs)
    previous = {}
    audited = set()
    cost = np.rint(100*(1+np.abs(np.tanh(source/2)))).astype(np.int64)
    for frame,ix in gaze.by_frame(obs).items():
        tracks = dict(zip(obs[ix,1],ix,strict=True))
        for track,col in tracks.items():
            predicted = base[:,col]
            base_weight = cost[:,col]
            locks = locked[:,col]
            weight = np.rint(base_weight*agreement.factor(track,predicted)).astype(np.int64)
            for arm,weights,relation in (('FIXED',base_weight,edges),('ADAPT',weight,edges),('SHAM',weight,wrong)):
                value, conflicts = minimum_closure(predicted,weights,locks,relation)
                result[arm][:,col] = value
                affected[arm+'_conflict_cells'] += conflicts
        for q,track,answer in events.get(frame,()):
            col = tracks[track]
            key = (q,run[col])
            before = previous.get(track)
            if key not in audited and before is not None and obs[before,0]==frame-1:
                agreement.add(q,track,base[q,before],answer)
                affected['left_out_forecasts'] += 1
            audited.add(key)
        previous = tracks
    result['ADAPT_AT_P'] = order.project_framewise(order.operational_order(source,result['ADAPT'],obs),base,obs)
    result['P_AT_ADAPT'] = order.project_framewise(order.operational_order(source,base,obs),result['ADAPT'],obs)
    return result,affected


def contract():
    rng = np.random.RandomState(7)
    for _ in range(60):
        prior = rng.rand(6)>.5
        weights = rng.randint(1,10,6)
        locked = rng.rand(6)>.8
        edges = np.array([(i,j) for i in range(6) for j in range(i+1,6)],int)
        candidates = [np.array(mask) for mask in product((False,True),repeat=6)
                      if all(mask[i]<=mask[j] for i,j in edges)
                      and all(mask[j]==prior[j] for j in np.flatnonzero(locked))]
        pred, conflict = minimum_closure(prior,weights,locked,edges)
        if candidates:
            assert conflict==0
            optimum = min(weights[c!=prior].sum() for c in candidates)
            assert weights[pred!=prior].sum()==optimum
        else:
            assert conflict>0 and np.array_equal(pred[locked],prior[locked])
    a = Agreement([('person','side')])
    a.add(0,11,True,1.)
    np.testing.assert_array_equal(a.factor(11,[True]),[1.])
    np.testing.assert_array_equal(a.factor(12,[True]),[1.1])
    obs = np.array([[1,7],[1,8],[2,7],[2,8]])
    b = np.array([[True,True,False,True],[False,False,True,False]])
    z = np.zeros((2,4))
    edge = np.array([[0,1]])
    events = {2:[(0,7,.1)]}
    assert sham_edges(edge,[('person','side')]*2,'0005').tolist()==[[1,0]]
    args = (edge,edge,[('person','side')]*2)
    full,_ = replay(obs,b,z,z.astype(bool),events,*args)
    cut,_ = replay(obs[:2],b[:,:2],z[:,:2],z[:,:2].astype(bool),{},*args)
    assert all(np.array_equal(full[k][:,:2],cut[k]) for k in ARMS)
    print('PASS exact weighted cuts, protected conflicts, unknown track evidence and causal frame prefixes',flush=True)


def generate_video(job):
    guard = gaze.generation_guard()
    start = perf_counter()
    parent = job['task']
    direction,video = parent['pair'],parent['video']
    parent_dir = Path(parent['folder'])
    assert sha(parent_dir/'predictions_seal.json')==parent['prediction_manifest']
    root = OUT/'units'/direction/video
    receipt = root/'sealed.json'
    book, digest = job['books']['P']
    assert sha(Path(book))==digest
    if receipt.exists():
        saved = read(receipt)
        assert saved['parent']==dict(parent,method='P') and saved['book_sha']==digest and not saved['GT_open_attempts']
        for task in saved['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        return str(root),sha(receipt)
    md = gaze.subset_metadata('KITTI-V2',video)
    obs = np.asarray(md['videos'][video]['observations'])
    text = [q['query_text'] for q in md['episodes']]
    tags,edges,groups = lattice(text)
    wrong = sham_edges(edges,groups,video)
    idx = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    base = gaze.mask_from_seal(parent_dir,md)
    source = native_scores(direction,video,md)
    events, history = defaultdict(list),defaultdict(list)
    actions = read(Path(book))
    for a in actions:
        f,t,q = a['frame_id'],a['track_id'],idx[a['query_id']]
        assert max(a['causal_frames'])<=f
        events[f].append((q,t,a['probability']))
        history[q,t].append((f,a['probability']))
    locked = direct_cells(obs,len(idx),history)
    masks,counts = replay(obs,base,source,locked,events,edges,wrong,groups)
    early = obs[:,0] <= (obs[:,0].max()+obs[:,0].min())//2
    prefix,_ = replay(obs[early],base[:,early],source[:,early],locked[:,early],events,edges,wrong,groups)
    tasks, stats = [], {}
    for arm,mask in masks.items():
        np.testing.assert_array_equal(mask[:,early],prefix[arm])
        if arm in ARMS[:3]:
            np.testing.assert_array_equal(mask[locked],base[locked])
        stats[arm] = dict(added=int((mask&~base).sum()),removed=int((base&~mask).sum()))
        p = root/arm
        gaze.seal_mask(p,md,mask.ravel(),target='KITTI-V2',model=gaze.PAIRS[direction][0],method=arm,
                       GT_open_attempts=len(guard))
        gaze.verify_predictions(p)
        tasks.append(dict(pair=direction,video=video,method=arm,folder=str(p)))
    assert not guard
    write(receipt,dict(parent=dict(parent,method='P'),tasks=tasks,edits=stats,activity=counts,calls=len(actions),
                       covered=sum(x is not None for x in tags),edges=len(edges),book_sha=digest,
                       seconds=perf_counter()-start,GT_open_attempts=0))
    print(direction,video,dict(counts),stats,flush=True)
    return str(root),sha(receipt)


def generate():
    guard = gaze.generation_guard()
    original = inputs.OUT/'before_GT.json'
    records = read(original)
    assert len(records['units'])==8 and not records['GT_open_attempts']
    with ProcessPoolExecutor(max_workers=8) as pool:
        units = dict(pool.map(generate_video,records['units']))
    tasks = [t for root in units for t in read(Path(root)/'sealed.json')['tasks']]
    assert not guard and len(units)==8 and len(tasks)==40
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,source_sha=sha(original),GT_open_attempts=0))


def evaluate():
    source = OUT/'before_GT.json'
    master = read(source)
    assert not master['GT_open_attempts'] and master['source_sha']==sha(inputs.OUT/'before_GT.json')
    official = gaze.official_part(source,OUT/'official.json')['official']
    grouped = defaultdict(list)
    for path,h in master['units'].items():
        seal = Path(path)/'sealed.json'
        assert sha(seal)==h
        record = read(seal)
        assert not record['GT_open_attempts']
        grouped[record['parent']['pair']].append(record)
    scores, rows, accepted = {},[],{}
    for direction, records in sorted(grouped.items()):
        assert len(records)==4
        by_arm = defaultdict(list)
        for r in records:
            by_arm['P'].append(r['parent'])
            for t in r['tasks']:
                by_arm[t['method']].append(t)
        metrics = {}
        for arm in ('P',*ARMS):
            m,_,error = result(by_arm[arm])
            assert error==0
            metrics[arm] = m
            edits = [sum(r['edits'].get(arm,{}).get(k,0) for r in records) for k in ('added','removed')]
            rows.append([direction,arm,*[m[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50')],*edits])
        h = {k:m['HOTA'] for k,m in metrics.items()}
        ranks = [h['ADAPT_AT_P']-h['P'],h['ADAPT']-h['P_AT_ADAPT']]
        accepted[direction] = h['ADAPT']>=h['P']+.5 and h['ADAPT']>max(h['SHAM'],h['FIXED']) and min(ranks)>=0
        costs = Counter()
        for r in records:
            costs.update(r['activity'])
            costs['calls']+=r['calls']
        scores[direction] = dict(metrics=metrics,rank_delta=ranks,edits=costs,delta=h['ADAPT']-h['P'])
    write(REPORT.with_suffix('.json'),dict(scores=scores,accepted=accepted,receipt=sha(source),official=official,
          seconds=sum(r['seconds'] for records in grouped.values() for r in records),new_Qwen=0,GT_open_attempts=0))
    REPORT.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 付费保护的最小代价蕴含闭包',
        'C2/C5 各四个 DEV 视频。固定原候选、原付费证据及已封存父名单。预测先完整封存再独立官评。'
        '新增教师和 GPU 调用为零，复算 HOTA 误差为 0.0。',
        '首次生成中 0005 有类别未进入蕴含图，打乱对照的空索引误为浮点。修正索引类型后保留其余六个已封存单元。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','TP50','FP50','增行','减行'],rows),
        table(['方向','ADAPT−P','固定 P 人数排序差','固定 ADAPT 人数排序差','历史独立评价数','晋级'],
              [[d,x['delta'],*x['rank_delta'],x['edits']['left_out_forecasts'],accepted[d]]
               for d,x in scores.items()]),
        f'两方向等权 ADAPT 差 {mean(x["delta"] for x in scores.values()):+.6f} HOTA。KITTI 只有四个原视频，报告点估计。'
        f' [实验登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(accepted,[(d,x['delta'],x['rank_delta']) for d,x in scores.items()],flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
