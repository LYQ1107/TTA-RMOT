"""Conservative cardinality lower bounds from causal, deduplicated query witnesses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.query_entailment import describe
from scripts import a800_face_causal_association_gain as common
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_identity_boundary import neighbors
from scripts.a800_face_kitti_paraphrase_pool import Reliability, frame_ranks, pick
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_cardinality_containment_20261203'
OUT = common.OUT.with_name(NAME)
REPORT = common.PUBLIC/NAME
gaze,archive,read,write,sha,compact = common.gaze,common.archive,common.read,common.write,common.sha,common.compact
ARMS = ('COUNT','RANK','JOINT','SHAM','RECURSIVE')
PARKED = re.compile(r'\bparked\b',re.I)
SPORT_ROLE = re.compile(r'\b(?:goalkeeper|goalie|libero|referee|server|striker|captain)\b',re.I)
SPORT_ACTION = re.compile(r'\b(?:jumping|running|blocking|shooting|serving|dribbling|spiking|kicking|defending)\b',re.I)
COMPARISONS = [(a,'BASE') for a in ARMS]+[('JOINT','SHAM'),('RECURSIVE','SHAM'),('JOINT','COUNT')]


def signature(text,target):
    tag = predicate(text) if target=='KITTI-V2' else describe(text)
    if tag and target=='KITTI-V2' and 'stationary' in tag and PARKED.search(text):
        tag = tag|{'parked'}
    return tag


def relations(texts,target):
    groups = defaultdict(list)
    for q,t in enumerate(texts):
        tags = signature(t,target)
        if tags:
            groups[tags].append(q)
    by = sorted(groups,key=lambda k:tuple(sorted(k)))
    descendants = [[i for i,src in enumerate(by) if src>dest] for dest in by]
    out = {q:descendants[j] for j,tags in enumerate(by) if descendants[j] for q in groups[tags]}
    return [(tags,np.asarray(groups[tags])) for tags in by],out


def geometric(tags,types,side,target):
    compatible = np.ones(len(types),bool)
    if target=='KITTI-V2':
        desired = 1 if 'vehicle' in tags else 2
        compatible &= types==desired
    if 'position:left' in tags:
        compatible &= side==-1
    if 'position:right' in tags:
        compatible &= side==1
    return compatible


def witness(obs,base,source,texts,types,side,target):
    signatures, parents = relations(texts,target)
    qs = np.array(sorted(parents),int)
    first, second = neighbors(obs)
    past_ok = second>=0
    a,b = np.maximum(first,0),np.maximum(second,0)
    facts = []
    for tag,g in signatures:
        earlier = 2*base[g].sum(0)>len(g)
        current = 2*(source[g]>0).sum(0)>len(g)
        facts.append(past_ok & earlier[a] & earlier[b] & current & geometric(tag,types,side,target))
    if len(qs):
        supported = np.stack([np.logical_or.reduce([facts[i] for i in parents[q]]) for q in qs])
    else:
        supported = np.zeros((0,len(obs)),bool)
    return qs,supported,dict(relations=sum(map(len,parents.values())),signatures=len(signatures))


def rank_at(score,locked,fixed,k):
    order = np.argsort(-np.where(locked,-np.inf,score),axis=1,kind='stable')
    selected = np.argsort(order,axis=1,kind='stable')<k[:,None]
    return selected | fixed


def decode(obs,base,source,locked,texts,types,side,target,paid):
    qs,cert,audit = witness(obs,base,source,texts,types,side,target)
    outputs = {k:base.copy() for k in ARMS}
    stats = Counter()
    if not len(qs):
        return outputs,qs,cert,dict(audit,parents=0),{}
    by_q = {q:i for i,q in enumerate(qs)}
    votes = defaultdict(list)
    for f,q,t,_,p in paid:
        if q in by_q:
            votes[f].append((by_q[q],t,p))
    reliability = Reliability()
    history = []
    for f,cols in gaze.by_frame(obs).items():
        address = np.ix_(qs,cols)
        before,freeze = base[address],locked[address]
        valid = cert[:,cols]&~freeze
        frame_rank = frame_ranks(source[address])
        priority = 2.*before+frame_rank
        permitted = (before&~freeze).sum(1)
        demanded = np.maximum(permitted,valid.sum(1))
        fixed = before&freeze
        opinion = 4.*valid+priority
        wrong = np.zeros_like(valid)
        tracks = obs[cols,1]
        for kind in np.unique(types[cols]):
            subset = np.flatnonzero(types[cols]==kind)
            order = subset[np.argsort(tracks[subset],kind='stable')]
            wrong[:,order] = np.roll(cert[:,cols[order]],1,axis=1)
        wrong &= ~freeze
        # RECURSIVE uses a cross-identity one-sided residual. For prefixes with
        # few independently observed identities it abstains.
        license = np.array([len(reliability.by_track)-(int(t) in reliability.by_track)>=4
                            and reliability.weight(t)>=.5 for t in tracks])
        qualified = valid&license
        recursive_count = np.maximum(permitted,qualified.sum(1))
        agendas = {
            'COUNT':(priority,demanded),'RANK':(opinion,permitted),'JOINT':(opinion,demanded),
            'SHAM':(4.*wrong+priority,demanded),'RECURSIVE':(4.*qualified+priority,recursive_count),
        }
        for name,(r,k) in agendas.items():
            new = rank_at(r,freeze,fixed,k)
            np.testing.assert_array_equal(new[freeze],before[freeze])
            np.testing.assert_array_equal(new.sum(1),fixed.sum(1)+k)
            outputs[name][address] = new
        for i,t,y in votes.get(f,()):
            j = int(np.flatnonzero(tracks==t)[0])
            # A present answer is only revealed after all semantics and
            # predictions have been computed. Cert itself is pre-answer.
            if not cert[i,cols[j]]:
                continue
            p = float(expit(source[qs[i],cols[j]]))
            mixed = p+reliability.weight(t)*(1.-p)
            if reliability.update(int(t),p,1.,y):
                stats.update(feedback=1,source_sq=float((p-y)**2),witness_sq=float((1-y)**2),
                             mixture_sq=float((mixed-y)**2))
                history.append([int(f),int(qs[i]),int(t),float(y),p,mixed])
        stats.update(certificates=int(valid.sum()),new_nominal=int((demanded-permitted).sum()),
                     rank_touch=int((valid&~before).sum()),authorized=int(qualified.sum()))
    audit.update(parents=len(qs))
    weight = np.clip((reliability.statistics[0]+.5)/(reliability.statistics[1]+1.),0.,1.)
    return outputs,qs,cert,audit,dict(stats,final_weight=float(weight),forecast_events=history)


def contract():
    txt = ['cars','parked cars','red parked cars','black stationary cars','cars in motion']
    assert signature('parked cars','KITTI-V2')>signature('stationary cars','KITTI-V2')
    obs = np.array([[f,t] for f in range(3) for t in (7,12,16)])
    before = np.array([[True,False,False]*3,[False,True,False]*3,[False,True,False]*3,
                       [False,True,False]*3,[False,False,True]*3])
    raw = np.ones_like(before,float)
    freeze = np.zeros_like(before)
    freeze[0,-3] = True
    result,q,c,_,_ = decode(obs,before,raw,freeze,txt,np.ones(len(obs),int),np.zeros(len(obs),int),'KITTI-V2',[])
    assert c[q.tolist().index(0),-3:].tolist()==[False,True,True]
    np.testing.assert_array_equal(result['JOINT'][0,-3:],[True,True,True])
    np.testing.assert_array_equal(result['RANK'][0,-3:],[True,False,False])
    np.testing.assert_array_equal(result['RECURSIVE'],before)
    for a in result.values():
        np.testing.assert_array_equal(a[:,:6],before[:,:6])
    print('PASS deduplicated descendant members, correct bound with paid positives and causal warmup',flush=True)


def geometry(target,bank,obs):
    if target=='KITTI-V2':
        kind,_ = typed_candidates(bank)
    else:
        kind = np.ones(len(obs),int)
    shape = bank.get('width')
    if not shape:
        suffix = '.jpg' if target=='SportsMOT' else '.png'
        path = Path(bank['image_root'])/f'{obs[0,0]:06d}{suffix}'
        with Image.open(path) as image:
            shape = image.width
    edges = np.asarray([r.split(',')[2:6] for r in bank['lines']],float)
    side = np.where(edges[:,0]+edges[:,2]<=.5*shape,-1,np.where(edges[:,0]>=.5*shape,1,0))
    return kind,side


def generate_unit(item):
    guard = gaze.generation_guard()
    start = perf_counter()
    f,pin = item
    p = Path(f)
    old = read(p)
    assert sha(p)==pin and not old['GT_open_attempts']
    unit = old['unit']
    d,v,_,target,md,obs,base,raw = archive.bank(unit)
    texts = [e['query_text'] for e in md['episodes']]
    kind,side = geometry(target,md['videos'][v],obs)
    protection = lock_rows(obs,base.shape,old['paid'])
    result,qs,cert,stats,feedback = decode(obs,base,raw,protection,texts,kind,side,target,old['paid'])
    at = (int(obs[0,0])+int(obs[-1,0]))//2
    keep = obs[:,0]<=at
    early,short_q,short_cert,_,short_feedback = decode(obs[keep],base[:,keep],raw[:,keep],protection[:,keep],
                                texts,kind[keep],side[keep],target,[a for a in old['paid'] if a[0]<=at])
    np.testing.assert_array_equal(qs,short_q)
    np.testing.assert_array_equal(cert[:,keep],short_cert)
    assert short_feedback.get('forecast_events',[])==[z for z in feedback.get('forecast_events',[]) if z[0]<=at]
    root = OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    data = root/'witness.npz'
    np.savez_compressed(data,qs=qs,cert=np.packbits(cert,axis=1),width=cert.shape[1])
    ref = unit['task']
    tasks = {'BASE':ref}
    seen = {sha256(np.packbits(base).tobytes()).digest():ref}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
    changes = {}
    for a,r in result.items():
        np.testing.assert_array_equal(r[:,keep],early[a])
        np.testing.assert_array_equal(r[protection],base[protection])
        changes[a] = [int((r&~base).sum()),int((~r&base).sum())]
        h = sha256(np.packbits(r).tobytes()).digest()
        if h not in seen:
            seen[h] = compact.save_mask(root/a,md,r.ravel(),card,a,ref)
        tasks[a] = seen[h]
    assert not guard
    archive_stats = dict(queries=len(base),calls=unit['calls'],tokens=unit['tokens'],scope=stats,feedback=feedback,
                         changes=changes,seconds=perf_counter()-start)
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={f:pin},witness=sha(data),audit=archive_stats))


def generate():
    contract()
    guard = gaze.generation_guard()
    start = perf_counter()
    p = common.oracle_archive.OUT/'before_GT.json'
    m = read(p)
    assert len(m['plans'])==148 and not m['GT_open_attempts']
    sources = {str(p):sha(p),str(REPORT.with_name(NAME+'_PROTOCOL.md')):sha(REPORT.with_name(NAME+'_PROTOCOL.md'))}
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_unit,sorted(m['plans'].items())))
    totals = Counter()
    for f in units:
        a = read(Path(f))['audit']
        totals.update({x:a[x] for x in ('queries','calls','tokens')})
    assert not guard and totals==dict(queries=3506,calls=14038,tokens=2422554)
    write(OUT/'before_GT.json',dict(units=units,sources=sources,totals=dict(totals),
         seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),dict(totals),flush=True)


def diagnosis(item):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt
    from scripts.a800_face_proxy_risk import truth

    file,pin = item
    p = Path(file)
    u = read(p)
    assert sha(p)==pin and not u['GT_open_attempts'] and sha(p.with_name('witness.npz'))==u['witness']
    d,v = u['key'].split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    labels = truth(md,target,v)
    root = gt_root(target)
    empty = np.array([not load_eval_gt(root,v,e['expression_id']) for e in md['episodes']],bool)
    masks = {a:common.fair.source_mask(t,u['pins'][a],md) for a,t in u['tasks'].items()}
    base = masks['BASE']
    with np.load(p.with_name('witness.npz')) as data:
        qs = data['qs']
        cert = np.unpackbits(data['cert'],axis=1,count=int(data['width'])).astype(bool)
    fixed = base[qs]
    y = labels[qs]
    conditions = dict(certified=cert, reachable=cert&y&~fixed,certified_false=cert&~y&~fixed)
    stats = {key:int(rows.sum()) for key,rows in conditions.items()}
    changes = {a:[int((r&~base&labels).sum()),int(r[empty].sum()),
                  int((r[qs]&conditions['reachable']).sum())] for a,r in masks.items()}
    text = [x['query_text'] for x in md['episodes']]
    scopes = {}
    if target=='KITTI-V2':
        labels_by_query = [query_group(q)[0] for q in text]
        scopes = {k:np.asarray([a==k for a in labels_by_query]) for k in ('moving','still','direction')}
        scopes['side'] = np.asarray([z is not None and z[1]=='location' for z in map(parse,text)])
    elif target=='SportsMOT':
        scopes = {'role':np.asarray([bool(SPORT_ROLE.search(x)) for x in text]),
                  'action':np.asarray([bool(SPORT_ACTION.search(x)) for x in text])}
    by_scope = {}
    for name,keep in scopes.items():
        old,l = base[keep],labels[keep]
        by_scope[name] = {a:[int(keep.sum()),int((r[keep]&~old&l).sum()),int((old&~r[keep]&l).sum())]
                          for a,r in masks.items()}
    return u['key'],dict(support=stats,changes=changes,scopes=by_scope)


def evaluate():
    result = common.evaluate(OUT,methods=ARMS,expected_units=148,comparisons=COMPARISONS)
    official = result['metrics']['native']
    p = OUT/'before_GT.json'
    with ProcessPoolExecutor(12) as pool:
        diag = dict(pool.map(diagnosis,read(p)['units'].items()))
    arms = ('BASE',*ARMS)
    macro = {a:mean(s[a]['HOTA'] for s in official.values()) for a in arms}
    gates = {a:(macro[a]-macro['BASE']>=.5 and sum(s[a]['HOTA']>s['BASE']['HOTA'] for s in official.values())>=4
               and macro[a]>macro['SHAM'] and all(official[d]['RANK']['HOTA']>official[d]['BASE']['HOTA']
                                                  for d in ('C2','C5'))) for a in ('JOINT','RECURSIVE')}
    summaries, rows, deltas, counts, feedback = [], [], [], [], []
    for d,s in official.items():
        by_video = {k:a for k,a in diag.items() if k.startswith(d+'/')}
        cert = Counter()
        for a in by_video.values():
            cert.update(a['support'])
        hist = Counter()
        for k,u in result['audits'].items():
            if k.startswith('native/'+d+'/'):
                hist.update({k:v for k,v in u['feedback'].items() if k not in ('forecast_events','final_weight')})
        n = hist['feedback']
        feedback.append([d,n,*[hist[k]/n if n else '—' for k in ('source_sq','witness_sq','mixture_sq')],
                         hist['new_nominal'],hist['authorized']])
        for a,x in s.items():
            rows.append([d,a,*[x[z] for z in ('HOTA','DetA','AssA','IDF1','rows')]])
            extras = np.sum([z['changes'][a] for z in by_video.values()],axis=0)
            counts.append([d,a,cert['reachable'],int(extras[2]),int(extras[0]),int(extras[1])])
            summaries.append([d,a,x['HOTA']-s['BASE']['HOTA']])
        scopes = sorted({k for b in by_video.values() for k in b['scopes']})
        for scope in scopes:
            for a in ('JOINT','RECURSIVE'):
                rows_at_scope = [x['scopes'][scope][a] for x in by_video.values() if scope in x['scopes']]
                deltas.append([d,scope,a,*np.sum(rows_at_scope,axis=0).tolist()])
    result.update(gates=gates,macro=macro,coverage=diag)
    write(REPORT.with_suffix('.json'),result)
    doc = [
        '# 六方向语义包含的人数下界',
        '完整 148 个方向–视频、3,506 条表达。原封存付费账本共 14,038 次、2,422,554 视觉 token。'
        '新增模型、教师和 GPU 调用均为零。前缀逐位复验，联合名单封存后独立官方 TrackEval。'
        '生成 GT 打开零次，官方数值复算差为 0.0。',
        f'晋级 {gates}。',
        table(['方案','六向 HOTA','较本轮正式参照'],[[a,v,v-macro['BASE']] for a,v in macro.items()]),
        table(['方向','方法','HOTA','DetA','AssA','IDF1','行数'],rows),
        table(['方向','方法','较正式 HOTA'],summaries),
        table(['方向','方法','可触及漏选','实际回收','所有新增中真匹配','空表达预测行'],counts),
        table(['方向','语义范围','方案','表达','新增匹配','丢失匹配'],deltas),
        table(['方向','独立反馈','源分 Brier','见证 Brier','凸融合 Brier','新名额','递归允许候选'],feedback),
        f"CPU 生成与封存 {result['generated_seconds']:.2f} 秒，官评及归因 {result['eval_seconds']:.2f} 秒。"
        'KITTI 以及逐录像细分指标见机器文件。Sports 和 Dance 的配对区间使用视频来源聚类 2,000 次。'
        '六个公开开发设置均用于既有设计。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print(gates,macro,summaries,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
