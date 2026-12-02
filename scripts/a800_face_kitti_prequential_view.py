"""Prequential whole-frame view selection with class-disjoint physical witnesses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_kitti_scene_roi_stream as views
from scripts import a800_face_kitti_view_router as routed

NAME = 'face_kitti_prequential_view_20261202'
OUT = views.OUT.with_name(NAME)
SENSORS = ('ORIGINAL', *views.SENSORS)
ARMS = ('ORIGINAL', 'AUDIT_ONLY', 'FEEDBACK', 'NO_SOURCE', 'SHAM')
MIN_EXAMPLES = 4
MIN_GAIN = .01


class Witnesses:
    def __init__(self):
        self.totals = np.zeros((len(SENSORS),2,2))
        self.by_track = {}
        self.occupied = set()

    def update(self, sensor, tracks, labels, values):
        for track, label, value in zip(tracks, labels, values, strict=True):
            key = (sensor,track,label)
            if label < 0 or key in self.occupied:
                continue
            self.occupied.add(key)
            entry = np.array([1., (label-value)**2])
            self.totals[sensor,label] += entry
            self.by_track.setdefault(track,np.zeros_like(self.totals))[sensor,label] += entry

    def prior(self, active):
        totals = self.totals.copy()
        for track in set(active):
            if track in self.by_track:
                totals -= self.by_track[track]
        return totals

    def pick(self, active, probability):
        totals = self.prior(active)
        counts, squared = totals[...,0],totals[...,1]
        usable = (counts>=MIN_EXAMPLES).all(1)
        if not usable[0]:
            return 0,False
        losses = (squared+1)/(counts+4)
        rate = probability.mean()
        risk = losses@np.array([1-rate,rate])
        risk[~usable] = np.inf
        best = int(risk.argmin())
        return (best if risk[best]+MIN_GAIN < risk[0] else 0),bool(usable[1:].any())


def audit_assignment(pair, video, frame, weak):
    if (weak<0).all():
        return None
    digest = sha256(f'{NAME}:{pair}:{video}:{frame}'.encode()).digest()
    return int.from_bytes(digest[1:5], 'big')%len(SENSORS) if digest[0]%4==0 else None


def replay(batches, retrieve, arm, stop=None):
    hist = Witnesses()
    trace = []
    for item in batches:
        frame,ids,weak,belief,audit,order = item
        if stop is not None and frame>stop:
            break
        effective = weak
        if arm=='SHAM':
            effective = np.where((weak>=0)&(order==1),1-weak,weak)
        chance = np.where(effective>=0,effective,.5 if arm=='NO_SOURCE' else belief)
        used = 0
        eligible = False
        if arm!='ORIGINAL':
            if audit is not None:
                used = audit
            elif arm!='AUDIT_ONLY':
                used,eligible = hist.pick(ids,chance)
        observed = retrieve(used,frame)
        assert len(observed)==len(ids) and np.isfinite(observed).all()
        trace.append((frame,used,audit is not None,eligible,observed.tolist()))
        if audit is not None and arm in ('FEEDBACK','NO_SOURCE','SHAM'):
            hist.update(used,ids,effective,observed)
    return trace,hist.totals.tolist()


def contract():
    w = Witnesses()
    for j,probs in enumerate([[.4,.6],[.1,.9],[.5,.5]]):
        for i in range(5):
            w.update(j,[i,i],[0,1],probs)
            w.update(j,[i,i],[0,1],[.9,.1])
    assert w.prior([1,1])[1,1,0]==4 and w.prior([1,2])[0,0,0]==3
    assert w.pick([1],np.array([.4,.7]))==(1,True)
    assert w.pick([1,2],np.array([.4,.7]))==(0,False)
    it = [(1,[12],np.array([1]),np.array([.6]),None,np.array([0])),
          (2,[14],np.array([0]),np.array([.6]),2,np.array([0]))]
    seen = []
    def get(sensor,frame):
        seen.append((sensor,frame))
        return np.array([.7])
    full,_ = replay(it,get,'FEEDBACK')
    assert seen==[(0,1),(2,2)]
    partial,_ = replay(it,get,'FEEDBACK',stop=1)
    assert partial==full[:1] and seen[-1]==(0,1)
    print('PASS physical ID holdout, repeated anchors, balanced support, one receipt per frame and prefix',flush=True)


def prepare(item, md, addresses):
    c = item['case']
    pair,video = c['pair'],c['evaluated_video']
    bank = md['videos'][video]
    kinds,_ = views.typed_candidates(bank)
    index = {tuple(p):i for i,p in enumerate(bank['observations'])}
    query_ids = {q['expression_id']:j for j,q in enumerate(md['episodes'])}
    raw = views.native_scores(pair,video,md)
    anchors = []
    data = defaultdict(list)
    for i,row in enumerate(addresses):
        _,_,query,text,frame,track,_ = row
        pos = index[frame,track]
        q_kind,generic = views.intent(text)
        k = int(kinds[pos])
        # A missing predicate is treated as unknown except for pure class names.
        weak = (0 if q_kind and q_kind!=k else 1 if generic else -1)
        native = float(raw[query_ids[query],pos])
        assert np.isfinite(native)
        flip = sha256(f'{NAME}:sham:{pair}:{video}:{frame}:{query}:{track}'.encode()).digest()[0]%2
        data[frame].append((track,weak,.25+.5*expit(native),flip,i))
        anchors.append(weak)
    frames = {}
    batches = []
    for frame,rows in sorted(data.items()):
        track,weak,src,flip,idx = zip(*rows)
        y = np.array(weak,dtype=np.int8)
        batches.append((frame,track,y,np.array(src),audit_assignment(pair,video,frame,y),np.array(flip)))
        frames[frame] = list(idx)
    return batches,frames,anchors


def one(job):
    item,src,pin = job
    guard = views.generation_guard()
    c = item['case']
    pair,video = c['pair'],c['evaluated_video']
    assert views.file_sha(src)==pin
    paid = views.read(src)
    assert not paid['GT_open_attempts'] and len(paid['addresses'])==item['calls']
    md = views.v.subset_metadata(views.TARGET,video)
    batches,frames,anchors = prepare(item,md,paid['addresses'])
    prob = {name:np.array(paid['scores'][name]) for name in SENSORS}
    receipts = {}
    learning = {}
    cut = (min(frames)+max(frames))//2
    for arm in ARMS:
        consumed = []
        def get(j,f):
            consumed.append((j,f))
            return prob[SENSORS[j]][frames[f]]
        full,learning[arm] = replay(batches,get,arm)
        assert len(consumed)==len(frames)==len(full)
        short,_ = replay(batches,get,arm,cut)
        assert short==[r for r in full if r[0]<=cut]
        receipts[arm]=full
    assert not guard
    dest = OUT/pair/video/'sealed.json'
    dest.parent.mkdir(parents=True,exist_ok=True)
    views.atomic_json(dest,dict(source=str(src),input_sha256=pin,weak_labels=anchors,traces=receipts,
                               learning=learning,prefix=cut,GT_open_attempts=0))
    print(pair,video,len(anchors),'committed',flush=True)
    return str(dest),views.file_sha(dest)


def generate():
    guard = views.generation_guard()
    start = perf_counter()
    pin = routed.OUT/'before_GT.json'
    data = views.read(pin)
    assert not data['GT_open_attempts'] and len(data['units'])==8
    source = views.OUT/'plan.json'
    assert views.file_sha(source)==data['source']
    jobs = []
    for item in views.read(source)['cases']:
        case = item['case']
        src = routed.OUT/case['pair']/case['evaluated_video']/'fixed_address.json'
        jobs.append((item,src,data['units'][str(src)]))
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(one,jobs))
    assert not guard and len(units)==8
    views.atomic_json(OUT/'before_GT.json',dict(units=units,routed_input_sha256=views.file_sha(pin),
                                               GT_open_attempts=0,seconds=perf_counter()-start))


def offline(item):
    from scripts.a800_face_proxy_risk import truth

    path,sha = item
    pin = Path(path)
    assert views.file_sha(pin)==sha
    r = views.read(pin)
    assert not r['GT_open_attempts'] and views.file_sha(Path(r['source']))==r['input_sha256']
    inputs = views.read(Path(r['source']))
    pair,video = pin.parts[-3:-1]
    md = views.v.subset_metadata(views.TARGET,video)
    columns = {tuple(o):i for i,o in enumerate(md['videos'][video]['observations'])}
    queries = {q['expression_id']:j for j,q in enumerate(md['episodes'])}
    y = truth(md,views.TARGET,video)
    mapped = [(queries[q],columns[f,t]) for _,v,q,_,f,t,_ in inputs['addresses'] if v==video]
    weak = np.asarray(r['weak_labels'])
    matched = y[tuple(np.asarray(mapped).T)]
    audit = {}
    perf = {}
    for arm,trace in r['traces'].items():
        values = np.concatenate([row[4] for row in trace])
        flags = np.concatenate([np.full(len(row[4]),row[2]) for row in trace])
        spent = Counter()
        for _,v,held,eligible,ys in trace:
            spent['audit_requests']+=len(ys) if held else 0
            spent['eligible_requests']+=len(ys) if eligible and not held else 0
            spent[SENSORS[v]]+=len(ys)
            spent['exploit_alt']+=len(ys) if v and not held else 0
        assert len(values)==len(matched) and sum(spent[x] for x in SENSORS)==len(matched)
        perf[arm] = dict(all=routed.summary(matched,values),exploitation=routed.summary(matched[~flags],values[~flags]),
                         audit=routed.summary(matched[flags],values[flags]),spent=spent)
        used = np.asarray(r['learning'][arm])
        audit[arm]=used[...,0].astype(int).tolist()
    proof = Counter(pos=int((weak==1).sum()),neg=int((weak==0).sum()),
                    pos_correct=int(((weak==1)&matched).sum()),neg_correct=int(((weak==0)&~matched).sum()))
    return dict(pair=pair,video=video,metrics=perf,support=audit,weak_label_agreement=proof)


def evaluate():
    start = perf_counter()
    manifest = OUT/'before_GT.json'
    pin = views.read(manifest)
    assert not pin['GT_open_attempts'] and len(pin['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(offline,pin['units'].items()))
    table,samples = [],[]
    results = {}
    for pair in views.DIRECTIONS:
        per = [x for x in units if x['pair']==pair]
        agg = {}
        for arm in ARMS:
            values = defaultdict(Counter)
            for u in per:
                for key,row in u['metrics'][arm].items():
                    values[key].update(row)
            for subset in ('all','exploitation','audit'):
                m = values[subset]
                assert m['n']<=5228
                table.append([pair,arm,subset,m['n'],m['tp'],m['fp'],m['fn'],
                              m['squared']/m['n'] if m['n'] else None])
            cost = values['spent']
            np.testing.assert_equal([values['all']['n'],sum(cost[v] for v in SENSORS)],[5228,5228])
            samples.append([pair,arm,*[cost[x] for x in (*SENSORS,'audit_requests','eligible_requests','exploit_alt')]])
            agg[arm]=values
        a,b,c = [agg[i] for i in ('FEEDBACK','ORIGINAL','AUDIT_ONLY')]
        ok = (a['all']['squared']<b['all']['squared'] and a['all']['tp']>=b['all']['tp'] and
              a['all']['fp']<=b['all']['fp'] and a['exploitation']['squared']<c['exploitation']['squared'])
        results[pair] = dict(arms=agg,passed=ok)
    gate = all(x['passed'] for x in results.values())
    name = views.PUBLIC/NAME
    views.atomic_json(name.with_suffix('.json'),dict(seal=str(manifest),sha=views.file_sha(manifest),results=results,
                      units=units,gate=gate,zero_new_GPU=True,new_calls=0,GT_open_attempts=0,seconds=perf_counter()-start))
    anchors = [[u['pair'],u['video'],*[u['weak_label_agreement'][k] for k in ('pos','pos_correct','neg','neg_correct')]]
               for u in units]
    report = '# KITTI 原付费预算下的物理弱锚回验\n\n'
    report += f"两向同时晋级{'通过' if gate else '未通过'}。这是固定地址、同一批真实答复的 DEV 重放。\n\n"
    report += views.table(['方向','规则','切面','地址数','TP','FP','FN','Brier'],table)
    report += '\n\n'+views.table(['方向','规则',*SENSORS,'审计问数','有任一替代视野支持','非审计换视野问数'],samples)
    report += '\n\n'+views.table(['方向','视频','正锚','正锚与评测匹配','负锚','负锚与评测匹配'],anchors)
    report += ('\n\n每次回答只使用所选视野。每个规则记账 10,456 次，复用已封存回复，新增物理调用和 GPU 时间为零。'
               '选择只读取已完成帧的审计样本并排除当前实体，独立前缀核对通过。生成 GT 访问为零。'
               'GT 评测匹配还受候选框质量影响，弱锚准确率不能作为真实类别检测精度。'
               '本次无新增官方 HOTA。 [事前口径](face_kitti_prequential_view_20261202_PROTOCOL.md)\n')
    name.with_suffix('.md').write_text(report,encoding='utf-8')
    print('gate',gate,samples,flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
