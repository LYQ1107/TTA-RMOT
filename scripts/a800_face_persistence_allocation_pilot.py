"""Joint identity and cardinality reviews with real, budget-matched foveal answers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit, softmax

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_causal_pareto as prior
from scripts import a800_face_entry_budget as archive
from scripts.a800_face_measurement_tables import table

NAME = 'face_persistence_allocation_pilot_20261203'
OUT = archive.OUT.with_name(NAME)
PUBLIC = prior.PUBLIC
gaze, read, sha, write = prior.gaze, prior.read, prior.sha, prior.write
ARMS = ('DONOR', 'ID', 'COUNT', 'JOINT')
KEYS = ('target','video_id','query_id','query_text','frame_id','track_id','view')


def address(row):
    return tuple(row[k] for k in KEYS)


def batches(book):
    groups = defaultdict(list)
    for a in book:
        groups[a['frame_id']].append(a)
    return groups


def panel_times(obs, book, fps):
    schedule = batches(book)
    start = int(obs[0,0])
    frame_size = Counter(obs[:,0])
    output = []
    for frame in sorted(schedule):
        if frame < start+fps or frame_size[frame] < 2:
            continue
        if not output or frame >= output[-1]+fps:
            output.append(frame)
        if len(output) == 24:
            break
    return output


class History:
    def __init__(self, fps):
        self.frame = -2
        self.previous = {}
        self.decay = 2**(-1/fps)
        self.fps = fps
        self.loss = np.zeros(2)
        self.n = 0
        self.witnesses = set()

    def risks(self, frame, tracks, margin, prediction):
        source = expit(margin.astype(float))
        selected = prediction > .5
        opposing = np.where(selected, 1-source, source)
        available = opposing.copy()
        age = np.zeros(len(tracks), int)
        if frame == self.frame+1:
            for j, tr in enumerate(tracks):
                if int(tr) not in self.previous:
                    continue
                previous, risk, elapsed = self.previous[int(tr)]
                same = previous == selected[:,j]
                available[same,j] = self.decay*risk[same] + (1-self.decay)*opposing[same,j]
                age[j] = elapsed+1
        self.frame = frame
        self.previous = {int(tr):(selected[:,j],available[:,j],age[j]) for j,tr in enumerate(tracks)}
        return selected, available, age

    def weights(self):
        return softmax(-8*self.loss/max(1,self.n))

    def update(self, offers, tracks, y):
        for a,tr,value in zip(offers,tracks,y,strict=True):
            if int(tr) in self.witnesses:
                continue
            risk, other, selected = a
            target = 1-value if selected else value
            self.loss += (np.array([risk,other])-target)**2
            self.witnesses.add(int(tr))
            self.n += 1


def pick(arm, allowed, age, stable, predicted, streams, variance, weights, tracks):
    q, j = np.nonzero(allowed)
    if not len(q) or arm == 'DONOR':
        return None
    p = predicted[q,j]
    disagreement = np.abs(streams[0].sum(1)-streams[1].sum(1))
    group = (np.sum(predicted*(1-predicted),axis=1)+disagreement)/np.sqrt(predicted.shape[1])
    count = 4*p*(1-p)*group[q]
    identity = np.where((age[j]>=1)&(stable[q,j]>.5), 2*stable[q,j]-1, 0.)
    normalizers = np.array([identity.max(),count.max()])
    s = np.array([identity,count])
    s = np.divide(s,normalizers[:,None],out=np.zeros_like(s),where=normalizers[:,None]>0)
    blend = {'ID':s[0], 'COUNT':s[1], 'JOINT':weights@s}[arm]
    # Resolve posterior variances with the shared signed query/physical track kernel.
    short = np.lexsort((tracks[j],q,-blend))[:64]
    q, j, blend = q[short], j[short], blend[short]
    score = blend*np.sqrt(np.maximum(0.,variance(q,j)))
    k = int(np.lexsort((tracks[j],q,-score))[0])
    return (q[k], j[k]) if score[k] > 0 else None


def contract():
    h = History(2)
    raw = np.array([[4.,-3.],[1.,-.5]])
    p = np.array([[.11,.9],[.3,.9]])
    _, r, age = h.risks(0,[7,8],raw,p)
    assert not age.any() and r[0,0]>.9
    _, next_, age = h.risks(1,[7,8],-raw,p)
    assert (age==1).all() and next_[0,0]>r[0,0]*h.decay
    _, reset, age = h.risks(4,[7,8],-raw,1-p)
    assert not age.any() and reset[0,0]>.9
    ww=h.weights()
    h.update([(0.9,.1,False),(0.,1.,True)],[7,7],[1.,0.])
    np.testing.assert_array_equal(ww,[.5,.5])
    assert h.n==1 and h.weights()[0]>.99
    allowed=np.array([[False,True],[False,False]])
    assert pick('ID',allowed,np.array([0,1]),r,p,[p,p],lambda q,j:np.ones(len(q)),ww,np.array([7,8]))==(0,1)
    assert pick('ID',allowed,np.array([0,0]),r,p,[p,p],lambda q,j:np.ones(len(q)),ww,np.array([7,8])) is None
    obs=np.array([(f,tr) for f in range(10) for tr in (7,8)])
    manual=[dict(frame_id=f) for f in range(10)]
    assert panel_times(obs,manual,2)==[2,4,6,8]
    assert panel_times(obs[:10],manual[:5],2)==[2,4]
    print('PASS causal ages, paired feedback timing, identity exclusion, legal selection and clock prefixes',flush=True)


class SlotRanker(prior.BudgetGaze):
    def __init__(self,*args,case,original,times,ids,views,kinds,classes,arm,root):
        super().__init__(*args,tag='F25',reader=gaze.Reader(case),dest=root,
                         mode='FEEDBACK' if case['target']=='SportsMOT' else 'KEEP',
                         video=case['evaluated_video'])
        self.arm = arm
        self.clock = batches(original)
        self.times = set(times)
        self.ids = {name:i for i,name in enumerate(ids)}
        self.views = np.asarray(views)
        self.kinds = np.asarray(kinds)
        self.classes = classes
        self.memory = History(archive.FPS[case['target']])
        self.measured =()
        self.trace_paid = []
        self.paid_queries = {}
        self.current = None

    def record_before_questions(self, frame, tracks, margin, prediction):
        self.current = self.memory.risks(frame,tracks,margin,prediction)

    def compatible_queries(self,original):
        return self.views==original['view']

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        prev_q,prev_k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        offered = self.clock.get(frame,())
        assert len(offered)<=batch
        positions = {int(tr):i for i,tr in enumerate(tracks)}
        q = np.array([self.ids[a['query_id']] for a in offered],int)
        k = np.array([positions[int(a['track_id'])] for a in offered],int)
        measured = frame in self.times
        if measured:
            assert len(q)
            selected, risk, age = self.current
            weights = self.memory.weights()
            baseline = [(int(a),int(tracks[b])) for a,b in zip(q,k,strict=True)]
            # Use the first original slot as the intervention. All arms keep the other slots.
            allowed = np.broadcast_to(self.compatible_queries(offered[0])[:,None],selected.shape).copy()
            klass = np.array([self.classes.get(int(tr),0) for tr in tracks])
            allowed &= (self.kinds[:,None]==0)|(self.kinds[:,None]==klass)
            for qi,j in zip(q,k,strict=True):
                allowed[qi,j] = False
            for j,tr in enumerate(tracks):
                for a in self.paid_queries.get(int(tr),()):
                    allowed[a,j] = False
            def variance(rows,cols):
                return sum(w*s.variance(z,rows,cols) for w,s,z in zip(mix,self.streams,crosses,strict=True))
            proposal = pick(self.arm,allowed,age>=self.memory.fps,risk,prediction,probs,variance,weights,tracks)
            if proposal is not None:
                q[0],k[0] = proposal
            other = np.where(selected,1-prediction,prediction)
            self.measured = list(zip(risk[q,k],other[q,k],selected[q,k],strict=True))
            self.trace_paid.append(dict(frame=int(frame),original=baseline,
                new=[(int(a),int(tracks[b])) for a,b in zip(q,k,strict=True)],weights=weights.tolist(),
                risk=[[float(a),float(b),bool(c)] for a,b,c in self.measured],history=self.memory.n))
        else:
            self.measured = ()

        # Remap the inherited pair bookkeeping to the addresses actually paid.
        previous = list(zip(prev_q,prev_k))
        actual = {key:i for i,key in enumerate(zip(q,k,strict=True))}
        if measured:
            self.tested = []
            self.selected_pairs = []
            self.routes = {}
            self.comparisons.pending = None
        else:
            self.tested = [(name,actual[previous[a]],actual[previous[b]],*extra)
                           for name,a,b,*extra in self.tested if previous[a] in actual and previous[b] in actual]
            self.selected_pairs = [(a,b,c) for a,b,c in self.selected_pairs if (a,b) in actual and (a,c) in actual]
            self.routes = {actual[previous[i]]:x for i,x in self.routes.items() if previous[i] in actual}
        self.pending = []
        for a,b in zip(q,k,strict=True):
            tr = int(tracks[b])
            earlier = self.parents.prev.get(tr)
            self.pending.append(dict(frame=int(frame),q=int(a),track=tr,
                proposed=bool(earlier[a]) if earlier is not None else False,
                fresh=(a,tr) not in self.parents.checked,parent_mean=float(self.parents.num[a]/self.parents.den[a])))
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        if self.measured:
            self.trace_paid[-1]['answers'] = [float(p) for p in y]
            self.memory.update(self.measured,tracks[k],y)
        for a,tr in zip(q,tracks[k],strict=True):
            self.paid_queries.setdefault(int(tr),set()).add(int(a))
        return super().local_evidence(frame,tracks,q,k,y)


class TeacherPackets:
    def __init__(self, teacher, old, times):
        self.teacher = teacher
        self.original = batches(old)
        self.times = set(times)

    def ask(self, spec, requests):
        t = requests[0]['frame_id']
        old = self.original[t]
        assert len(requests)==len(old)
        if t in self.times:
            assert [a['view'] for a in requests]==[a['view'] for a in old]
            return self.teacher.ask(spec,requests)
        assert [address(a) for a in requests]==[address(a) for a in old]
        return [dict(yes_probability=a['probability'],request_id=a['key'],cache_hit=True,
                     clip={'causal_frames':a['causal_frames']}) for a in old]


def prepare():
    guard = gaze.generation_guard()
    ref = archive.full.independent.OUT/'before_GT.json'
    records = read(ref)
    assert not records['GT_open_attempts']
    targets = dict(prior.CASES)
    plans = []
    for (d,v), case in prior.case_table().items():
        t = case['target']
        if t!='KITTI-V2' and targets[d]!=v:
            continue
        folder = archive.full.independent.OUT/'units'/d/v
        receipt = folder/'sealed.json'
        assert sha(receipt)==records['units'][str(folder)]
        original = read(receipt)
        qpath = Path(case['temporal_queries'])
        assert sha(qpath)==case['temporal_queries_sha256'] and not original['GT_open_attempts']
        book = Path(original['book'])
        assert sha(book)==original['answers_sha']
        rows = read(book)
        require = case['target']
        md = gaze.subset_metadata(require,v)
        obs = np.asarray(md['videos'][v]['observations'])
        sample = panel_times(obs,rows,archive.FPS[t])
        assert sample and len(rows)==original['calls']
        assert all(max(a['causal_frames'])<=a['frame_id'] for a in rows)
        prepared={str(f):sha(f) for f in (book, receipt, qpath)}
        n = sum(a['frame_id'] in sample for a in rows)
        plans.append(dict(i=len(plans),case=case,book=str(book),times=sample,expected_samples=n,
                          logical=len(rows),inputs=prepared))
    assert len(plans)==12 and not guard
    write(OUT/'plan.json',dict(units=plans,original=sha(ref),GT_open_attempts=0))
    print('PANEL',[(x['case']['pair'],x['case']['evaluated_video'],len(x['times']),x['expected_samples'])
                   for x in plans],flush=True)


def stream(plan, mode, teacher, root, *, journal=None, cutoff=None,
           ranker=SlotRanker, packet_type=TeacherPackets):
    root.mkdir(parents=True,exist_ok=True)
    case=plan['case']
    d,t,v=case['pair'],case['target'],case['evaluated_video']
    md = gaze.subset_metadata(t,v)
    bank = md['videos'][v]
    queries = read(Path(case['temporal_queries']))['queries']
    ids = [q['query_id'] for q in queries]
    assert ids == [q['expression_id'] for q in md['episodes']]
    old = read(Path(plan['book']))
    types = prior.typed_candidates(bank)[0] if t=='KITTI-V2' else None
    classes = dict(zip((int(o[1]) for o in bank['observations']), map(int,types))) if types is not None else {}
    kinds = [prior.intent(q['query_text'])[0] if types is not None else 0 for q in queries]
    models = []
    def create(*args):
        rank = ranker(*args,case=case,original=old,times=plan['times'],ids=ids,root=root,
            views=[q['view'] for q in queries],kinds=kinds,classes=classes,arm=mode)
        models.append(rank)
        return rank
    output = {}
    packets = packet_type(teacher,old,plan['times']) if journal is None else None
    _,actions,state = gaze.stream(case,packets,root,cutoff=cutoff,journal=journal,ranker_class=create,
                      feature_root=gaze.INPUT/'student'/d,extra_readouts=output,external_budget=False)
    spent = actions if journal is None else [a for a in journal if cutoff is None or a['frame_id']<=cutoff]
    rank, = models
    mask = prior.masks(case,md,spent,output,rank,cutoff)
    return md,mask,actions,state,rank.trace_paid


def job(plan, mode, teacher):
    guard = gaze.generation_guard()
    case = plan['case']
    d,t,v=case['pair'],case['target'],case['evaluated_video']
    root=OUT/mode/d/v
    root.mkdir(parents=True,exist_ok=True)
    stamp=root/'sealed.json'
    if stamp.exists():
        rec=read(stamp)
        assert not rec['GT_open_attempts'] and rec['input']==sha(OUT/'plan.json')
        assert all(sha(root/f)==pin for f,pin in rec['files'].items())
        gaze.verify_predictions(Path(rec['task']['folder']))
        return str(stamp),sha(stamp)
    assert all(sha(Path(path))==pin for path,pin in plan['inputs'].items())
    teacher.start()
    start=perf_counter()
    md,mask,answers,state,trace=stream(plan,mode,teacher,root)
    elapsed=perf_counter()-start
    assert len(answers)==state['actual_calls']==plan['logical']
    assert [r['frame'] for r in trace]==plan['times']
    old = read(Path(plan['book']))
    for a,b in zip(old,answers,strict=True):
        assert a['frame_id']==b['frame_id'] and a['view']==b['view']
        if b['cache_hit']:
            assert address(a)==address(b) and a['probability']==b['probability'] and a['key']==b['key']
        assert max(b['causal_frames'])<=b['frame_id']
    usage=dict(teacher.usage)
    assert usage['calls']==plan['expected_samples']==sum(not a['cache_hit'] for a in answers)
    obs=np.asarray(md['videos'][v]['observations'])
    cut=int((int(obs[0,0])+int(obs[-1,0]))//2)
    _,prefix,_,_,short=stream(plan,mode,teacher,root,journal=answers,cutoff=cut)
    np.testing.assert_array_equal(prefix,mask[:,obs[:,0]<=cut])
    assert short==[r for r in trace if r['frame']<=cut]
    assert not guard
    for f,value in [('actions.json',answers),('batches.json',teacher.batches),('forecasts.json',trace)]:
        write(root/f,value)
    predicted=root/'predictions'
    gaze.seal_mask(predicted,md,mask.ravel(),target=t,model=gaze.PAIRS[d][0],method=mode,GT_open_attempts=0)
    gaze.verify_predictions(predicted)
    files={f:sha(root/f) for f in ('actions.json','batches.json','forecasts.json','predictions/predictions_seal.json')}
    task=dict(pair=d,video=v,method=mode,folder=str(predicted))
    changes=sum(address(a)!=address(b) for a,b in zip(old,answers,strict=True))
    assert changes<=len(trace) and (mode!='DONOR' or changes==0)
    write(stamp,dict(gt=0,GT_open_attempts=0,task=task,files=files,input=sha(OUT/'plan.json'),cost=usage,
        calls=len(answers),changed=changes,prefix_end=cut,stream_seconds=elapsed,
        physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],queries=len(md['episodes'])))
    print('SEALED',d,v,mode,len(answers),usage['calls'],changes,round(elapsed,2),flush=True)
    return str(stamp),sha(stamp)


def worker(slot):
    from scripts.a800_face_causal_pareto_kd import configure

    configure()
    guard=gaze.generation_guard()
    path=OUT/'admission.json'
    plan=read(path)
    assert plan['input']==sha(OUT/'plan.json')
    u=read(OUT/'plan.json')['units']
    teacher=gaze.MeteredTeacher(OUT/f'worker_{slot}.sqlite')
    done={}
    started=perf_counter()
    for i,arm in plan['shards'][slot]:
        p,digest=job(u[i],arm,teacher)
        done[p]=digest
    final=teacher.client.close() if teacher.client else None
    if final is not None:
        assert final['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and final['backend_unmodified']
        assert final['cache_hits']==0
    assert not guard
    write(OUT/f'worker_{slot}.json',dict(units=done,proof=final,seconds=perf_counter()-started,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    config=OUT/'admission.json'
    plans=read(p)['units']
    devices,snapshot=gaze.admit()
    assert devices
    if not config.exists():
        jobs=[(r['i'],m) for r in plans for m in ARMS]
        sizes=[r['logical']+2*r['expected_samples'] for r in plans]
        load=np.zeros(len(devices))
        shards=[[] for _ in devices]
        for i,m in sorted(jobs,key=lambda a:-sizes[a[0]]):
            k=int(load.argmin())
            load[k]+=sizes[i]
            shards[k].append([i,m])
        write(config,dict(input=sha(p),cards=devices,shards=shards,snapshot=snapshot))
    allocation=read(config)
    assert allocation['input']==sha(p)
    pending=[(i,gpu) for i,gpu in enumerate(allocation['cards']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(gpu in devices for _,gpu in pending)
    def run(task):
        i,gpu=task
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_persistence_allocation_pilot','worker','--slot',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stderr=subprocess.STDOUT,stdout=log,check=True)
    wall=perf_counter()
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,pending))
    result=[read(OUT/f'worker_{i}.json') for i in range(len(allocation['cards']))]
    all_units={p:digest for s in result for p,digest in s['units'].items()}
    assert len(all_units)==48 and not guard and all(not r['GT_open_attempts'] for r in result)
    smokes = {}
    for path in sorted(OUT.glob('smoke_C*.json')):
        proof = read(path)
        assert proof['backend_unmodified'] and proof['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
        assert not proof['cache_hits']
        smokes[str(path)] = sha(path)
    write(OUT/'before_GT.json',dict(all_units=all_units,input=sha(p),admission=sha(config),workers=result,
              smoke_proofs=smokes,wall=perf_counter()-wall,GT_open_attempts=0))


def device_equivalence(video):
    from scripts.a800_face_causal_cold import snapshot
    from scripts.a800_face_causal_pareto_kd import configure

    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    initial = snapshot()[gpu]
    configure()
    guard = gaze.generation_guard()
    plans = read(OUT/'plan.json')['units']
    plan = next(a for a in plans if (a['case']['pair'],a['case']['evaluated_video'])==('C2',video))
    root = OUT/'JOINT'/'C2'/video
    sealed = root/'sealed.json'
    r = read(sealed)
    assert not r['GT_open_attempts'] and all(sha(root/f)==pin for f,pin in r['files'].items())
    answers = read(root/'actions.json')
    original = read(root/'forecasts.json')
    dst = OUT/'CUDA_EQUIVALENCE'/'C2'/video
    dst.mkdir(parents=True,exist_ok=True)
    metrics = {}
    for device in ('cpu','cuda'):
        SlotRanker.schur_device = device
        start = perf_counter()
        md,mask,_,timing,trace = stream(plan,'JOINT',None,dst/device,journal=answers)
        wall = perf_counter()-start
        np.testing.assert_array_equal(mask,gaze.mask_from_seal(root/'predictions',md))
        assert all(all(np.array_equal(c[k],o[k]) for k in ('frame','history','original','new','answers'))
                   for c,o in zip(trace,original,strict=True))
        discrepancy = max(np.max(np.abs(np.asarray(c[k])-np.asarray(o[k])))
                          for c,o in zip(trace,original,strict=True) for k in ('weights','risk'))
        assert discrepancy<1e-8
        metrics[device] = dict(wall=wall,adaptation=timing['adapt_and_emit_sec'],
                               max_forecast_error=float(discrepancy),rows_checked=int(mask.size),calls=len(answers))
    assert not guard
    final = snapshot()[gpu]
    write(dst/'sealed.json',dict(exact_masks_and_addresses=True,devices=metrics,input=sha(sealed),
                        GT_open_attempts=0,teacher_calls=0,physical_gpu=gpu,device_at_start=initial,device_at_end=final))
    print(metrics,flush=True)


def route_audit():
    from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route

    guard = gaze.generation_guard()
    file = OUT/'before_GT.json'
    index = read(file)
    plans = read(OUT/'plan.json')['units']
    used = {(r['case']['pair'],r['case']['evaluated_video']):r for r in plans}
    result = {arm:Counter() for arm in ARMS}
    units = {}
    for f,pin in index['all_units'].items():
        p = Path(f)
        assert sha(p)==pin
        record = read(p)
        task = record['task']
        arm = task['method']
        key = task['pair'],task['video']
        d = used[key]
        old_path, new_path = Path(d['book']),p.parent/'actions.json'
        assert sha(old_path)==d['inputs'][str(old_path)] and sha(new_path)==record['files']['actions.json']
        counts = Counter()
        for a,b in zip(read(old_path),read(new_path),strict=True):
            if b['cache_hit'] or address(a)==address(b):
                continue
            x,y = [classify_semantic_cortical_route(r['query_text'],r['view'])[0] for r in (a,b)]
            counts[x+' -> '+y] += 1
            counts['extra_images'] += int(y!='FOVEAL_CLEAN')-int(x!='FOVEAL_CLEAN')
        result[arm].update(counts)
        units['/'.join((*key,arm))] = dict(counts)
    assert not guard
    write(OUT/'route_audit.json',dict(seal=sha(file),results=units,total=result,GT_open_attempts=0))
    print({a:dict(c) for a,c in result.items()},flush=True)


def changes_after_payment():
    from scripts.a800_face_proxy_risk import truth

    master = OUT/'before_GT.json'
    pin = read(master)
    assert not pin['GT_open_attempts']
    receipts = {}
    for f,h in pin['all_units'].items():
        path = Path(f)
        r = read(path)
        assert sha(path)==h and not r['GT_open_attempts']
        assert all(sha(path.parent/name)==value for name,value in r['files'].items())
        t = r['task']
        receipts[t['pair'],t['video'],t['method']] = path
    results, addresses = [], []
    for (d,v,arm), path in receipts.items():
        if arm!='DONOR':
            continue
        target = gaze.PAIRS[d][1]
        md = gaze.subset_metadata(target,v)
        obs = np.asarray(md['videos'][v]['observations'])
        idx = {tuple(o):i for i,o in enumerate(obs)}
        queries = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
        gt = truth(md,target,v)
        first = read(path.parent/'actions.json')
        base = gaze.mask_from_seal(path.parent/'predictions',md)
        for other in ARMS[1:]:
            moved = receipts[d,v,other].parent
            after = gaze.mask_from_seal(moved/'predictions',md)
            last = read(moved/'actions.json')
            scope = np.zeros(base.shape,np.uint8)
            totals = Counter()
            for old,new in zip(first,last,strict=True):
                if address(old)==address(new):
                    continue
                for op,a,flag in (('retired',old,1),('added',new,2)):
                    f,tr,q = a['frame_id'],a['track_id'],queries[a['query_id']]
                    scope[q,(obs[:,1]==tr)&(obs[:,0]>=f)] |= flag
                    is_gt = bool(gt[q,idx[f,tr]])
                    said_yes = a['probability']>=.5
                    totals[op+'_GT'] += is_gt
                    totals[op+'_true_yes'] += is_gt and said_yes
                    totals[op+'_false_yes'] += not is_gt and said_yes
                    totals[op+'_true_no'] += not is_gt and not said_yes
            addresses.append([d,v,other,dict(totals)])
            for flag,label in enumerate(('other','retired','added','both')):
                new = (scope==flag) & after & ~base
                removed = (scope==flag) & base & ~after
                results.append([d,v,other,label,*[int(x.sum()) for x in
                               (new & gt, removed & gt, new & ~gt, removed & ~gt)]])
    write(OUT/'change_attribution.json',dict(seal=sha(master),rows=results,replaced_addresses=addresses))
    print('Attribution complete for',len(results),'causal scope groups',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    pin=read(p)
    assert not pin['GT_open_attempts'] and pin['input']==sha(OUT/'plan.json')
    rows=[]
    for f,h in pin['all_units'].items():
        path=Path(f)
        rec=read(path)
        assert sha(path)==h and not rec['GT_open_attempts']
        assert all(sha(path.parent/child)==value for child,value in rec['files'].items())
        rows.append(rec)
    assert len(rows)==48
    eval_receipt=OUT/'official.json'
    if not eval_receipt.exists():
        official=evaluate_many([r['task'] for r in rows],max_workers=16,use_cache=False)
        assert official['evaluated_tasks']==48 and not official['cache_hits']
        write(eval_receipt,dict(official=official,source=sha(p)))
    info=read(eval_receipt)
    assert info['source']==sha(p)
    scores, changes, timing, real = {}, {}, [], []
    reference = {}
    current = archive.parent.OUT/'before_GT.json'
    latest = {(u['task']['pair'],u['task']['video']):u for u in read(current)['composition']}
    token_ok = True
    for d,(_,t) in gaze.PAIRS.items():
        scores[d]={}
        changes[d]={}
        scope=sorted({z['task']['video'] for z in rows if z['task']['pair']==d})
        for v in scope:
            n=[z for z in rows if z['task']['pair']==d and z['task']['video']==v]
            assert len({(z['calls'],z['cost']['calls']) for z in n})==1 and len(n)==4
            token_ok &= len({z['cost']['tokens'] for z in n})==1
            keep=gaze.subset_metadata(t,v)
            obs=keep['videos'][v]['observations']
            lookup={tuple(x):j for j,x in enumerate(obs)}
            qs={e['expression_id']:i for i,e in enumerate(keep['episodes'])}
            labels=truth(keep,t,v)
            for z in n:
                arm=z['task']['method']
                root=Path(z['task']['folder']).parent
                trace=read(root/'forecasts.json')
                slots=[y for y in read(root/'actions.json') if not y['cache_hit']]
                positive=np.array([labels[qs[y['query_id']],lookup[y['frame_id'],y['track_id']]] for y in slots])
                yes=np.array([y['probability']>=.5 for y in slots])
                replacements=[x for x in trace if x['original']!=x['new']]
                signs=np.array([x['risk'][0][-1] for x in replacements],bool)
                known=np.array([labels[q,lookup[x['frame'],tr]] for x in replacements for q,tr in x['new'][:1]],bool)
                revised=np.array([x['answers'][0]>=.5 for x in replacements],bool)
                real.append([d,v,arm,len(slots),int(positive.sum()),int((positive&yes).sum()),int((~positive&yes).sum()),
                             len(replacements),int((signs!=known).sum()),int(((signs!=revised)&(revised==known)).sum()),
                             int(((signs!=revised)&(revised!=known)).sum())])
                m=z['cost']
                timing.append([d,v,arm,z['physical_gpu'],z['calls'],m['calls'],m['tokens'],m['forward'],z['stream_seconds']])
        for arm in ARMS:
            subset=[z for z in rows if z['task']['pair']==d and z['task']['method']==arm]
            scores[d][arm],_,err=result([z['task'] for z in subset])
            assert err==0
            changes[d][arm]=sum(z['changed'] for z in subset)
        units = [latest[d,v] for v in scope]
        assert all(sha(Path(u['task']['folder'])/'predictions_seal.json')==u['seal_sha256'] for u in units)
        reference[d],_,err = result([u['task'] for u in units])
        assert err==0
    macro={m:float(np.mean([x[m]['HOTA'] for x in scores.values()])) for m in ARMS}
    deltas={d:r['JOINT']['HOTA']-r['DONOR']['HOTA'] for d,r in scores.items()}
    gate=bool(token_ok and macro['JOINT']-macro['DONOR']>=.3 and macro['JOINT']>max(macro['ID'],macro['COUNT'])
              and sum(x>0 for x in deltas.values())>=4 and min(deltas.values())>=-1.)
    headline = '通过' if gate else '未通过'
    q=PUBLIC/NAME
    write(q.with_suffix('.json'),dict(seal=sha(p),official=info['official'],scores=scores,macro=macro,changes=changes,
                    deltas=deltas,gate=gate,token_matched=bool(token_ok),timing=timing,teacher_truth=real,
                    sealed_formal_reference=reference,reference_sha=sha(current),launcher_wall=pin['wall'],
                    GT_open_attempts=0,frozen_sha=EXPECTED_WEIGHT_SHA))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 真实同预算的持续身份复核与人数核查',
        f'晋级门槛{headline}。12 个方向–视频，48 套预测先封存再官评，HOTA 复算误差为 0.0。'
        f'每视频实测视觉 token 严格相同为 {token_ok}，生成 GT 打开为 0。'
        '保留原观察时钟，复用未改动批次的真实答复。该实测墙钟涵盖回放与新答复。',
        table(['策略','宏 HOTA','相对 DONOR'],[[m,h,h-macro['DONOR']] for m,h in macro.items()]),
        table(['方向','策略','HOTA','DetA','AssA','IDF1','改问槽'],
              [[d,m,r['HOTA'],r['DetA'],r['AssA'],r['IDF1'],changes[d][m]] for d,arms in scores.items() for m,r in arms.items()]),
        table(['方向','正式组合在同面板的 HOTA','联合减同批原地址','联合减正式组合'],
              [[d,a['HOTA'],deltas[d],scores[d]['JOINT']['HOTA']-a['HOTA']] for d,a in reference.items()]),
        table(['方向','视频','策略','GPU','原逻辑调用','实测调用','实测视觉 token','前向秒','流墙钟秒'],timing),
        table(['方向','视频','策略','完整新答','真候选','教师真肯定','教师误肯定','新址','原判断错误','提问能纠错','提问会改错'],real),
        '后两列只用新址实答和独立匹配真值诊断观测证据，不能视作自动写入后跟踪的增益。所有数据为 DEV。',
        f'[事前登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(macro,deltas,gate,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','prepare','launch','worker','evaluate','device_equivalence',
                                     'route_audit','changes_after_payment'))
    cli.add_argument('--slot',type=int)
    cli.add_argument('--video',choices=('0005','0019'),default='0005')
    args=cli.parse_args()
    if args.phase=='worker':
        worker(args.slot)
    elif args.phase=='device_equivalence':
        device_equivalence(args.video)
    else:
        globals()[args.phase]()
