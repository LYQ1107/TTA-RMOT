"""Fresh matched-render two-answer interventions in a shared causal tracking stream."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.teacher.peripheral_foveal_views import (
    _draw_foveal_crop, _draw_peripheral_frame
)
from scripts import a800_face_paired_review as review
from scripts.a800_face_generic_reassign import (
    INPUT, Reader, outputs, prune, stream, student_features
)
from scripts.a800_face_kitti_type_transfer import KEYS, LockedType, address, typed_candidates
from scripts.a800_face_disagreement_gaze import typed_output
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_first_identity_tracking import result as metrics
from scripts.a800_face_stream25_report import official, hota
from scripts.a800_face_track_allocation import cohort, seal_mask, subset_metadata, verify_predictions

bank = review.bank
NAME = 'face_paired_live_20261202'
OUT = review.OUT.parent/NAME
ARMS = ('DONOR','MARGIN','TWO_SCENE','SEQUENTIAL')
PROMPT = ('Image 1 is the current whole scene with the target outlined in red. '
          '{trail}Image 2 shows a close-up of that target. Does the target match {text}? Answer Yes or No.')


def sha(path):
    return bank.file_sha(Path(path))


def hash_order(x):
    return sha256(str(x).encode()).hexdigest()


def recording(video):
    return video.rsplit('_c',1)[0]


def plan():
    guard = bank.generation_guard()
    audit_path = bank.PUBLIC/'face_paired_clock_20261202.json'
    audit = bank.read(audit_path)
    assert not audit['GT_open_attempts'] and sha(audit['full'])==audit['sha']
    clock,clock_sha = review.review.pins()
    assert clock_sha==audit['clock_sha']
    chosen = defaultdict(dict)
    known = defaultdict(set)
    vision = bank.read(bank.OUT/'before_GT.json')
    vp = bank.OUT/'plan.json'
    assert sha(vp)==vision['files'][str(vp)]
    for row in bank.read(vp)['frames']:
        known[row['target']].add(row['video'])
    for u in bank.read(Path(audit['full'])):
        d,t,v = u['direction'],u['target'],u['video']
        receipt = clock[d,v]
        assert u['journal']==receipt['journal_sha'] and u['parent']==receipt['parent_sha']
        eligible = [r['frame'] for r in u['frames'] if r['crop_view_pairs'] and not r['in_probe']]
        if eligible and (t=='KITTI-V2' or v not in known[t]):
            chosen[t].setdefault(v,{})[d] = eligible[:6]
    panel = {}
    for target,videos in chosen.items():
        complete = [v for v,legs in videos.items() if len(legs)==2]
        count = 4 if target=='KITTI-V2' else 6
        assert len(complete)>=count
        if target=='SportsMOT':
            old = {recording(v) for v in known[target]}
            club = {}
            for v in sorted(complete,key=lambda v:(recording(v) in old,hash_order(v))):
                club.setdefault(recording(v),v)
            assert len(club)>=count
            panel[target] = list(club.values())[:count]
        else:
            panel[target] = sorted(complete,key=hash_order)[:count]
    items = []
    for case in cohort('full'):
        d,t,v = case['pair'],case['target'],case['evaluated_video']
        if v not in panel[t]:
            continue
        r = clock[d,v]
        f = Path(r['journal'])
        assert sha(f)==r['journal_sha'] and sha(Path(r['parent']['folder'])/'predictions_seal.json')==r['parent_sha']
        allocated = chosen[t][v][d]
        items.append(dict(case=case,index=len(items),times=allocated,old=r['journal'],old_sha=r['journal_sha'],
                          original=r['parent'],original_sha=r['parent_sha'],calls=r['calls']))
    assert len(items)==32 and not guard
    OUT.mkdir(exist_ok=True,parents=True)
    bank.atomic_json(OUT/'plan.json',dict(units=items,clock=clock_sha,capacity=sha(audit_path),GT_open_attempts=0,sports_previously_used_recordings=sorted({recording(v) for v in known['SportsMOT']})))
    print(dict(panel=panel,units=len(items),paired_frames=sum(len(i['times']) for i in items)),flush=True)


def xyxy(x):
    return (x[0],x[1],x[0]+x[2],x[1]+x[3])


class Sensor:
    def __init__(self,teacher,case,md,groups,queries,times):
        self.teacher = teacher
        self.case = case
        self.groups = groups
        self.queries = queries
        self.times = set(times)
        self.cost = Counter()
        self.receipts = {}
        self.reply = {}
        self.peak = 0
        self.image_root = Path(md['image_root'])
        self.ext = '.jpg' if case['target']=='SportsMOT' else '.png'
        self.by_id = defaultdict(list)
        self.by_frame = defaultdict(dict)
        for (t,tr),line in zip(md['observations'],md['lines'],strict=True):
            box = xyxy(list(map(float,line.split(',')[2:6])))
            self.by_id[tr].append(SimpleNamespace(frame_id=t,bbox_xyxy=box))
            self.by_frame[t][tr] = box
        self.frame_ids = {t:[x.frame_id for x in q] for t,q in self.by_id.items()}
        self.projection = bank.schema(self.teacher.backend.processor.tokenizer)

    def current(self,t,tracks):
        assert t in self.times and t not in self.receipts
        start = bank.sync(self.teacher.backend)
        path = self.image_root/f'{t:06d}{self.ext}'
        self.track_ids = tracks.tolist()
        with Image.open(path) as opened:
            self.rgb = opened.convert('RGB')
        self.image_sha = sha(path)
        size = np.array(self.rgb.size*2)
        boxes = np.clip(np.array([self.by_frame[t][int(x)] for x in tracks])/size,0,1)
        # Match the peripheral raster size in all arms, using the same original current frame.
        panorama = bank.resize(self.rgb,448)
        enc = bank.visual(self.teacher.backend,[panorama],*self.projection)[0]
        scene = bank.pool(enc,boxes)[1]
        self.frame = t
        self.cost.update(scene_seconds=bank.sync(self.teacher.backend)-start,scene_tokens=int(np.prod(enc[0])),scene_batches=1)
        self.receipts[t] = dict(frame=t,image_sha=self.image_sha,scene_tokens=int(np.prod(enc[0])),answers=[])
        return scene

    def request(self,q,k):
        x = self.queries[q]
        c = self.case
        return dict(target=c['target'],video_id=c['evaluated_video'],frame_id=self.frame,track_id=int(self.track_ids[k]),
                    query_id=x['query_id'],query_text=x['query_text'],view=x['view'])

    def buy(self,q,k):
        b = self.teacher.backend
        t = self.frame
        call = self.request(q,k)
        track = call['track_id']
        stop = bisect_right(self.frame_ids[track],t)
        assert stop and self.frame_ids[track][stop-1]==t
        history = [x for x in self.by_id[track][max(0,stop-5):stop] if x.frame_id>=t-6]
        assert all(x.frame_id<=t for x in history)
        tick = bank.sync(b)
        peri,trail = _draw_peripheral_frame(self.rgb,history[-1],history,max_side=448,draw_trail=True)
        crop = _draw_foveal_crop(self.rgb,history[-1],b.upstream)
        text = PROMPT.format(trail='The cyan line shows earlier positions of that track. ' if trail else '',
                             text=json.dumps(call['query_text'],ensure_ascii=False))
        answer, = b.forward([[peri,crop]],[text])
        duration = bank.sync(b)-tick
        proof_key = sha256(json.dumps([self.image_sha,address(call),text,[x.frame_id for x in history],
            sha256(peri.tobytes()).hexdigest(),sha256(crop.tobytes()).hexdigest()],ensure_ascii=False).encode()).hexdigest()
        self.reply[address(call)] = dict(yes_probability=answer['yes_probability'],request_id=proof_key,
            cache_hit=False,clip=dict(causal_frames=[x.frame_id for x in history]))
        self.receipts[t]['answers'].append(dict(request=call,probability=answer['yes_probability'],
            yes_logit=answer['yes_logit'],no_logit=answer['no_logit'],tokens=answer['visual_tokens'],
            input_tokens=answer['input_tokens'],images=answer['images'],key=proof_key,
            history=[x.frame_id for x in history],batch_size=answer['batch_size'],
            forward=answer['batch_forward_seconds'],wall=duration))
        self.cost.update(calls=1,images=answer['images'],tokens=answer['visual_tokens'],
                         forward_seconds=answer['batch_forward_seconds'],render_path_seconds=duration)
        self.peak=max(self.peak,answer['allocated_peak_bytes'])
        return answer['yes_probability']

    def ask(self,spec,requests):
        del spec
        t = requests[0]['frame_id']
        answers = []
        original = {address(a):a for a in self.groups[t]}
        for a in requests:
            key = address(a)
            if key in self.reply:
                answers.append(self.reply.pop(key))
            else:
                row = original[key]
                answers.append(dict(yes_probability=row['probability'],request_id=row['key'],
                    cache_hit=True,clip=dict(causal_frames=row['causal_frames'])))
        assert not self.reply
        return answers


def allocation(frame,direction,mode):
    if mode=='MARGIN':
        return review.rank_one(frame,direction,lambda x:
            1-x[0]['src'][x[1]] if x[0]['base'][x[1]] else x[0]['src'][x[1]])[:2]
    return review.rank_one(frame,direction,review.source_scene_disagreement)[:2]


class LiveRanker(LockedType):
    def __init__(self,*args,controller,times,queries,mode,**kwargs):
        super().__init__(*args,drop=set(),**kwargs)
        self.controller = controller
        self.times = set(times)
        self.mode_pair = mode
        self.qs = queries
        self.lexical = {i:bank.atoms(r['query_text']) for i,r in enumerate(queries) if bank.atoms(r['query_text'])}
        self.delivered = set()
        self.paid = []

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if frame in self.times:
            selected = np.flatnonzero([a['view']=='CROP' for a in self.group[frame]])[:2]
            if self.controller is not None:
                view = self.controller.current(frame,tracks)
                replaced = list(zip(q[selected],k[selected],strict=True))
                if self.mode_pair=='DONOR':
                    for a,b in replaced:
                        self.controller.buy(int(a),int(b))
                else:
                    other = set(zip(np.delete(q,selected),np.delete(k,selected),strict=True))
                    candidates = []
                    for a,atoms in self.lexical.items():
                        ok = [int(j) for j,tr in enumerate(tracks) if (a,j) not in other and (a,int(tr)) not in self.delivered]
                        if not ok:
                            continue
                        score = np.exp(review.review.presence.score_atoms(view,atoms))
                        candidates.append(dict(id=self.qs[a]['query_id'],ids=tracks.tolist(),q=a,
                            base=(prediction[a]>.5).tolist(),src=expit(margin[a].astype(float)).tolist(),
                            scene=score.tolist(),allowed=ok))
                    lists = dict(lists=candidates)
                    options = allocation(lists,self.controller.case['pair'],self.mode_pair) if candidates else []
                    if len(options)<2:
                        for a,b in replaced:
                            self.controller.buy(int(a),int(b))
                        self.controller.receipts[frame]['fallback'] = True
                    else:
                        a,i = options[0]
                        p = self.controller.buy(a['q'],i)
                        if self.mode_pair=='SEQUENTIAL':
                            b,j = review.second_offer(lists,self.controller.case['pair'],(a,i),p)
                        else:
                            b,j = options[1]
                        self.controller.buy(b['q'],j)
                        q[selected],k[selected] = [a['q'],b['q']],[i,j]
                self.paid.append(frame)
            # Prevent the old action's paired relation metadata from leaking to either arm.
            self.tested = []
            self.selected_pairs = []
            self.pending = []
            for a,b in zip(q,k,strict=True):
                tr = int(tracks[b])
                prior = self.parents.prev.get(tr)
                self.pending.append(dict(frame=int(frame),q=int(a),track=tr,
                    proposed=bool(prior[a]) if prior is not None else False,
                    fresh=(a,tr) not in self.parents.checked,parent_mean=float(self.parents.num[a]/self.parents.den[a])))
        assert len(set(zip(q,k,strict=True)))==len(q)
        self.delivered.update((int(a),int(tracks[b])) for a,b in zip(q,k,strict=True))
        return q,k


def assemble_unit(item,mode,teacher):
    guard = bank.generation_guard()
    c = item['case']
    d,t,v = c['pair'],c['target'],c['evaluated_video']
    root = OUT/mode/d/v
    root.mkdir(exist_ok=True,parents=True)
    stamp = root/'sealed.json'
    if stamp.exists():
        z = bank.read(stamp)
        for file,h in z['files'].items():
            assert sha(root/file)==h
        verify_predictions(Path(z['task']['folder']))
        return str(root),sha(stamp)
    assert sha(item['old'])==item['old_sha']
    old = bank.read(Path(item['old']))
    assert len(old)==item['calls']
    groups = defaultdict(list)
    for r in old:
        groups[r['frame_id']].append(r)
    md = subset_metadata(t,v)
    data = md['videos'][v]
    obs = np.asarray(data['observations'])
    ts = Path(c['temporal_queries'])
    assert sha(ts)==c['temporal_queries_sha256']
    queries = bank.read(ts)['queries']
    ids = [q['query_id'] for q in queries]
    assert [q['expression_id'] for q in md['episodes']]==ids
    with Image.open(Path(data['image_root'])/(f'{int(obs[:,0].min()):06d}'+('.jpg' if t=='SportsMOT' else '.png'))) as im:
        data['width'] = im.width
    types = typed_candidates(data)[0] if t=='KITTI-V2' else None
    texts = [q['query_text'] for q in queries]
    sensor = Sensor(teacher,c,data,groups,queries,item['times'])
    last = []
    def run(journal=None,cut=None):
        def factory(*args):
            rank = LiveRanker(*args,controller=sensor if journal is None else None,
                       times=item['times'],queries=queries,mode=mode,reader=Reader(c),
                       dest=root,video=v,ids=ids,answers=old if journal is None else journal)
            last.append(rank)
            return rank
        values = {}
        score,rows,stats = stream(c,sensor if journal is None else None,root,journal=journal,
            cutoff=cut,ranker_class=factory,feature_root=INPUT/'student'/d,
            external_budget=False,extra_readouts=values)
        rank = last.pop()
        if t=='KITTI-V2':
            predicted = typed_output(c,md,obs,types,texts,rank,score,cut)
        else:
            predicted = outputs(c,values['LEARNED']>0,rank,md,limit=cut)['SCOPE' if t=='SportsMOT' else 'HOLD']
        return predicted,rows,stats,rank.paid

    start = perf_counter()
    mask,new,stats,paid = run()
    online_seconds = perf_counter()-start
    assert [x['frame_id'] for x in new]==[x['frame_id'] for x in old]
    assert len(new)==stats['actual_calls']==len(old)
    assert paid==item['times']==sorted(sensor.receipts)
    live = [x for x in new if not x['cache_hit']]
    assert len(live)==sensor.cost['calls']==2*len(paid)
    assert all(max(x['causal_frames'])<=x['frame_id'] for x in new)
    new_keys = {x['key'] for x in live}
    assert new_keys=={a['key'] for u in sensor.receipts.values() for a in u['answers']}
    for before,after in zip(old,new,strict=True):
        if after['cache_hit']:
            assert address(before)==address(after) and before['key']==after['key']
            assert before['probability']==after['probability']
    cut = max(paid[0],int((obs[:,0].min()+obs[:,0].max())//2))
    short,_,_,_ = run(new,cut=cut)
    np.testing.assert_array_equal(mask[:,obs[:,0]<=cut],short)
    files = {}
    for name,val in [('actions.json',new),('renders.json',sensor.receipts)]:
        f = root/name
        bank.atomic_json(f,val)
        files[name] = sha(f)
    target = root/'predictions'
    seal_mask(target,md,mask.ravel(),target=t,model=bank.PAIRS[d][0],method=mode,GT_open_attempts=len(guard))
    verify_predictions(target)
    assert not guard
    bank.atomic_json(stamp,dict(gt=0,mode=mode,video=v,direction=d,task=dict(pair=d,video=v,method=mode,folder=str(target)),
        prediction_sha=sha(target/'predictions_seal.json'), files=files, old=item['old_sha'],
        cost=sensor.cost,peak=sensor.peak,actual_wall=online_seconds,cut=cut,
        prefix_scores=int(mask[:,obs[:,0]<=cut].size),stats=stats,logical=len(old),
        replacements=len(live),fallbacks=sum(x.get('fallback',False) for x in sensor.receipts.values())))
    print(d,v,mode,len(live),round(online_seconds,2),flush=True)
    return str(root),sha(stamp)


def contract():
    side = dict(id='q',ids=[1,2,3],src=[.85,.55,.1],scene=[.25,.98,.4],base=[False,False,True],
                allowed=[0,1,2])
    f = dict(lists=[side])
    assert allocation(f,'C1','MARGIN')[0][1]==2
    base = allocation(f,'C1','TWO_SCENE')
    assert [j for _,j in base]==[1,2]
    q,j = review.second_offer(f,'C1',base[0],.87)
    assert (q,j)!=base[0] and j in (0,2)
    print('registered real ask modes use legal distinct IDs and conditioned fallback')


def worker(slot):
    bank.configure_worker()
    guard = bank.generation_guard()
    p = bank.read(OUT/'plan.json')
    a = bank.read(OUT/'admission.json')
    assert sha(OUT/'plan.json')==a['plan']
    teacher = bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==bank.EXPECTED_WEIGHT_SHA
    result = {}
    for i in a['shards'][slot]:
        x = p['units'][i]
        student_features(x['case'])
        for j in range(len(ARMS)):
            scope,h = assemble_unit(x,ARMS[(i+j)%len(ARMS)],teacher)
            result[scope]=h
    frozen = teacher.backend.seal_frozen()
    teacher.close()
    assert not guard
    bank.atomic_json(OUT/f'worker_{slot}.json',dict(units=result,GT_open_attempts=0,weights=frozen,
                        plan=a['plan'],physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']))


def launch():
    guard = bank.generation_guard()
    plan_sha = sha(OUT/'plan.json')
    p = bank.read(OUT/'plan.json')
    if not (OUT/'admission.json').exists():
        cards,snapshot = bank.admit()
        assert len(cards)>=4
        shards = [[] for _ in cards[:4]]
        load = [0 for s in shards]
        for i,u in sorted(enumerate(p['units']),key=lambda a:-a[1]['calls']):
            j = min(range(len(shards)),key=lambda k:(load[k],k))
            shards[j].append(i)
            load[j] += u['calls']+200
        bank.atomic_json(OUT/'admission.json',dict(cards=cards[:4],snapshot=snapshot,shards=shards,plan=plan_sha))
    a = bank.read(OUT/'admission.json')
    assert a['plan']==plan_sha
    current,_ = bank.admit()
    pending = [i for i in range(len(a['cards'])) if not (OUT/f'worker_{i}.json').exists()]
    cards = [c for c in a['cards'] if c in current]
    cards += [c for c in current if c not in cards]
    assert len(cards)>=len(pending)
    def dispatch(it):
        i,card = it
        with (OUT/f'slot_{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_paired_live','worker',str(i)],
                stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=card),check=True)
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(dispatch,zip(pending,cards)))
    units,tasks = {},[]
    receipts = []
    for i in range(len(a['cards'])):
        r = bank.read(OUT/f'worker_{i}.json')
        assert not r['GT_open_attempts'] and r['weights']['frozen_parameters_unchanged'] and r['plan']==plan_sha
        units.update(r['units'])
        receipts.append(r['weights'])
    costs = defaultdict(dict)
    for root,h in units.items():
        path = Path(root)
        assert sha(path/'sealed.json')==h
        r = bank.read(path/'sealed.json')
        assert not r['gt']
        assert sha(Path(r['task']['folder'])/'predictions_seal.json')==r['prediction_sha']
        tokens = bank.read(path/'renders.json')
        costs[r['direction'],r['video']][r['mode']] = [
            (t,g['scene_tokens'],[(x['images'],x['tokens'],x['batch_size']) for x in g['answers']])
            for t,g in tokens.items()]
        tasks.append(r['task'])
    assert len(tasks)==len(p['units'])*len(ARMS)
    for matrix in costs.values():
        assert len(matrix)==len(ARMS) and all(v==matrix['DONOR'] for v in matrix.values())
    assert not guard
    bank.atomic_json(OUT/'before_GT.json',dict(gt=0,units=units,tasks=tasks,plan=plan_sha,weights=receipts,
        exact_actual_visual_cost=True,scope=len(p['units']),new_calls=sum(2*len(x['times']) for x in p['units'])*len(ARMS)))
    print('predictions sealed, actual matched visual costs across',len(tasks),'run videos',flush=True)


def slices(plan,methods):
    from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
    from scripts.a800_face_predicate_ceiling import matrices,predicate
    meaning = {}
    for u in plan['units']:
        c = u['case']
        d,v = c['pair'],c['evaluated_video']
        delivery = Path(c['temporal_queries'])
        assert sha(delivery)==c['temporal_queries_sha256']
        queries = bank.read(delivery)['queries']
        a = parse_v4_query_semantics([r['query_text'] for r in queries])
        tags = {}
        for q,attrs in zip(queries,a,strict=True):
            labels = [predicate(q['query_text']),
                      'LEXICAL_SUPPORTED' if bank.atoms(q['query_text']) else 'LEXICAL_UNSUPPORTED']
            if c['target']=='KITTI-V2':
                labels.append({-1:'TEXT_HUMAN',0:'TEXT_OTHER',1:'TEXT_VEHICLE'}[attrs['ent']])
            tags[v+'+'+q['query_id']]=labels
        meaning[d,v]=tags
    output={}
    for d,arms in methods.items():
        totals = defaultdict(lambda:defaultdict(lambda:np.zeros((2,19))))
        entries = Counter()
        for m,flows in arms.items():
            for task in flows:
                tags = meaning[d,task['video']]
                measured = matrices(Path(task['folder']))
                assert set(measured)==set(tags)
                for uid,x in measured.items():
                    for g in tags[uid]:
                        totals[g][m] += x
                        if m=='DONOR':
                            entries[g]+=1
        output[d] = {g:dict(episodes=entries[g],HOTA={m:float(hota(a)) for m,a in v.items()})
                     for g,v in totals.items()}
    return output


def historical_kd(direction,videos):
    from scripts.a800_face_conditional_transfer import KD,CONTROLS
    from scripts.a800_face_full_budget_fixed4800 import OUT as FULL
    modes = {}
    for origin,budget in ((KD,'MATCH25'),(FULL,'FULL')):
        cases = {v:bank.read(origin/'units'/direction/v/'sealed.json')['tasks'] for v in videos}
        for key,name in CONTROLS.items():
            method = 'FIXED4800_'+name+'_'+budget
            selected = [next(t for t in options if t['method']==method) for options in cases.values()]
            modes[budget+'_'+key] = metrics(selected)
    return modes


def audit_purchased_answers(plan,sealed_units):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_roster_choice import mask_from_seal
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps

    totals = defaultdict(lambda: defaultdict(Counter))
    for item in plan['units']:
        case = item['case']
        direction, target, video = (case[k] for k in ('pair','target','evaluated_video'))
        md = subset_metadata(target,video)
        data = md['videos'][video]
        indices = defaultdict(list)
        for i,(frame,track) in enumerate(data['observations']):
            if frame in item['times']:
                indices[frame].append((track,i))
        query_rows = {ep['expression_id']:i for i,ep in enumerate(md['episodes'])}
        truth_by_query = {}
        matches = {}

        def observed(query,frame,track):
            if query not in truth_by_query:
                truth_by_query[query] = load_eval_gt(gt_root(target),video,query)
            if (query,frame) not in matches:
                candidates = indices[frame]
                boxes = [xyxy([float(x) for x in data['lines'][i].split(',')[2:6]]) for _,i in candidates]
                truth = [box for _,box in truth_by_query[query].get(frame,[])]
                matched = matched_pairs(overlaps(boxes,truth),list(range(len(boxes))))
                matches[query,frame] = {candidate:(i,j in matched) for j,(candidate,i) in enumerate(candidates)}
            i, is_match = matches[query,frame][track]
            return (query_rows[query],i), is_match

        for mode in ARMS:
            root = OUT/mode/direction/video
            stamp = bank.read(root/'sealed.json')
            assert sha(root/'sealed.json') == sealed_units[str(root)]
            assert sha(root/'renders.json') == stamp['files']['renders.json']
            predicted = mask_from_seal(root/'predictions',md)
            if mode == 'DONOR':
                donor = predicted
            summary = totals[direction][mode]
            for frame,record in bank.read(root/'renders.json').items():
                for answer in record['answers']:
                    request = answer['request']
                    assert int(frame) == request['frame_id']
                    cell, truth = observed(request['query_id'],int(frame),request['track_id'])
                    probability = answer['probability']
                    yes = probability > .5
                    relative = int(predicted[cell])-int(donor[cell])
                    summary.update(calls=1,positive=int(truth),correct=int(truth==yes),
                                   true_yes=int(truth and yes),false_yes=int(not truth and yes),
                                   brier_sum=(probability-int(truth))**2,
                                   selected_true_added=int(truth and relative==1),
                                   selected_true_removed=int(truth and relative==-1),
                                   selected_false_added=int(not truth and relative==1),
                                   selected_false_removed=int(not truth and relative==-1))
    return dict(totals)


def evaluate():
    pin = OUT/'before_GT.json'
    s = bank.read(pin)
    assert not s['gt'] and s['exact_actual_visual_cost'] and sha(OUT/'plan.json')==s['plan']
    official_part(pin,OUT/'official.json')
    p = bank.read(OUT/'plan.json')
    original = {(u['case']['pair'],u['case']['evaluated_video']):u['original'] for u in p['units']}
    paired = defaultdict(lambda:defaultdict(dict))
    addresses = defaultdict(dict)
    cost = defaultdict(lambda:defaultdict(Counter))
    per_methods = defaultdict(lambda:defaultdict(list))
    for name,h in s['units'].items():
        path = Path(name)
        assert sha(path/'sealed.json')==h
        r = bank.read(path/'sealed.json')
        d,v,m = (r[a] for a in ('direction','video','mode'))
        row = dict(r['cost'],actual_wall=r['actual_wall'],replacements=r['replacements'],fallback=r['fallbacks'],logical=r['logical'])
        cost[d][m].update(row)
        online = bank.read(path/'renders.json')
        cost[d][m]['fresh_text_tokens'] += sum(x['input_tokens']-x['tokens'] for v in online.values() for x in v['answers'])
        addresses[d,v][m] = {t:[address(x['request']) for x in a['answers']] for t,a in online.items()}
        cost[d][m]['peak_bytes'] = max(cost[d][m]['peak_bytes'],r['peak'])
        task = r['task']
        per_methods[d][m].append(task)
        paired[d][v][m] = official([task])
    comparisons = [('TWO_SCENE','DONOR'),('TWO_SCENE','MARGIN'),('SEQUENTIAL','TWO_SCENE')]
    tables,bootstrap = {},defaultdict(list)
    reproduce_error = 0.
    for d,view in paired.items():
        vids = sorted(view)
        k = len(vids)
        seq = np.stack([[view[v][m] for m in ARMS] for v in vids])
        m = hota(seq.sum(0))
        rng = np.random.RandomState(0)
        sampled = hota(seq[rng.randint(k,size=(2000,k))].sum(1))
        values = {m:metrics(per_methods[d][m]) for m in ARMS}
        ref = [original[d,v] for v in vids]
        values['HISTORICAL_PARENT'] = metrics(ref)
        match_error = max(abs(values[a]['HOTA']-z) for a,z in zip(ARMS,m,strict=True))
        assert match_error<1e-9
        reproduce_error = max(reproduce_error,match_error)
        effects = {}
        for a,b in comparisons:
            x,y = (ARMS.index(n) for n in (a,b))
            label = f'{a}-{b}'
            df = sampled[:,x]-sampled[:,y]
            bootstrap[label].append(df)
            effects[label] = dict(delta=float(m[x]-m[y]),ci95=np.quantile(df,[.025,.975]).tolist() if k>4 else None)
        changes = Counter()
        for v in vids:
            a = addresses[d,v]
            assert a['TWO_SCENE'].keys()==a['SEQUENTIAL'].keys()
            changes['selected_frames'] += len(a['TWO_SCENE'])
            for t,x in a['TWO_SCENE'].items():
                changes['different_second'] += int(x[1]!=a['SEQUENTIAL'][t][1])
                changes['different_first'] += int(x[0]!=a['SEQUENTIAL'][t][0])
        tables[d] = dict(videos=k,metrics=values,effects=effects,cost=dict(cost[d]),address_changes=changes,
                         historical_KD=historical_kd(d,vids))
    assert set(tables)==set(bank.PAIRS)
    aggregate = {n:dict(delta=float(np.mean([x['effects'][n]['delta'] for x in tables.values()])),
                        ci95=np.quantile(np.mean(a,axis=0),[.025,.975]).tolist()) for n,a in bootstrap.items()}
    gates = {}
    for a in ('DONOR','MARGIN'):
        label = 'TWO_SCENE-'+a
        gates[a] = aggregate[label]['delta']>=.3 and aggregate[label]['ci95'][0]>0 and sum(
            r['effects'][label]['delta']>0 for r in tables.values())>=4
    gates['SEQUENTIAL'] = aggregate['SEQUENTIAL-TWO_SCENE']['delta']>=.3 and (
        aggregate['SEQUENTIAL-TWO_SCENE']['ci95'][0]>0 and tables['C4']['effects']['SEQUENTIAL-TWO_SCENE']['delta']>0)
    dst = bank.PUBLIC/(NAME+'.json')
    bank.atomic_json(dst,dict(results=tables,aggregate=aggregate,gate=gates,plan=p,GT_open_attempts=0,
        seal=sha(pin),official=sha(OUT/'official.json'),fresh_calls=s['new_calls'],exact_actual_visual_cost=True,
        offline_slices=slices(p,per_methods),purchased_answer_diagnostic=audit_purchased_answers(p,s['units']),
        max_independent_HOTA_abs_error=reproduce_error))
    print(json.dumps(dict(aggregate=aggregate,gates=gates),indent=2))


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('what',choices=['contract','plan','launch','worker','evaluate'])
    cli.add_argument('shard',type=int,nargs='?')
    p = cli.parse_args()
    if p.what=='worker':
        worker(p.shard)
    else:
        globals()[p.what]()
