"""Buy actual current-frame observations chosen for their effect on count uncertainty."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.special import expit

from flex_uda.active.count_gaze import count_model, expected_reduction, Feedback, contract
from flex_uda.active.pair_decision import nominate, corrected
from scripts.a800_face_delayed_online import cohort
from scripts.a800_face_delayed_panel import OUT as HISTORY, admit
from scripts.a800_face_membership_value import (
    OrderedPair, Reader, FEATURES, Teacher, configure_worker, stream, subset_metadata,
    generation_guard, read, file_sha, atomic_json, PAIRS, seal_mask, verify_predictions)

OUT = HISTORY.parent / 'face_count_gaze_20261201'
ARMS = ('FIXED', 'RECURSIVE')


class CountGaze(OrderedPair):
    def __init__(self, *args, reader, arm):
        super().__init__(*args, reader=reader, paired=False, batches=None)
        self.arm = arm
        self.feedback = Feedback()
        self.count_gaze_batches = 0
        self.paid_identities = set()
        self.count_forecasts = []

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix,
               batch, available, descriptors):
        q, k = super().choose(frame, tracks, margin, logits, probs, prediction, crosses,
                              mix, batch, available, descriptors)
        self.count_gaze_batches += 1
        reserved = self.count_gaze_batches % 2 == 1
        inside = self.initial_mask(margin, prediction)
        if len(tracks) > 1:
            alt = self.visual(margin, prediction)
            pair = self.proposals if self.proposals is not None else nominate(inside, alt, tracks)
            inside = corrected(inside, pair, alt, np.ones(2), tracks)
        model = {}
        for i in np.unique(q):
            source = expit(margin[i].astype(float))
            model[i] = source, count_model(inside[i], source)
        row, original = int(q[-1]), int(k[-1])
        blocked = set(zip(q[:-1], k[:-1]))
        options = sorted((j for j,t in enumerate(tracks) if (row,j) not in blocked and
                          (row,int(t)) not in self.paid_identities), key=lambda j: int(tracks[j]))
        source, hypotheses = model[row]
        def preferred(weights):
            if reserved or not options:
                return original
            utility = expected_reduction(hypotheses, source, weights[inside[row].astype(int)])
            best = max(options, key=lambda j: utility[j])
            return best if utility[best] > utility[original] + 1e-15 else original
        fixed = preferred(np.full(2, .5))
        weights = self.feedback.coefficients()
        learned = preferred(weights)
        chosen = learned if self.arm == 'RECURSIVE' else fixed
        if chosen != original:
            k = k.copy()
            k[-1] = chosen
            paid = set(zip(q,k))
            self.tested = [test for test in self.tested if len(q)-1 not in test[1:3]]
            self.selected_pairs = [(r,a,b) for r,a,b in self.selected_pairs if (r,a) in paid and (r,b) in paid]
            track = int(tracks[chosen])
            self.pending[-1] = dict(frame=int(frame),q=row,track=track,
                proposed=bool(self.parents.prev.get(track,np.zeros(self.nq,bool))[row]),
                fresh=(row,track) not in self.parents.checked,parent_mean=float(self.parents.num[row]/self.parents.den[row]))
        self.batch_record = dict(frame=int(frame),reserved=reserved,
            before_count=int(inside[row].sum()), candidates=len(tracks), original_member=bool(inside[row,original]),
            original=int(tracks[original]),chosen=int(tracks[chosen]),fixed=int(tracks[fixed]),
            learned=int(tracks[learned]),weights=weights.tolist(),predictions=[])
        for i,j in zip(q,k):
            raw,h = model[i]
            member = bool(inside[i,j])
            x = float(raw[j])
            forecast = float(.2+.6*h[:,j].mean())
            track = int(tracks[j])
            self.batch_record['predictions'].append(dict(q=int(i),track=track,member=member,
                first=(int(i),track) not in self.paid_identities,source=x,forecast=forecast,
                fixed=(x+forecast)/2,learned=x+weights[int(member)]*(forecast-x)))
        return q,k

    def local_evidence(self,frame,tracks,q,k,answers):
        records = self.batch_record['predictions']
        for r,i,j,y in zip(records,q,k,answers,strict=True):
            key = (int(i),int(tracks[j]))
            assert key == (r['q'],r['track'])
            r['answer'] = float(y)
            if self.batch_record['reserved'] and r['first']:
                self.feedback.observe(r['member'],r['source'],r['forecast'],float(y))
            self.paid_identities.add(key)
        self.count_forecasts.append(self.batch_record)
        return q,k,answers

    def emit(self,margin,pred):
        output = super().emit(margin,pred)
        self.readouts = {'VISUAL':output}
        return output


def unit(c, arm, teacher, guard):
    pair,video,target = c['pair'],c['evaluated_video'],c['target']
    d = OUT/arm/pair/video
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        s=read(d/'sealed.json')
        assert all(file_sha(d/f)==h for f,h in s['files'].items())
        verify_predictions(d/'VISUAL')
        return
    original = HISTORY/'online'/'B0'/pair/video
    receipt = read(original/'sealed.json')
    assert file_sha(original/'actions.json') == receipt['files']['actions.json']
    clock = [a['frame_id'] for a in read(original/'actions.json')]
    held=[]
    def build(*args):
        g=CountGaze(*args,reader=Reader(c),arm=arm)
        held.append(g)
        return g
    teacher.begin(d)
    start=time.perf_counter()
    scores,paid,stats=stream(c,teacher,d,ranker_class=build,feature_root=FEATURES,external_budget=False)
    elapsed=time.perf_counter()-start
    assert [a['frame_id'] for a in paid] == clock
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in paid)
    md=subset_metadata(target,video)
    pred=d/'VISUAL'
    pred.mkdir(exist_ok=True)
    seal_mask(pred,md,(scores>0).ravel(),target=target,model=PAIRS[pair][0],method='VISUAL',GT_open_attempts=len(guard))
    files={}
    for name,data in [('actions.json',paid),('forecasts.json',held[0].count_forecasts)]:
        atomic_json(d/name,data)
        files[name]=file_sha(d/name)
    for path,_ in teacher.logs:
        files[str(path.relative_to(d))]=file_sha(path)
    assert not guard and sum(len(b['predictions']) for b in held[0].count_forecasts)==len(clock)
    atomic_json(d/'sealed.json',dict(files=files,tasks=[dict(pair=pair,video=video,method='VISUAL',folder=str(pred))],
        stats=stats,actual_calls=len(clock),recovered_calls=sum(a['cache_hit'] for a in paid),wall=elapsed,
        gpu_forward_seconds=sum(float(b['seconds']) for _,b in teacher.logs),
        reference=file_sha(original/'sealed.json'),GT_open_attempts=0))


def launch(all_cases):
    contract()
    cards,snapshot=admit()
    jobs=list(PAIRS)
    cards=cards[:len(jobs)]
    if not cards:
        raise RuntimeError('No admitted A800')
    logs=OUT/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    scope='full' if all_cases else 'pilot'
    atomic_json(logs/(scope+'_admission.json'),dict(cards=cards,snapshot=snapshot))
    def run(index):
        for p in jobs[index::len(cards)]:
            with (logs/(scope+'_'+p+'.log')).open('a') as log:
                cmd=[sys.executable,'-m','scripts.a800_face_count_gaze','work','--pair',p]
                subprocess.run(cmd+(['--all'] if all_cases else []),stdout=log,stderr=subprocess.STDOUT,check=True,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[index]))
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(run,range(len(cards))))
    units={};tasks=[]
    for p in PAIRS:
        for c in cohort(p,all_cases):
            for arm in ARMS:
                d=OUT/arm/p/c['evaluated_video']
                s=read(d/'sealed.json')
                assert all(file_sha(d/n)==h for n,h in s['files'].items()) and not s['GT_open_attempts']
                verify_predictions(d/'VISUAL')
                units[str(d)]=file_sha(d/'sealed.json')
                tasks.extend(s['tasks'])
    assert len(units)==(296 if all_cases else 24)
    atomic_json(OUT/(scope+'_before_GT.json'),dict(units=units,tasks=tasks,GT_open_attempts=0))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/(scope+'_eval.json'),evaluate_many(tasks,max_workers=8))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['launch','work'])
    ap.add_argument('--pair',choices=list(PAIRS))
    ap.add_argument('--all',action='store_true')
    args=ap.parse_args()
    if args.mode=='launch':
        launch(args.all)
    else:
        configure_worker()
        guard=generation_guard()
        teacher=Teacher(OUT/(args.pair+'.sqlite'))
        for c in cohort(args.pair,args.all):
            for arm in ARMS:
                unit(c,arm,teacher,guard)
        if teacher.client:
            teacher.client.close()

