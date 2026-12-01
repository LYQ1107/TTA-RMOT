"""Recover the committed continuous ranking from causal actions and exchange counts both ways."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import time
import numpy as np
from scipy.special import softmax
import torch
from scripts.a800_face_membership_value import (Gaze,OrderedPair,OUT as MAIN,METHODS,Reader,cases,read,file_sha,atomic_json,
    stream,FEATURES,hypotheses,mask_from_seal,verify_predictions,subset_metadata,seal_mask,PAIRS,generation_guard)
from scripts.a800_face_pair_visual_full import KD,CONTROLS,project_framewise

OUT=MAIN.parent/'face_membership_countmatch_20261201'


class Ranked(Gaze):
    def emit(self,margin,pred):
        visual=OrderedPair.emit(self,margin,pred)>0
        old_order=self.readouts['ORDER']
        _,bits=self.roster.outputs(visual,margin,pred,self.tids)
        prob=.2+.6*visual
        used=self.roster.asked
        if used.any():
            h=hypotheses(visual[used],margin[used],pred[used],self.tids)
            bank=np.einsum('qh,qht->qt',softmax(self.roster.log_weights[used],axis=1),h)
            w=self.roster.trust()
            prob[used]=(1-w)*prob[used]+w*bank
        order=np.lexsort((np.broadcast_to(self.tids,bits.shape),-old_order,-prob,~bits),axis=1)
        self.readouts={'ORDER':-np.argsort(order,axis=1)}
        return np.where(bits,1.,-1.)


def one(c):
    torch.set_num_threads(1);guard=generation_guard()
    p,v=c['pair'],c['evaluated_video'];src=MAIN/'VALUE'/p/v;dest=OUT/p/v
    if (dest/'sealed.json').is_file():return
    s=read(src/'sealed.json')
    assert file_sha(src/'actions.json')==s['files']['actions.json'] and not s['GT_open_attempts']
    md=subset_metadata(c['target'],v)
    dest.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();extra={}
    def build(*args):return Ranked(*args,policy='VALUE',reader=Reader(c))
    z,_,stats=stream(c,None,dest,journal=read(src/'actions.json'),external_budget=False,ranker_class=build,
                     feature_root=FEATURES,extra_readouts=extra)
    obs=np.array(md['videos'][v]['observations']);bits=z>0;order=extra['ORDER']
    np.testing.assert_array_equal(bits,mask_from_seal(src/'RSI',md))
    np.testing.assert_array_equal(bits,project_framewise(order,bits,obs))
    assert stats['actual_calls']==s['calls']
    tasks=[];uids=read(KD/'units'/p/v/'sealed.json')['tasks']
    for tag,name in CONTROLS.items():
        kd=next(Path(t['folder']) for t in uids if t['method']=='FIXED4800_'+name+'_MATCH25')
        scores=np.load(kd/'scores.npy',mmap_mode='r').reshape(z.shape)
        kd_bits=scores>0
        np.testing.assert_array_equal(kd_bits,mask_from_seal(kd,md))
        np.testing.assert_array_equal(kd_bits,project_framewise(scores,kd_bits,obs))
        for key,new in [('P_AT_'+tag,project_framewise(order,kd_bits,obs)),(tag+'_AT_P',project_framewise(scores,bits,obs))]:
            f=dest/key;f.mkdir(exist_ok=True)
            seal_mask(f,md,new.ravel(),target=c['target'],model=PAIRS[p][0],method=key,GT_open_attempts=len(guard))
            tasks.append(dict(pair=p,video=v,method=key,folder=str(f)))
    assert not guard
    atomic_json(dest/'sealed.json',dict(tasks=tasks,files={},calls=0,source=file_sha(src/'sealed.json'),
               prediction_identical=True,seconds=time.monotonic()-start,GT_open_attempts=0))


def run():
    pending={(c['pair'],c['evaluated_video']):c for c in sorted(cases(),key=lambda c:-c['logical_budget'])}
    active={}
    with ProcessPoolExecutor(8) as pool:
        while pending or active:
            for (p,v),c in list(pending.items()):
                if len(active)>=8:break
                if (MAIN/'VALUE'/p/v/'sealed.json').is_file():
                    active[pool.submit(one,c)]=(p,v)
                    del pending[p,v]
            if active:
                for f in wait(active,timeout=5,return_when=FIRST_COMPLETED).done:
                    f.result();del active[f]
            elif pending:
                status=sorted((MAIN/'logs').glob('*_workers.json'))
                if status and any(read(status[-1]).values()):raise RuntimeError('Upstream worker failure')
                time.sleep(4)
    tasks=[];units={}
    for c in cases():
        d=OUT/c['pair']/c['evaluated_video']
        s=read(d/'sealed.json');assert s['prediction_identical'] and not s['GT_open_attempts']
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        units[str(d)]=file_sha(d/'sealed.json');tasks+=s['tasks']
    assert len(tasks)==888 and len(units)==148
    atomic_json(OUT/'before_GT.json',dict(units=units,tasks=tasks,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    master=read(OUT/'before_GT.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    atomic_json(OUT/'official_eval.json',evaluate_many(master['tasks'],max_workers=10))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('run','eval'));a=ap.parse_args()
    {'run':run,'eval':evaluate}[a.stage]()

