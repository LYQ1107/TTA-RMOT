"""Compare three causal same-person lookbacks without changing paid question order."""
import argparse
from collections import defaultdict, deque
from functools import partial
from hashlib import sha256
import subprocess
import sys

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.teacher.peripheral_foveal_views import _draw_peripheral_frame, _draw_foveal_crop
from scripts import a800_face_temporal_evidence as experiment
from scripts.a800_face_stream25 import V6, PUBLIC, read
from scripts.a800_face_stream25_kd import FRESH
from scripts.a800_face_v6_verify_trackeval import pool
from scripts.a800_face_visibility_audit import coverage

ROOT = V6.parent/'face_refixation_20261201'
VIDEOS = ('dancetrack0005','dancetrack0094')
CASES = [(p,v) for p in ('C1','C6') for v in VIDEOS]
ARMS = ('CURRENT','LOW_OVERLAP','UNIFORM_PAST')


def pick(history,video,frame,track):
    latest=history[-1][0]
    assert latest==frame
    best=min(history,key=lambda tv:(tv[1],-tv[0]))[0]
    seed=int.from_bytes(sha256(f'{video}/{frame}/{track}'.encode()).digest()[:4],'little')
    random=history[np.random.RandomState(seed).randint(len(history))][0]
    return dict(CURRENT=frame,LOW_OVERLAP=best,UNIFORM_PAST=random)


class Lookback(experiment.PairedTeacher):
    def __init__(self,*args,selected,**kwargs):
        super().__init__(*args,**kwargs)
        self.selected=selected

    def render(self,client,req,frame,images,prompt,clip):
        key=req['target'],req['video_id']
        tid=req['track_id']
        reference=self.selected[frame,tid][self.arm]
        assert 0<=frame-reference<=20
        now=client.views.observations[key,frame,tid]
        past=client.views.observations[key,reference,tid]
        context,_=_draw_peripheral_frame(client.views.frame(key,frame)[0],now,max_side=client.periph_max_side)
        crop=_draw_foveal_crop(client.views.frame(key,reference)[0],past,client.views.upstream,image_size=320,margin_ratio=.2)
        text=(f'Image 1 marks the target now. Image 2 shows a close-up of the same tracked person. '
              f'Does the marked person match the description "{req["query_text"]}"? Answer Yes or No.')
        clip['causal_frames']=sorted({reference,frame})
        return [context,crop],text,True,dict(reference_frame=reference)


def generate(pair,video):
    chosen={}
    def capture(baseline,answers,case):
        asked=defaultdict(set)
        for r in answers:
            asked[r['frame_id']].add(r['track_id'])
        class Scheduled(baseline):
            def __init__(self,*args):
                super().__init__(*args)
                self.record=not chosen
                self.history=defaultdict(deque)
            def descriptors_for_frame(self,frame,tracks,boxes,features,valid):
                if self.record:
                    xywh=boxes.copy()
                    xywh[:,:2]-=xywh[:,2:]/2
                    for t,val in zip(tracks,coverage(xywh)):
                        h=self.history[t]
                        while h and h[0][0]<frame-20:
                            h.popleft()
                        h.append((frame,val))
                        if t in asked.get(frame,()):
                            chosen[frame,int(t)]=pick(h,video,frame,int(t))
                return super().descriptors_for_frame(frame,tracks,boxes,features,valid)
        return Scheduled
    experiment.generate(pair,video,partial(Lookback,selected=chosen),capture)


def report():
    d=read(PUBLIC/'face_refixation_20261201.json')['results']
    by={}
    for pair in ('C1','C6'):
        tasks=[]
        counts={a:dict(n=0,old=0,false_yes=0,false_no=0,forward_sec=0.) for a in ARMS}
        for v in VIDEOS:
            tasks.append(dict(pair=pair,video=v,method='ORIGINAL',folder=str(FRESH/pair/v/'DIRECT')))
            for a in ARMS:
                f=ROOT/pair/v/a
                tasks.append(dict(pair=pair,video=v,method=a,folder=str(f)))
                for b in read(f/'batches.json'):
                    counts[a]['old']+=sum(i['reference_frame']<b['frame'] for i in b['inputs'])
                arm=d[pair+'/'+v]['arms'][a]
                counts[a]['n']+=arm['logical']
                counts[a]['false_yes']+=arm['groups']['False']['wrong']
                counts[a]['false_no']+=arm['groups']['True']['wrong']
                counts[a]['forward_sec']+=arm['forward_seconds']
        by[pair]=dict(HOTA={k.split('/')[1]:r['HOTA'] for k,r in pool(tasks).items()},counts=counts)
    atomic_json(PUBLIC/'face_refixation_pooled_20261201.json',by)
    print(by,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    p.add_argument('--pair',choices=('C1','C6'))
    p.add_argument('--video',choices=VIDEOS)
    p.add_argument('--arm',choices=ARMS)
    a=p.parse_args()
    experiment.CASES=CASES
    experiment.ARMS=ARMS
    experiment.OUT=ROOT
    if a.phase=='contract':
        assert pick([(0,.3),(1,.1),(5,.1),(8,.6)],'test',8,2)['LOW_OVERLAP']==5
        assert set(pick([(7,.3)],'test',7,2).values())=={7}
    elif a.phase=='generate':
        assert (a.pair,a.video) in CASES
        if a.arm:
            experiment.ARMS=(a.arm,)
            generate(a.pair,a.video)
        else:
            for arm in ARMS:
                if not (ROOT/a.pair/a.video/arm/'sealed.json').exists():
                    subprocess.run([sys.executable,'-m','scripts.a800_face_refixation','generate',
                                    '--pair',a.pair,'--video',a.video,'--arm',arm],check=True)
    else:
        experiment.evaluate('face_refixation_20261201.json')
        report()
