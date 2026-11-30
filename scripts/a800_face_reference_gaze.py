"""Paired actual-versus-duplicate target comparison with prefix-selected rival identities."""
import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
import subprocess
import sys

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import _draw_peripheral_frame, _draw_foveal_crop
from scripts import a800_face_temporal_evidence as experiment
from scripts.a800_face_stream25 import cases, read, V6

ROOT = V6.parent/'face_reference_gaze_20261201'


def subset():
    rows=[]
    for pair in ('C1','C3','C4','C6'):
        videos=sorted(c['evaluated_video'] for c in cases() if c['pair']==pair)
        rows.extend([(pair,videos[0]),(pair,videos[-1])])
    return rows


def rival_id(tracks, probabilities, target):
    ids=np.flatnonzero(tracks!=target)
    if not len(ids):
        return None
    pos=np.flatnonzero(tracks==target).item()
    order=np.lexsort((tracks[ids],np.abs(probabilities[ids]-probabilities[pos])))
    return int(tracks[ids[order[0]]])


class GazeTeacher(experiment.PairedTeacher):
    def __init__(self,*args,rivals,**kwargs):
        super().__init__(*args,**kwargs)
        self.rivals=rivals

    def render(self,client,req,frame,images,prompt,clip):
        rid=self.rivals[frame,req['query_id'],req['track_id']]
        assert max(clip['causal_frames'])<=frame
        if rid is None:
            return images,prompt,False,dict(rival=None)
        key=req['target'],req['video_id']
        obs=client.views.observations[key,frame,req['track_id']]
        other=client.views.observations[key,frame,rid]
        full=client.views.frame(key,frame)[0]
        broad,_=_draw_peripheral_frame(full,obs,max_side=client.periph_max_side,draw_trail=False)
        target=_draw_foveal_crop(full,obs,client.views.upstream,image_size=320,margin_ratio=.2)
        rival=target
        if self.arm=='RIVAL':
            rival=_draw_foveal_crop(full,other,client.views.upstream,image_size=320,margin_ratio=.2)
        text=(f'Image 1 marks the target with a red box. In Image 2 the left crop shows this target and '
              f'the right crop is for visual reference. Both individuals may satisfy the description. '
              f'Does the target on the left match the description "{req["query_text"]}"? Answer Yes or No.')
        return [broad,experiment.panel(target,rival)],text,True,dict(rival=rid)


def generate(pair,video):
    rivals={}
    def capture(baseline,answers,case):
        queries=read(Path(case['temporal_queries']))['queries']
        idx={x['query_id']:i for i,x in enumerate(queries)}
        questions=defaultdict(list)
        for a in answers:
            questions[a['frame_id']].append((a['query_id'],a['track_id']))
        class FixedGaze(baseline):
            def __init__(self,*args):
                super().__init__(*args)
                self.register=not rivals
            def record_before_questions(self,frame,tracks,margin,prediction):
                if self.register:
                    for q,t in questions.get(frame,[]):
                        rivals[frame,q,t]=rival_id(tracks,prediction[idx[q]],t)
        return FixedGaze
    experiment.generate(pair,video,partial(GazeTeacher,rivals=rivals),capture)


def contract():
    experiment.contract()
    assert rival_id(np.array([6,2,4]),np.array([.4,.4,.4]),6)==2
    assert rival_id(np.array([6,2,4]),np.array([.4,.8,.42]),6)==4
    assert rival_id(np.array([6]),np.array([.4]),6) is None


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    parser.add_argument('--pair',choices=('C1','C3','C4','C6'))
    parser.add_argument('--video')
    args=parser.parse_args()
    experiment.CASES=subset()
    experiment.OUT=ROOT
    experiment.ARMS=('DUPLICATE','RIVAL')
    if args.phase=='contract':
        contract()
    elif args.phase=='generate':
        if args.video:
            assert (args.pair,args.video) in experiment.CASES
            generate(args.pair,args.video)
        else:
            for pair,v in experiment.CASES:
                if args.pair==pair and not all((ROOT/pair/v/a/'sealed.json').exists() for a in experiment.ARMS):
                    subprocess.run([sys.executable,'-m','scripts.a800_face_reference_gaze','generate',
                                    '--pair',pair,'--video',v],check=True)
    else:
        experiment.evaluate('face_reference_gaze_20261201.json')
