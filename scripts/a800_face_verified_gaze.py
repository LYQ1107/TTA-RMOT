"""Fresh, fixed second-video trial with independent positive verification."""
import sys
import numpy as np

from flex_uda.active.verified_gaze import VerifiedGazeMemory
from scripts.a800_face_dual_question import OUT as DUAL, DualGaze, execute
from scripts.a800_face_shared_scene import CORE, cases

OUT=DUAL.parent/'face_verified_gaze_20261201'
POLICIES=('FIXED','FEEDBACK')
READOUTS=('LOCAL','DROP','CERT','RSI')


class VerifiedGaze(DualGaze):
    def __init__(self,*args,qids,**kwargs):
        super().__init__(*args,qids=qids,**kwargs)
        self.memory=VerifiedGazeMemory(qids)


def jobs():
    data=cases()
    videos={}
    for target,prior in CORE.items():
        ordered=sorted({c['evaluated_video'] for c in data if c['target']==target})
        videos[target]=next(v for v in ordered[1:] if v!=prior)
    return [(a,c) for c in data if c['evaluated_video']==videos[c['target']] for a in POLICIES]


def contract():
    mem=VerifiedGazeMemory(['jacket'])
    ids=np.array([11,12,13]);local=np.array([[False,False,False]])
    ranks=np.zeros((1,3))
    q=np.array([0]);k=np.array([0])
    _,_,wide=mem.choose('FEEDBACK',0,ids,ranks,q,k)
    assert not wide.any()
    mem.emit(~local,ranks,ids)
    _,_,wide=mem.choose('FIXED',4,ids,ranks,q,k)
    assert wide.all()
    mem.observe(0,ids,q,k,np.array([.9]),wide,[[.7,.1,.2]])
    assert not mem.emit(local,ranks,ids)['CERT'].any()
    mem.observe(0,ids,q,k,np.array([.99]),~wide,[None])
    assert not mem.emit(local,ranks,ids)['CERT'].any()
    mem.observe(1,ids,q,k,np.array([.99]),~wide,[None])
    assert mem.emit(local,ranks,ids)['CERT'].tolist()==[[True,False,False]]
    mem.observe(2,ids,q,k,np.array([0.]),~wide,[None])
    assert not mem.emit(local,ranks,ids)['CERT'].any()
    assert len(mem.receipts)==1 and mem.sign_trust()[1]>.5
    mem.observe(3,ids,q,k,np.array([0.]),wide,[[0.,0.,1.]])
    assert not mem.emit(~local,ranks,ids)['DROP'].any()
    assert len(jobs())==12
    print('Acquisition, independent fixation, recent rejection and counted signed update pass',flush=True)


if __name__=='__main__':
    if sys.argv[1:] == ['launch']:
        from scripts.a800_face_dual_question_launch import main
        main(OUT,'scripts.a800_face_verified_gaze')
    else:
        execute(OUT,jobs,VerifiedGaze,READOUTS,contract,fixed_quota=False)

