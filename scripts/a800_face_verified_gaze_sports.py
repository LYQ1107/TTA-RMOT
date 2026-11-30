"""Additional sports source-video check under unchanged verification and acquisition rules."""
import sys
from scripts.a800_face_verified_gaze import CORE, cases, VerifiedGaze, READOUTS, POLICIES, contract, execute, OUT as FIRST
from scripts.a800_face_dual_question_launch import main

OUT=FIRST.parent/'face_verified_gaze_sports_20261201'


def jobs():
    data=[c for c in cases() if c['target']=='SportsMOT']
    first=CORE['SportsMOT'].rsplit('_c',1)[0]
    video=min(c['evaluated_video'] for c in data if c['evaluated_video'].rsplit('_c',1)[0]!=first)
    return [(p,c) for c in data if c['evaluated_video']==video for p in POLICIES]


if __name__=='__main__':
    if sys.argv[1:]==['launch']:
        main(OUT,'scripts.a800_face_verified_gaze_sports',max_cards=2)
    else:
        execute(OUT,jobs,VerifiedGaze,READOUTS,contract,fixed_quota=False)

