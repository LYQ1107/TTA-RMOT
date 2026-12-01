"""Exhaustively check the roster certificate against vendor HOTA on short tracks."""
from itertools import product
import numpy as np
from scripts.a800_face_roster_choice_oracle import OUT,PUBLIC,GRID,bounds,atomic_json
from trackeval.metrics.hota import HOTA


def main():
    metric=HOTA()
    fs=np.repeat(np.arange(1,5),3);frame=np.r_[0,fs[::3]];tid=np.tile(np.arange(3),4)
    pad=np.vstack((np.full(3,len(fs)),np.arange(len(fs)).reshape(4,3)))
    bins=np.array([0,0,1,1,2])
    cases=0;checked=0;tight=0
    for seed in range(12):
        rng=np.random.RandomState(seed)
        gt=np.array([[t,j,8*j,0,10,10] for t in frame[1:] for j in range(2)],float)
        boxes=np.array([[float(x),0.,10.,10.] for x in rng.randint(-4,21,len(fs))]+[[0.,0.,0.,0.]])
        a,b=rng.rand(2,len(fs))>.5
        sims=[]
        for t in frame[1:]:
            x=boxes[pad[t],0]
            intersection=np.maximum(0.,10.-abs(np.array([0,8])[:,None]-x))*10
            sims.append(intersection/(200.-intersection))
        def actual(mask):
            tr=[tid[fs==t][mask[fs==t]] for t in frame[1:]]
            data=dict(num_tracker_dets=int(mask.sum()),num_gt_dets=len(gt),num_gt_ids=2,num_tracker_ids=3,
                      num_timesteps=4,gt_ids=[np.arange(2)]*4,tracker_ids=tr,
                      similarity_scores=[s[:,mask[fs==t]] for s,t in zip(sims,frame[1:])])
            z=metric.eval_sequence(data)
            return np.stack((z['AssA']*z['HOTA_TP'],z['HOTA_TP']+z['HOTA_FP']+z['HOTA_FN']))
        stat=actual(a)
        cur,_=bounds(gt,np.zeros(5,int),np.array([0,2,2,2,2]),fs,tid,pad,boxes,bins,a,b,stat)
        for scope in (0,1):
            seq=(list(product((0,1),repeat=4)) if not scope else
                 [(0,first,first,second) for first,second in product((0,1),repeat=2)])
            for pick in seq:
                mask=np.where(np.array(pick)[fs-1],b,a)
                z=actual(mask)
                dual=z[0,:,None]-GRID[None,:]*(z[1,:,None]-len(gt))
                slack=cur[scope]-dual
                assert slack.min()>=-1e-10
                tight+=int((slack<1e-10).sum());checked+=int(slack.size);cases+=1
    atomic_json(PUBLIC/'face_roster_choice_check_20261201.json',dict(sequences=cases,dual_checks=checked,
                tight=tight,thresholds=19,lambda_grid=len(GRID),metric='vendor TrackEval HOTA'))
    print(cases,checked,tight)


if __name__=='__main__':main()
