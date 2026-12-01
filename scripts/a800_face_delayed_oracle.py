"""Post-seal optimistic membership corrections on two explicitly limited supports."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_delayed_panel import OUT,read,atomic_json,file_sha,PAIRS
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_membership_reference import selection
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_membership_value import mask_from_seal,seal_mask,verify_predictions
from flex_uda.a100.evaluation_reuse import dataset_for, metrics, write_results
from scripts.a800_face_measurement_tables import table


def lookback(times,obs,window,same_track):
    if not times:return np.zeros(len(obs),bool)
    history=np.unique(times);j=np.searchsorted(history,obs,side='right' if same_track else 'left')-1
    elapsed=obs-history[j.clip(0)]
    return (j>=0)&(elapsed>0)&(elapsed<=window)


def work(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    truth=Truth(t,v);obs=truth.obs;times=obs[:,0];fps=FPS[t];md=truth.md
    qid={e['expression_id']:q for q,e in enumerate(md['episodes'])}
    by_track={tr:np.flatnonzero(obs[:,1]==tr) for tr in np.unique(obs[:,1])}
    y=np.zeros((len(qid),len(times)),bool)
    for q in range(len(qid)):
        for f in truth.seq(q):
            frame=int(f-truth.offset)
            if frame in truth.ix:
                ids=truth.ix[frame];matches=truth.matches(q,frame)
                if matches:y[q,ids]=np.isin(obs[ids,1],list(matches))
    tasks=[];files={}
    for arm in ('B0','B1'):
        d=OUT/'online'/arm/p/v;src=read(d/'sealed.json')
        base=mask_from_seal(d/'VISUAL',md)
        paid=read(d/'actions.json');by_q=defaultdict(list);by_qtr=defaultdict(lambda:defaultdict(list))
        for act in paid:
            q=qid[act['query_id']];tr=act['track_id'];frame=act['frame_id']
            by_q[q].append(frame);by_qtr[q][tr].append(frame)
        recent_id=np.zeros_like(base);recent_query=np.zeros_like(base)
        for q,ts in by_q.items():
            recent_query[q]=lookback(ts,times,2*fps,False)
            for tr,frames in by_qtr[q].items():
                ix=by_track[tr];recent_id[q,ix]=lookback(frames,times[ix],2*fps,True)
        assert recent_id.sum()==src['supported'] and not np.any(recent_id&~recent_query)
        stat={}
        folder=OUT/'oracle'/arm/p/v
        for key,mask in [('ID',recent_id),('QUERY',recent_query)]:
            dest=folder/key
            out=np.where(mask,y,base)
            seal_mask(dest,md,out.ravel(),target=t,model=PAIRS[p][0],method='ORACLE_'+key,
                GT_open_attempts=len(truth.labels),extra={'status':'SEALED_ORACLE_AFTER_GT','offline_oracle_uses_GT':True,'online_source_seal':file_sha(d/'sealed.json'),
                'source_generation_GT_open_attempts':src['GT_open_attempts']})
            tasks.append(dict(folder=str(dest),method='ORACLE_'+key,pair=p,video=v))
            totals=Counter(supported=int(mask.sum()),all_rows=mask.size,GT_pos=int(y.sum()),
                false_negative=int((y&~base).sum()),false_positive=int((~y&base).sum()),
                recovered=int((mask&y&~base).sum()),removed_false=int((mask&~y&base).sum()))
            stat[key]=totals
        atomic_json(folder/'sealed.json',dict(tasks=tasks[-2:],diagnosis=stat,offline_oracle_uses_GT=True))
        files[str(folder)]=file_sha(folder/'sealed.json')
    return tasks,files


def oracle_evaluate(t):
    from trackeval.eval import eval_sequence
    from scripts.pf_diag_common import official_metrics
    from scripts.active_eval import official_stats
    import contextlib
    folder=Path(t['folder']);s=read(folder/'predictions_seal.json')
    assert s['status']=='SEALED_ORACLE_AFTER_GT' and s['GT_open_attempts']==len(s['episodes'])
    assert all(file_sha(Path(r['prediction_path']))==r['prediction_sha256'] for r in s['episodes'])
    dataset,seqs=dataset_for(folder,t['pair'],s);metric_list=metrics()
    tracker=str(folder/'results');names=[m.get_name() for m in metric_list]
    with (folder/'trackeval.log').open('w') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        rows={seq:eval_sequence(seq,dataset,tracker,['pedestrian'],metric_list,names) for seq in seqs}
        write_results(folder,rows,metric_list)
    vals=official_metrics(folder/'results');assert int(vals['Dets'])==s['prediction_rows']
    atomic_json(folder/'official_completion.json',dict(status='PASS',pair=t['pair'],offline_oracle_uses_GT=True,
        metrics=vals,HOTA_unrounded=official_stats(folder)['HOTA_unrounded'],prediction_seal_sha256=file_sha(folder/'predictions_seal.json'),
        detailed_sha256=file_sha(folder/'results/pedestrian_detailed.csv')))
    return str(folder)


def main():
    s=read(OUT/'online_before_GT.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in s['units'].items())
    with ProcessPoolExecutor(8) as pool:items=list(pool.map(work,[c for p in PAIRS for c in selection(p)]))
    tasks=[t for ts,_ in items for t in ts]
    assert len(tasks)==48
    atomic_json(OUT/'oracle_seal.json',dict(tasks=tasks,units={k:v for _,fs in items for k,v in fs.items()},
                offline_oracle_uses_GT=True,online_master=file_sha(OUT/'online_before_GT.json')))
    with ProcessPoolExecutor(10) as pool:done=list(pool.map(oracle_evaluate,tasks))
    atomic_json(OUT/'oracle_eval.json',dict(completed=done,total_tasks=len(done),offline_oracle_uses_GT=True))


if __name__=='__main__':main()

