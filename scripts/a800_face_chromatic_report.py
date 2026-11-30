"""Post-seal assessment of real and identity-shuffled physical measurements."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from flex_uda.active.chromatic_evidence import MeasuredQueries
from scripts.a800_face_chromatic import OUT, sample, cases, read, file_sha, atomic_json, subset_metadata, mask_from_seal
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_conditional_transfer import KD,CONTROLS,PUBLIC
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stream25_report import hota,official

DEST=PUBLIC/'face_chromatic_20261201.json'
PILOT={(c['pair'],c['evaluated_video']) for c in sample()}


def measured(items):
    c=items[0];v,target=c['evaluated_video'],c['target']
    md=subset_metadata(target,v)
    obs,truth=labels(md,target,v)
    addr={tuple(t):j for j,t in enumerate(obs)}
    result={}
    for c in items:
        p=c['pair']
        dims=MeasuredQueries([q['query_text'] for q in read(Path(c['temporal_queries']))['queries']])
        ctr=read(KD/'units'/p/v/'sealed.json')
        tasks={k:next(t for t in ctr['tasks'] if t['method']=='FIXED4800_'+j+'_MATCH25') for k,j in CONTROLS.items()}
        arms=('replay','live') if (p,v) in PILOT else ('replay',)
        by_arm={}
        for a in arms:
            f=OUT/a/p/v;s=read(f/'sealed.json')
            assert s['calls']==ctr['calls'] and all(file_sha(f/k)==h for k,h in s['files'].items())
            tasks.update({a+'/'+t['method']:t for t in s['tasks']})
            prior=mask_from_seal(f/'BASE',md);cur=mask_from_seal(f/'COLOR',md)
            move=prior!=cur
            d={}
            for label,rows in [('no_cue',dims.group<0),('partial',(dims.group>=0)&dims.veto),
                ('one_region',(dims.group==0)&~dims.veto),('two_regions',(dims.group==1)&~dims.veto),('brightness',(dims.group==2)&~dims.veto)]:
                changes=move[rows];pred=cur[rows];g=truth[rows]
                d[label]=dict(queries=int(rows.sum()),matched=int(g.sum()),base_tp=int((g&prior[rows]).sum()),
                    recovered=int((changes&pred&g).sum()),lost=int((changes&~pred&g).sum()),
                    extra_fp=int((changes&pred&~g).sum()),removed_fp=int((changes&~pred&~g).sum()))
            evidence=Counter()
            for line in (f/'forecasts.jsonl').read_text().splitlines():
                r=json.loads(line)
                if not r['fresh'] or not r['REAL'][2]:continue
                g=int(truth[r['q'],addr[r['frame'],r['track']]])
                evidence['checked']+=1
                for m in ('REAL','SHAM'):
                    x,w,ok=r[m]
                    mix=r['old']+w*(x-r['old'])
                    for name,y in [('teacher',r['y']),('GT',g)]:
                        evidence[m+'_'+name]+=(r['old']-y)**2-(mix-y)**2
            by_arm[a]=dict(cost=dict(calls=s['calls'],fresh=s['fresh'],wall=s['wall'],fit=s['stats']['adapt_and_emit_sec'],
                swaps=s['switched'],forward=s['forward']),evidence=dict(evidence),outcomes=d,weights=s['weights'])
        result[p+'/'+v]=dict(pair=p,video=v,tasks=tasks,arms=by_arm)
    return result


def run():
    masters={}
    for mode in ('replay','live'):
        path=OUT/(mode+'_before_GT.json')
        masters[mode]=file_sha(path)
        assert all(file_sha(Path(k)/'sealed.json')==h for k,h in read(path)['files'].items())
    by=defaultdict(list)
    for c in cases():by[c['target'],c['evaluated_video']].append(c)
    with ProcessPoolExecutor(8) as ex:
        units={k:v for d in ex.map(measured,by.values()) for k,v in d.items()}
    scopes={}
    for scope in ('full','pilot'):
        arms=('replay',) if scope=='full' else ('replay','live')
        output={}
        for p in sorted({c['pair'] for c in cases()}):
            us=sorted([u for u in units.values() if u['pair']==p and (scope=='full' or (p,u['video']) in PILOT)],key=lambda u:u['video'])
            parent=[u['video'].rsplit('_c',1)[0] if p in ('C3','C4') else u['video'] for u in us]
            ids,idx=np.unique(parent,return_inverse=True)
            w=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,idx]
            metrics={};boot={}
            for key in us[0]['tasks']:
                if '/' in key and key.split('/')[0] not in arms:continue
                ts=[u['tasks'][key] for u in us]
                stats=np.stack([official([t]) for t in ts])
                H=float(hota(stats.sum(0)));v=aggregates(ts);m=full_metrics(ts)
                assert abs(H-v)<1e-10 and abs(H-m['HOTA'])<1e-10
                metrics[key]=dict(**m,per_video=hota(stats).tolist(),vendor_error=abs(H-v))
                if p not in ('C2','C5') and len(ids)>2:boot[key]=hota(np.einsum('nu,uij->nij',w,stats))
            contrasts=[(a+'/COLOR',a+'/'+k) for a in arms for k in ('BASE','FIXED','SHAM','NEW_RANK_OLD_COUNT','OLD_RANK_NEW_COUNT')]
            if scope=='pilot':contrasts+=[('live/COLOR','replay/COLOR'),('live/COLOR','replay/BASE')]
            contrasts+=[(arms[-1]+'/COLOR',k) for k in CONTROLS]
            costs={};evidence={};outcomes={}
            for a in arms:
                cost=Counter();ev=Counter();group=defaultdict(Counter)
                for u in us:
                    z=u['arms'][a]
                    cost.update(z['cost']);ev.update(z['evidence'])
                    for k,o in z['outcomes'].items():group[k].update(o)
                costs[a]=cost;evidence[a]=ev;outcomes[a]=group
            output[p]=dict(videos=[u['video'] for u in us],parents=len(ids),metrics=metrics,cost=costs,evidence=evidence,
                outcomes=outcomes,CIs={a+' minus '+b:np.percentile(boot[a]-boot[b],[2.5,97.5]).tolist() for a,b in contrasts if a in boot})
        scopes[scope]=output
    cost=defaultdict(Counter);measurements={}
    for f in (OUT/'measurements').glob('*/*/sealed.json'):
        s=read(f)
        assert file_sha(f.parent/'measurements.npz')==s['sha']
        cost[f.parent.parent.name].update({k:s[k] for k in ('exposures','frames','observations','track_samples','wall')})
        measurements[str(f)]=file_sha(f)
    atomic_json(OUT/'offline_by_video.json',units)
    atomic_json(DEST,dict(results=scopes,raw_cost=cost,measurements=measurements,root=str(OUT),masters=masters,
        detail_sha=file_sha(OUT/'offline_by_video.json')))


if __name__=='__main__':run()

