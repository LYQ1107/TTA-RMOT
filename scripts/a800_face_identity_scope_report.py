"""Post-seal official aggregation, paired visual checks and scope attribution."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np

from scripts.a800_face_conditional_transfer import (KD, CONTROLS, PUBLIC, atomic_json, file_sha, read, cases,subset_metadata)
from scripts.a800_face_identity_scope import OUT,PILOT,sample,source
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_raw_comparisons import full_metrics

ARMS=('ORIGINAL',*PILOT)
DEST=PUBLIC/'face_identity_scope_20261201.json'
REPORT=PUBLIC/'face_identity_scope_report_20261201.md'


def per_video(items):
    c=items[0]
    v,target=c['evaluated_video'],c['target']
    md=subset_metadata(target,v)
    obs,truth=labels(md,target,v)
    addr={tuple(x):i for i,x in enumerate(obs)}
    end=int(obs[:,0].max()+1)
    tids,cols=np.unique(obs[:,1],return_inverse=True)
    tc={int(t):j for j,t in enumerate(tids)}
    out={}
    for c in items:
        p=c['pair']
        arms=ARMS if (p,v) in PILOT_IDS else ('ORIGINAL',)
        ctrl=read(KD/'units'/p/v/'sealed.json')
        ts={tag:next(t for t in ctrl['tasks'] if t['method']==f'FIXED4800_{kind}_MATCH25') for tag,kind in CONTROLS.items()}
        audits={};costs={};scores={}
        for a in arms:
            f=OUT/a/p/v
            s=read(f/'sealed.json')
            assert s['calls']==ctrl['calls']
            ts.update({a+'/'+t['method']:t for t in s['tasks']})
            tick=np.full((len(truth),len(tids)),end)
            cost=Counter(calls=s['calls'],fresh=s['fresh'],wall=s['wall'],adapt=s['stats']['adapt_and_emit_sec'],
                swaps=s['switched'],final_weight_sum=s['final_weight'],**s['cost'])
            rows=[json.loads(l) for l in (f/'forecasts.jsonl').read_text().splitlines()]
            scores[a]=[]
            for r in rows:
                q,tr,t=r['q'],r['track'],r['frame']
                g=int(truth[q,addr[t,tr]])
                y=r['y']
                same=tick[q,tc[tr]]<t
                tick[q,tc[tr]]=min(tick[q,tc[tr]],t)
                d=r['focus']-r['old']
                cost['paid_brier_gt']+=(y-g)**2
                cost['paid_correct']+=int((y>=.5)==g)
                if r['support']>1e-12:
                    cost['supported']+=1
                    cost['supported_earlier_direct']+=int(same)
                    new=r['old']+r['w']*d
                    cost['loss_gain_gt']+=(r['old']-g)**2-(new-g)**2
                    cost['loss_gain_teacher']+=(r['old']-y)**2-(new-y)**2
                scores[a].append((q,tr,t,g,y))
            if a!='ORIGINAL':
                bl=read(f/'batches.json')
                cost['motion']=sum(x['clip']['route']=='DORSAL_EGO_KINEMATIC' for b in bl for x in b['inputs'])
            cm=mask_from_seal(f/'SCOPE',md);bm=mask_from_seal(f/'BASE',md)
            changed=cm!=bm
            personal=obs[:,0]>=tick[:,cols]
            elsewhere=obs[:,0]>=tick.min(axis=0)[cols]
            slices={}
            for name,region in [('same_pair',personal),('other_query_on_id',(~personal)&elsewhere),('uninspected_id',np.broadcast_to(~elsewhere,truth.shape))]:
                z=region&changed
                slices[name]=dict(added_match=int((z&cm&truth).sum()),added_other=int((z&cm&~truth).sum()),
                    dropped_match=int((z&bm&truth).sum()),dropped_other=int((z&bm&~truth).sum()))
            audits[a]=slices
            costs[a]=dict(cost)
        paired={}
        if len(arms)>1:
            aa=scores['MARKED_FIXED'];bb=scores['FOCUS_FIXED'];cc=scores['ORIGINAL']
            assert [x[:4] for x in aa]==[x[:4] for x in bb]==[x[:4] for x in cc]
            for x,y in [('MARKED_FIXED','FOCUS_FIXED'),('ORIGINAL','FOCUS_FIXED')]:
                a1,a2=np.array(scores[x]),np.array(scores[y])
                label=a1[:,3];one=a1[:,4];two=a2[:,4]
                paired[x+' to '+y]=dict(n=len(label),Brier_gain=float(((one-label)**2-(two-label)**2).sum()),
                    fixed=int((((one>=.5)!=label)&((two>=.5)==label)).sum()),
                    damaged=int((((one>=.5)==label)&((two>=.5)!=label)).sum()))
        out[p+'/'+v]=dict(pair=p,video=v,tasks=ts,audits=audits,costs=costs,paired=paired)
    return out


PILOT_IDS={(c['pair'],c['evaluated_video']) for c in sample()}


def collect():
    for mode in ('full','pilot'):
        ledger=read(OUT/(mode+'_before_GT.json'))
        assert all(file_sha(Path(d)/'sealed.json')==sha for d,sha in ledger['files'].items())
    by=defaultdict(list)
    for c in cases():by[c['target'],c['evaluated_video']].append(c)
    with ProcessPoolExecutor(8) as workers:
        units={k:v for group in workers.map(per_video,by.values()) for k,v in group.items()}
    all_results={}
    for scope in ('pilot','full'):
        output={}
        arms=ARMS if scope=='pilot' else ('ORIGINAL',)
        for p in sorted({u['pair'] for u in units.values()}):
            us=sorted([u for u in units.values() if u['pair']==p and (scope=='full' or (p,u['video']) in PILOT_IDS)],key=lambda u:u['video'])
            parent=[u['video'].rsplit('_c',1)[0] if p in ('C3','C4') else u['video'] for u in us]
            ids,idx=np.unique(parent,return_inverse=True)
            boot={}
            weights=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,idx]
            ms={}
            for k in us[0]['tasks']:
                if '/' in k and k.split('/')[0] not in arms:continue
                ts=[u['tasks'][k] for u in us]
                stats=np.stack([official([t]) for t in ts])
                h=float(hota(stats.sum(0)));vendor=aggregates(ts)
                m=full_metrics(ts)
                assert abs(vendor-h)<1e-10 and abs(m['HOTA']-h)<1e-10
                ms[k]=dict(**m,vendor_error=abs(vendor-h),per_video=hota(stats).tolist())
                if p not in ('C2','C5') and len(ids)>2:boot[k]=hota(np.einsum('nu,uij->nij',weights,stats))
            cs={};audit={};paired={}
            for a in arms:
                cost=Counter()
                au=defaultdict(Counter)
                for u in us:
                    cost.update(u['costs'][a])
                    for group,dd in u['audits'][a].items():au[group].update(dd)
                cs[a]=dict(cost);audit[a]=au
            for u in us:
                for k,dd in u['paired'].items():paired.setdefault(k,Counter()).update(dd)
            contrasts=[(a+'/SCOPE',a+'/BASE') for a in arms]
            if scope=='pilot':
                contrasts+=[('FOCUS_FIXED/BASE','MARKED_FIXED/BASE'),('FOCUS_LIVE/SCOPE','FOCUS_FIXED/SCOPE'),
                    ('FOCUS_LIVE/SCOPE','ORIGINAL/BASE')]+[('FOCUS_LIVE/SCOPE',k) for k in CONTROLS]
            cis={a+' minus '+b:np.percentile(boot[a]-boot[b],[2.5,97.5]).tolist() for a,b in contrasts if a in boot}
            output[p]=dict(videos=[u['video'] for u in us],parent_videos=len(ids),metrics=ms,costs=cs,audit=audit,
                paired_visual=paired if scope=='pilot' else {},CIs=cis)
        all_results[scope]=output
    atomic_json(OUT/'offline_by_video.json',units)
    atomic_json(DEST,dict(results=all_results,root=str(OUT),detailed_sha=file_sha(OUT/'offline_by_video.json'),
          full_seal=file_sha(OUT/'full_before_GT.json'),pilot_seal=file_sha(OUT/'pilot_before_GT.json')))


if __name__=='__main__':
    collect()

