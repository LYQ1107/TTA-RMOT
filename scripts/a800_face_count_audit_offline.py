"""Post-seal count accuracy and the difference between teacher agreement and GT on audits."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import metadata
from flex_uda.presence.predictions import verify_predictions
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
from scripts.a800_face_audited_counts import OUT, PUBLIC, VIDEO, PAIRS, RAW, read


def run():
    master=OUT/'all_sealed_before_GT.json'
    records=read(master)
    results={}
    for pair,(_,target) in PAIRS.items():
        video=VIDEO[target]
        p=OUT/pair/video
        assert file_sha(p/'sealed.json')==records['units'][pair]
        unit=read(p/'sealed.json')
        assert unit['audit_sha']==file_sha(p/'audit.json')
        audits=defaultdict(list)
        for row in read(p/'audit.json'):
            audits[row['query'],row['frame']].append(row)
        tasks=unit['tasks']+[t for t in read(RAW/pair/video/'sealed.json')['tasks'] if t['method']=='DIRECT']
        seals={t['method']:verify_predictions(Path(t['folder']))['episodes'] for t in tasks}
        meta=metadata(target)
        bank=meta['videos'][video]
        eps=[ep for ep in meta['episodes'] if ep['video_id']==video]
        obs=np.asarray(bank['observations'])
        boxes=np.array([row.split(',')[2:6] for row in bank['lines']],dtype=float)
        boxes[:,2:]+=boxes[:,:2]
        official_frame=np.array([int(float(row.split(',')[0])) for row in bank['lines']])
        frames={int(f):np.flatnonzero(obs[:,0]==f) for f in np.unique(obs[:,0])}
        by_official=set(official_frame)
        used=0
        sums=defaultdict(Counter)
        quality=Counter()
        for qi,ep in enumerate(eps):
            gt=load_eval_gt(gt_root(target),video,ep['expression_id'])
            domain=by_official|set(gt)
            for name,rows in seals.items():
                r=rows[qi]
                assert r['expression']==ep['expression_id']
                counts=Counter(int(float(l.split(',',1)[0])) for l in Path(r['prediction_path']).read_text().splitlines())
                assert set(counts)<=domain
                sums[name].update(dict(error=sum(abs(counts[f]-len(gt.get(f,[]))) for f in domain),
                                      frames=len(domain),predicted=sum(counts.values()),
                                      truth=sum(map(len,gt.values())),empty_query_rows=0 if gt else sum(counts.values())))
            for frame,idx in frames.items():
                probes=audits.get((qi,frame))
                if not probes:
                    continue
                assert len(set(official_frame[idx]))==1
                truth=gt.get(official_frame[idx[0]],[])
                matches=matched_pairs(overlaps(boxes[idx],[b for _,b in truth]),list(range(len(idx))))
                yes=set(obs[idx[list(matches)],1])
                for probe in probes:
                    assert probe['track'] in obs[idx,1]
                    y=int(probe['track'] in yes)
                    for key in ['teacher','direct','corrected']:
                        quality[key+'_gt_brier']+=(probe[key]-y)**2
                    quality['gt_positive']+=y
                    quality['teacher_soft_sum']+=probe['teacher']
                    used+=1
        assert used==unit['audit_calls']
        results[pair]=dict(counts={method:dict(v,mae=v['error']/v['frames']) for method,v in sums.items()},
            audit=dict(quality,n=used,**{k+'_mean':val/used for k,val in quality.items()}))
    atomic_json(PUBLIC/'face_audited_counts_offline_20261201.json',dict(results=results,master_sha=file_sha(master)))


if __name__=='__main__':
    run()
