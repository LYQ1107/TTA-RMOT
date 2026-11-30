"""Separate GT-free count-matching and post-seal diagnostics for the strict pilot."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.a100.mechanism import PAIRS, generation_guard
from flex_uda.presence.predictions import seal_mask
from scripts.a100_factor_rsi_primary_quality import projection,subset_metadata
from scripts.a800_face_prefix_pilot import CASES, OUT
from scripts.a800_foveated_route1_v6_primary import V6_METHODS, OUT as PRIOR, PUBLIC


def read(path):
    return json.loads(path.read_text())


def seal_projections():
    attempts=generation_guard()
    assert len(read(OUT/'all_sealed.json')['tasks']) == 2*len(CASES)
    tasks=[]
    for pair, video in CASES:
        model,target=PAIRS[pair]
        md=subset_metadata(target,video)
        obs=np.asarray(md['videos'][video]['observations'])
        folder=OUT/pair/video
        scores={name:np.load(folder/name/'scores.npy') for name in ('PREFIX','NATIVE')}
        for rank,count in [('PREFIX','NATIVE'),('NATIVE','PREFIX')]:
            name=f'{rank}_AT_{count}'
            mask=projection(scores[rank],scores[count]>0,obs)
            seal_mask(folder/name,md,mask.ravel(),target=target,model=model,method=name,GT_open_attempts=len(attempts))
            tasks.append(dict(pair=pair,video=video,method=name,folder=str(folder/name)))
    assert not attempts
    atomic_json(OUT/'projections_sealed.json', dict(tasks=tasks,GT_open_attempts=len(attempts)))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    tasks=read(OUT/'projections_sealed.json')['tasks']
    evaluate_many(tasks,max_workers=4)
    results={}
    fixed=read(PRIOR/'fixed4800/pilot_official.json')['HOTA']
    for pair, video in CASES:
        folder=OUT/pair/video
        receipt=read(folder/'complete.json')
        outputs={}
        for name in ('PREFIX','NATIVE','PREFIX_AT_NATIVE','NATIVE_AT_PREFIX'):
            done=read(folder/name/'official_completion.json')
            assert done['status']=='PASS'
            with (folder/name/'results/pedestrian_detailed.csv').open() as f:
                rows=[r for r in csv.DictReader(f) if r['seq']!='COMBINED']
            fp=sum(float(r['HOTA_FP___50']) for r in rows)
            tp=sum(float(r['HOTA_TP___50']) for r in rows)
            fn=sum(float(r['HOTA_FN___50']) for r in rows)
            empty={r['seq'].split('+',1)[1] for r in rows if float(r['HOTA_TP___50'])+float(r['HOTA_FN___50'])==0}
            seal=read(folder/name/'predictions_seal.json')
            outputs[name]=dict(HOTA=done['HOTA_unrounded'], TP50=tp, FP50=fp, FN50=fn, rows=seal['prediction_rows'],
                               empty_rows=sum(e['selected_rows'] for e in seal['episodes'] if e['expression'] in empty))
        answers=[json.loads(line) for line in (folder/'answers.jsonl').read_text().splitlines()]
        full=read(PRIOR/'units'/pair/video/'predictions'/V6_METHODS[3]/'official_completion.json')
        results[pair]=dict(video=video,metrics=outputs, v6_full_video_25=full['HOTA_unrounded'],
                           fixed4800_25={k:v for k,v in fixed[pair+'/'+video].items() if k.endswith('_25')},
                           paid_queries=len({r['query_id'] for r in answers}),paid_tracks=len({r['track_id'] for r in answers}),
                           yes=sum(r['probability']>=.5 for r in answers),
                           first_last_paid_frame=[answers[0]['frame_id'],answers[-1]['frame_id']],receipt=receipt)
    atomic_json(PUBLIC/'face_strict_prefix_pilot1_20261130.json',results)
    print(json.dumps({p:{k:round(m['HOTA'],3) for k,m in r['metrics'].items()} for p,r in results.items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['seal','evaluate'])
    if parser.parse_args().phase=='seal':
        seal_projections()
    else:
        evaluate()
