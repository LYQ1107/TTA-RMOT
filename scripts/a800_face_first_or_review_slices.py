"""Post-seal analysis of first target nominations and expression families."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re

import numpy as np

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts.a800_face_first_or_review import MODES, NAME, OUT, PAIRS, PUBLIC, live, bank
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal


def labels(text):
    role=re.compile(r'\b(?:liberos?|goalkeepers?|keepers?|referees?|setters?|spikers?|defenders?)\b')
    for x,q in zip(text,parse_v4_query_semantics(text),strict=True):
        yield ['all']+[k for k,v in (
            ('vehicle',q['ent']>0),('pedestrian',q['ent']<0),
            ('side',q['side'] or q['hdir']),('motion',q['mot']),
            ('sports_role',role.search(x.lower())),('appearance',q['all_cols'] or q['bri']),
        ) if v]


def measure(item):
    unit,h,queries=item
    path=Path(unit)
    d,v=path.parts[-2:]
    t=PAIRS[d][1]
    assert live.sha(path/'sealed.json')==h
    record=bank.read(path/'sealed.json')
    assert not record['GT_open_attempts'] and live.sha(path/'choices.json')==record['choices']
    meta=live.subset_metadata(t,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    expressions=bank.read(Path(queries))['queries']
    assert [x['query_id'] for x in expressions]==[x['expression_id'] for x in meta['episodes']]
    tags=list(labels([x['query_text'] for x in expressions]))
    gold=truth(meta,t,v)
    parent=mask_from_seal(Path(record['parent']['folder']),meta)
    rows={(f,tr):i for i,(f,tr) in enumerate(obs)}
    histories=[]
    for i,m in enumerate(parent):
        first=obs[m,0].min() if m.any() else np.inf
        histories.append(first)
    counts=defaultdict(Counter)
    choices=bank.read(path/'choices.json')
    for mode in MODES:
        for a in choices[mode]:
            q,tr=a['action']['q'],a['action']['track']
            f=a['frame']
            i=rows[f,tr]
            target=bool(gold[q,i])
            selected=bool(parent[q,i])
            types=tags[q]+[('first_so_far' if f<histories[q] else 'previously_nonempty')]
            for group in types:
                c=counts[mode,group]
                c.update(questions=1,change_needed=int(selected!=target),gt_yes=int(target),teacher_edit=int(a['edit']),
                         correct_edit=int(a['edit'] and selected!=target),wrong_edit=int(a['edit'] and selected==target),
                         first_questions=int(a['role']=='FIRST'))
    return d,counts


def main():
    p=OUT/'before_GT.json'
    s=bank.read(p)
    assert not s['GT_open_attempts'] and bank.read(OUT/'official.json')['seal']==live.sha(p)
    plan=OUT/'plan.json'
    measured=OUT/'measured_before_GT.json'
    assert live.sha(measured)==s['observations'] and live.sha(plan)==bank.read(measured)['plan']
    data=[]
    for row in bank.read(plan)['units']:
        c=row['case']
        root=str(OUT/'units'/c['pair']/c['evaluated_video'])
        q=c['temporal_queries']
        assert live.sha(q)==c['temporal_queries_sha256']
        data.append((root,s['units'][root],q))
    groups=defaultdict(Counter)
    with ProcessPoolExecutor(8) as pool:
        for d,local in pool.map(measure,data):
            for (m,a),c in local.items():
                groups[d+'/'+m+'/'+a].update(c)
    bank.atomic_json(PUBLIC/(NAME+'_slices.json'),dict(groups=dict(sorted(groups.items())),evaluation_only=True,
                        source=live.sha(p)))


if __name__=='__main__':
    main()
