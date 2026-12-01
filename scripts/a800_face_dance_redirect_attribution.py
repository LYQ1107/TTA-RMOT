"""Separate missing eligible matches from failed selection under the live Dance exchange."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_dance_presence_redirect import AUDIT, NAME as SOURCE, OUT, case_data, reallocations
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_track_allocation import atomic_json, file_sha, read

NAME='face_dance_redirect_attribution_20261202'


def grouped(rows):
    by=defaultdict(list)
    for obj in rows:
        by[obj['frame_id']].append(obj)
    return by


def unit(case, arm, folder, old, obs, ids, y, reference):
    actual=grouped(read(folder/'actions.json'))
    choices={a['frame']:a for a in read(folder/'choices.json')}
    initial=grouped(old)
    n=Counter()
    parties={q:i for i,q in enumerate(ids)}
    physical=set()
    latest=defaultdict(dict)
    frames=defaultdict(list)
    for f,tr in obs:
        frames[int(f)].append(int(tr))
    loc={tuple(x):j for j,x in enumerate(obs)}
    assert actual.keys()==initial.keys()==reference.keys()
    for f,batch in actual.items():
        baseline=initial[f]
        a=choices.get(f)
        if a and a['family']=='allocation':
            tr=np.asarray(frames[f])
            track_positions={t:j for j,t in enumerate(tr)}
            q=[parties[z['query_id']] for z in baseline]
            k=[track_positions[z['track_id']] for z in baseline]
            chance,options=reallocations(q,k,tr,{row for row,v in latest.items() if any(p>.5 for p in v.values())},
                                          physical,len(ids))
            assert chance==a['slot'] and len(options)==a['options']
            marked={(r,int(tr[b])):bool(y[r,loc[f,tr[b]]]) for r,b in options}
            copied=reference[f][chance]
            donor=(a['old_q'],a['old_track'])
            got=(a['q'],a['track'])
            assert donor == (parties[copied['query_id']],copied['track_id'])
            assert arm=='CLOCK' or got in marked
            donor_gt=bool(y[donor[0],loc[f,donor[1]]])
            found=bool(y[got[0],loc[f,got[1]]])
            count=sum(marked.values())
            n.update(slots=1,donor_match=donor_gt,donor_loss=donor_gt and not found,
                     original_teacher_good=donor_gt and copied['probability']>.5,
                     donor_already_positive=latest[donor[0]].get(donor[1],0)>.5,
                     valid_options=len(options),options_with_gt=count,slots_with_gt=count>0,
                     opportunities_to_gain=not donor_gt and count>0,chosen_match=found,
                     missed_available=count>0 and not found,empty_choices=count==0,
                     target_slot_at_t0=f<=int(obs[:,0].min())+19,
                     change_in_matches=int(found)-int(donor_gt))
        for j,r in enumerate(batch):
            q,tr=parties[r['query_id']],r['track_id']
            physical.add((q,tr))
            if a and a['family'] in AUDIT and a['slot']==j:
                continue
            latest[q][tr]=r['probability']
    return n


def run():
    p=OUT/'before_GT.json'
    master=read(p)
    assert master['n']==200 and not master['gt']
    assert read(OUT/'official.json')['seal']==file_sha(p)
    current=PUBLIC/(SOURCE+'.json')
    assert read(current)['seal']==file_sha(p)
    cases=read(OUT/'registered.json')['cases']
    by=defaultdict(Counter)
    for c in cases:
        d,v=c['pair'],c['evaluated_video']
        md,obs,ids,old,_,_=case_data(c)
        y=truth(md,'Dance',v)
        reference=grouped(read(OUT/'CLOCK'/d/v/'actions.json'))
        for m in ('CLOCK','UNIFORM','COVER','FEEDBACK'):
            folder=OUT/m/d/v
            assert file_sha(folder/'sealed.json')==master['units'][str(folder)]
            for f in ('actions.json','choices.json'):
                assert read(folder/'sealed.json')['files'][f]==file_sha(folder/f)
            by[d,m].update(unit(c,m,folder,old,obs,ids,y,reference))
    keys=('slots','slots_with_gt','options_with_gt','valid_options','donor_match','donor_already_positive',
          'original_teacher_good','opportunities_to_gain','chosen_match','missed_available','donor_loss',
          'change_in_matches','target_slot_at_t0')
    rows=[[d,m,*[c[k] for k in keys]] for (d,m),c in sorted(by.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(fields=keys,rows=rows,source=file_sha(p)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# Dance 换问可达性与原槽损失',
        '从已封存、已评测的实际新对话按时间重放其逐候选可选集合。标签只在此离线诊断使用。'
        '原槽真匹配与原老师的正确 Yes 来自同一个真实 CLOCK 的同帧位置。'
        '实际新地址和任何方案可能给出的老师回答是不同问题，GT 容量也不能直接视为 HOTA。',
        table(['方向','策略','可分配帧','备选中有匹配的帧','匹配备选数','全部备选数','原槽真匹配',
               '原身份此前获肯定','原槽真匹配且答是','原错而有真备选','实际问到匹配',
               '有真备选但未问到','原匹配换成不匹配','匹配净变动','首秒可分配'],rows),
        '此前状态完全随各臂的真实回答变化。不能把不同臂的可分配帧直接逐项相减。'
        '有真备选的帧给出冻结候选和已买时钟下的可达性。',
        '[真实实验](face_dance_presence_redirect_20261202.md)',
    ))+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    run()
