"""Paired factorial acquisition of query-focused evidence from the frozen teacher."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image

from flex_uda.active.foveal_foil import CONTEXT, PANEL_HINT, contract, current_detail, foil, motion_detail, panel, score
from scripts import a800_face_layer_arbitration as depth

live,bank=depth.live,depth.bank
NAME='face_foil_foveation_20261202'
OUT=live.OUT.parent/NAME
MODES=('FINAL','FOCUS_YN','BASE_FOIL','FOCUS_FOIL','WRONG_FOIL')
PER_DIRECTION=48


def proposals(c,pin,excluded):
    d,t,v=(c[k] for k in ('pair','target','evaluated_video'))
    md=live.subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'])
    index=depth.frame_index(obs)
    native=depth.native_scores(d,v,md)
    stmt=Path(c['temporal_queries'])
    assert live.sha(stmt)==c['temporal_queries_sha256']
    query=bank.read(stmt)['queries']
    by_expr={x['query_id']:i for i,x in enumerate(query)}
    assert list(by_expr)==[x['expression_id'] for x in md['episodes']]
    options={i:foil(x['query_text']) for i,x in enumerate(query)}
    old=Path(pin['journal'])
    parent=Path(pin['parent']['folder'])
    assert live.sha(old)==pin['journal_sha'] and live.sha(parent/'predictions_seal.json')==pin['parent_sha']
    roster=depth.mask_from_seal(parent,md)
    past=defaultdict(list)
    for t0,i in obs:
        past[i].append(t0)
    batches=defaultdict(list)
    for r in bank.read(old):
        assert max(r['causal_frames'])<=r['frame_id']
        batches[r['frame_id']].append((by_expr[r['query_id']],r['track_id']))
    seen=defaultdict(set)
    rows=[]
    for frame,batch in sorted(batches.items()):
        for q,i in batch:
            seen[q].add(i)
        if frame in excluded:
            continue
        current={int(obs[i,1]):int(i) for i in index[frame]}
        prev={int(obs[i,1]):int(i) for i in index.get(frame-1,[])}
        for q,anchor in dict(batch).items():
            o=options[q]
            if o is None:
                continue
            family,opponent,word=o
            def earlier(track):
                t1=bisect_right(past[track],frame-2)-1
                return int(past[track][t1]) if t1>=0 and frame-past[track][t1]<=6 else None
            precedents={track:earlier(track) for track in current} if family=='motion' else {}
            available=[track for track in current if family!='motion' or precedents[track] is not None]
            def accepted(track):
                return track in prev and bool(roster[q,prev[track]])
            chosen=[tr for tr in available if accepted(tr)]
            a=min(chosen,key=lambda tr:(-native[q,current[tr]],tr)) if chosen else anchor
            if a not in available:
                continue
            fresh=[tr for tr in available if tr!=a and tr not in seen[q]]
            if not fresh:
                continue
            b=min(fresh,key=lambda tr:(accepted(tr)==accepted(a),
                 abs(float(native[q,current[tr]]-native[q,current[a]])),tr))
            rows.append(dict(frame=frame,tracks=[a,b],columns=[current[a],current[b]],q=q,
               query_id=query[q]['query_id'],text=query[q]['query_text'],opponent=opponent,
               family=family,attribute=word,contrast=accepted(a)!=accepted(b),
               earlier=[precedents[tr] for tr in (a,b)] if precedents else [],
               orientation=int(live.hash_order((d,v,q,frame))[:8],16)%2==0))
    return rows


def plan():
    opened=bank.generation_guard()
    exclusions=defaultdict(set)
    older = depth.OUT/'plan.json'
    review = live.OUT/'plan.json'
    color = bank.OUT/'plan.json'
    for p in (older,review):
        assert live.sha(p)==bank.read(p.with_name('before_GT.json'))['plan']
    assert live.sha(color)==bank.read(color.with_name('before_GT.json'))['files'][str(color)]
    for x in bank.read(older)['groups']:
        c=x['case']
        exclusions[c['target'],c['evaluated_video']].update(r['frame'] for r in x['rows'])
    for x in bank.read(review)['units']:
        c=x['case']
        exclusions[c['target'],c['evaluated_video']].update(x['times'])
    for x in bank.read(color)['frames']:
        exclusions[x['target'],x['video']].add(x['t'])
    margins=bank.read(depth.ROSTER/'sealed.json')['sources']
    assert all(live.sha(x['path'])==x['sha'] for x in margins.values())
    receipts,clock=depth.pins()
    by=defaultdict(dict)
    for c in live.cohort('full'):
        d,t,v=(c[k] for k in ('pair','target','evaluated_video'))
        pin=receipts[d,v]
        rows=proposals(c,pin,exclusions[t,v])
        if rows:
            by[d][v]=dict(case=c,pin=pin,rows=rows)
    summary,units={},[]
    for d,available in sorted(by.items()):
        t=bank.PAIRS[d][1]
        videos=sorted(available)
        if t=='SportsMOT':
            recordings={}
            def quality(v):
                a=available[v]['rows']
                return -len({r['family'] for r in a}),-min(12,sum(r['contrast'] for r in a)),live.hash_order(v)
            for v in sorted(videos,key=quality):
                recordings.setdefault(live.recording(v),v)
            videos=sorted(recordings.values())
        kept=defaultdict(list)
        consumed=defaultdict(set)
        n=PER_DIRECTION
        families=Counter()
        while n:
            begin=n
            for v in videos:
                options=[r for r in available[v]['rows'] if r['frame'] not in consumed[v]]
                if not options:
                    continue
                row=min(options,key=lambda r:(families[r['family']],not r['contrast'],r['frame'],r['q']))
                kept[v].append(row)
                consumed[v].add(row['frame'])
                families[row['family']]+=1
                n-=1
                if not n:
                    break
            if n==begin:
                print(d,len(videos),families,flush=True)
                raise ValueError('could not fill preregistered direction '+d)
        if t=='KITTI-V2':
            assert len(kept)==4
        summary[d]=dict(videos=len(kept),families=families,
            contrast_pairs=sum(r['contrast'] for rows in kept.values() for r in rows))
        for v,rows in kept.items():
            units.append(dict(available[v],rows=sorted(rows,key=lambda r:r['frame'])))
    assert set(summary)==set(bank.PAIRS) and not opened
    OUT.mkdir(exist_ok=True,parents=True)
    bank.atomic_json(OUT/'plan.json',dict(units=units,summary=summary,clock=clock,GT_open_attempts=0,
                     margins=margins,exclusions={str(p):live.sha(p) for p in (older,review,color)}))
    print(summary,flush=True)


class AnswerChoices:
    def __init__(self,backend):
        tok=backend.processor.tokenizer
        vocab=[tok(r,add_special_tokens=False)['input_ids'] for r in 'ABCDE']
        assert all(len(x)==1 for x in vocab) and len(set(x[0] for x in vocab))==5
        self.ids=[x[0] for x in vocab]
        self.rows=None
        self.hook=backend.model.register_forward_hook(self.capture)

    def capture(self,_model,_inputs,output):
        self.rows=output.logits[:,-1,self.ids].float().detach().cpu().tolist()

    def close(self):
        self.hook.remove()


def prompts(row,trail,focused,binary):
    active='plain' if not focused else ('motion' if row['family']=='motion' else 'appearance')
    context=CONTEXT.format(panel=PANEL_HINT[active],
        trail='The cyan line shows earlier positions of that track. ' if trail else '')
    q,alt=(json.dumps(row[x],ensure_ascii=False) for x in ('text','opponent'))
    if binary:
        return context+f'Does the target match {q}? Answer Yes or No.'
    a,b=(q,alt) if row['orientation'] else (alt,q)
    return context+(f'Compare the target with statement 1 {a} and statement 2 {b}. '
       'A: only statement 1 applies. B: only statement 2 applies. C: both apply. '
       'D: neither applies. E: cannot tell from the images. Return exactly one letter.')


def render(backend,unit):
    c=unit['case']
    t,v=c['target'],c['evaluated_video']
    data=live.subset_metadata(t,v)['videos'][v]
    by_track=defaultdict(list)
    lookup={}
    for (f,tr),line in zip(data['observations'],data['lines'],strict=True):
        box=live.xyxy([float(x) for x in line.split(',')[2:6]])
        ob=SimpleNamespace(frame_id=int(f),bbox_xyxy=box)
        by_track[tr].append(ob)
        lookup[f,tr]=ob
    frames={tr:[x.frame_id for x in seq] for tr,seq in by_track.items()}
    ext='.jpg' if t=='SportsMOT' else '.png'
    images=Path(data['image_root'])

    def image(frame):
        path=images/f'{int(frame):06d}{ext}'
        with Image.open(path) as f:
            return f.convert('RGB'),live.sha(path)

    for row in unit['rows']:
        start=perf_counter()
        f=row['frame']
        rgb,digest=image(f)
        rendered=defaultdict(list)
        sources=[]
        for k,tr in enumerate(row['tracks']):
            previous=bisect_right(frames[tr],f)
            causal=[o for o in by_track[tr][max(0,previous-5):previous] if o.frame_id>=f-6]
            assert causal[-1].frame_id==f and max(o.frame_id for o in causal)<=f
            ob=lookup[f,tr]
            peripheral,trail=live._draw_peripheral_frame(rgb,ob,causal,max_side=448,draw_trail=True)
            standard=live._draw_foveal_crop(rgb,ob,backend.upstream)
            if row['family']=='motion':
                old=row['earlier'][k]
                assert 2<=f-old<=6
                earlier,earlier_sha=image(old)
                oldbox=lookup[old,tr].bbox_xyxy
                views=[motion_detail(rgb,earlier,ob.bbox_xyxy,oldbox,w) for w in (False,True)]
            else:
                old=earlier_sha=None
                views=[current_detail(rgb,ob.bbox_xyxy,row['family'],row['attribute'],w) for w in (False,True)]
            focused,wrong=[panel(standard,x) for x in views]
            assert standard.size==focused.size==wrong.size==(320,320)
            for m,second in zip(MODES,(standard,focused,standard,focused,wrong),strict=True):
                person=[peripheral,second]
                word=prompts(row,trail,m not in ('FINAL','BASE_FOIL'),m in ('FINAL','FOCUS_YN'))
                rendered[m].append((person,word,[live.sha256(x.tobytes()).hexdigest() for x in person]))
            sources.append(dict(earlier=old,earlier_sha=earlier_sha,trail=[x.frame_id for x in causal]))
        yield dict(row,direction=c['pair'],target=t,video=v,image=digest,sources=sources,
                   render_seconds=perf_counter()-start),rendered


def worker(slot):
    import torch
    bank.configure_worker()
    opened=bank.generation_guard()
    start=perf_counter()
    p=OUT/'plan.json'
    alloc=bank.read(OUT/'allocation.json')
    assert alloc['plan']==live.sha(p)
    plan=bank.read(p)
    teacher=bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    assert backend.weight_sha==bank.EXPECTED_WEIGHT_SHA
    chooser=AnswerChoices(backend)
    batch,raw=[],[]
    staged=0
    prior_check=0

    def fire():
        nonlocal staged,prior_check
        staged+=1
        shift=staged%len(MODES)
        order=MODES[shift:]+MODES[:shift]
        gathered=[{} for _ in batch]
        for m in order:
            x=[r for _,entries in batch for r in entries[m]]
            info=backend.forward([a[0] for a in x],[a[1] for a in x])
            assert len(info)==len(chooser.rows)
            for j,item in enumerate(gathered):
                packed=[]
                for k in (2*j,2*j+1):
                    choice=chooser.rows[k]
                    row=batch[j][0]
                    a=dict(info[k],render_hash=x[k][2],command=x[k][1])
                    if m in ('FINAL','FOCUS_YN'):
                        a['probability']=a['yes_probability_fp32']
                    else:
                        a['probability'],a['choice_probs']=score(choice,row['orientation'])
                        a['choice_logits']=choice
                    packed.append(a)
                item[m]=packed
            if staged==1 and m=='FINAL':
                # The same hook-free batch verifies the original binary result.
                chooser.close()
                reference=backend.forward([a[0] for a in x],[a[1] for a in x])
                keys=('yes_logit','no_logit','visual_tokens','input_tokens')
                assert [[r[k] for k in keys] for r in info]==[[r[k] for k in keys] for r in reference]
                chooser.hook=backend.model.register_forward_hook(chooser.capture)
                prior_check=len(reference)
        for (r,_),a in zip(batch,gathered,strict=True):
            assert len({tuple(q['visual_tokens'] for q in v) for v in a.values()})==1
            raw.append(dict(r,measurements=a,batch_pairs=len(batch)))
        batch.clear()

    for i in alloc['shards'][slot]:
        for extended in render(backend,plan['units'][i]):
            batch.append(extended)
            if len(batch)==2:
                fire()
    if batch:
        fire()
    chooser.close()
    frozen=backend.seal_frozen()
    teacher.close()
    assert not opened and raw and frozen['forward_batches']==staged*len(MODES)+1
    bank.atomic_json(OUT/f'worker_{slot}.json',dict(rows=raw,plan=alloc['plan'],weight=frozen,
        GT_open_attempts=0,peak=torch.cuda.max_memory_allocated(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        baseline_parity_requests=prior_check,option_ids=chooser.ids,seconds=perf_counter()-start))
    print(slot,len(raw),flush=True)


def launch():
    start=perf_counter()
    opened=bank.generation_guard()
    plan_path=OUT/'plan.json'
    plan=bank.read(plan_path)
    p=OUT/'allocation.json'
    cards,snapshot=bank.admit()
    if not p.exists():
        assert cards
        shards=[[] for _ in cards]
        load=[0]*len(shards)
        for i,v in sorted(enumerate(plan['units']),key=lambda y:-len(y[1]['rows'])):
            j=min(range(len(shards)),key=lambda x:(load[x],x))
            shards[j].append(i)
            load[j]+=len(v['rows'])
        bank.atomic_json(p,dict(shards=shards,initial_cards=cards,snapshot=snapshot,plan=live.sha(plan_path)))
    a=bank.read(p)
    assert a['plan']==live.sha(plan_path)
    todo=[i for i in range(len(a['shards'])) if not (OUT/f'worker_{i}.json').exists()]
    assert len(cards)>=len(todo)
    def go(task):
        slot,gpu=task
        with (OUT/f'worker_{slot}.log').open('a') as handle:
            cmd=[sys.executable,'-m','scripts.a800_face_foil_foveation','worker',str(slot)]
            subprocess.run(cmd,stdout=handle,stderr=subprocess.STDOUT,check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(go,zip(todo,cards)))
    files=[OUT/f'worker_{i}.json' for i in range(len(a['shards']))]
    expected={(u['case']['pair'],u['case']['evaluated_video'],r['frame'],r['q']) for u in plan['units'] for r in u['rows']}
    actual=set()
    total=check=0
    for f in files:
        v=bank.read(f)
        assert v['plan']==a['plan'] and not v['GT_open_attempts'] and v['weight']['frozen_parameters_unchanged']
        assert v['weight']['final_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
        total+=len(v['rows'])
        check+=v['baseline_parity_requests']
        for r in v['rows']:
            assert max(s['earlier'] or 0 for s in r['sources'])<=r['frame']
            actual.add((r['direction'],r['video'],r['frame'],r['q']))
    assert len(expected)==len(actual)==total==6*PER_DIRECTION and expected==actual and not opened
    bank.atomic_json(OUT/'before_GT.json',dict(plan=a['plan'],GT_open_attempts=0,pairs=total,requests_per_arm=total*2,
                     check_requests=check,files={str(f):live.sha(f) for f in files},wall=perf_counter()-start))
    print(total,'pair outputs sealed',flush=True)


def evaluate():
    from scipy.special import logit
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_predicate_ceiling import predicate

    source=OUT/'before_GT.json'
    sealed=bank.read(source)
    p=OUT/'plan.json'
    assert not sealed['GT_open_attempts'] and live.sha(p)==sealed['plan']
    plan=bank.read(p)
    lookup={(u['case']['pair'],u['case']['evaluated_video']):u for u in plan['units']}
    by=defaultdict(list)
    workers=[]
    for filename,h in sealed['files'].items():
        path=Path(filename)
        assert live.sha(path)==h
        packet=bank.read(path)
        workers.append({k:v for k,v in packet.items() if k!='rows'})
        for row in packet['rows']:
            by[row['direction'],row['video']].append(row)
    data=defaultdict(list)
    cls=defaultdict(lambda:defaultdict(Counter))
    costs=defaultdict(Counter)
    cache={}
    count_tables={}
    diagnostics=defaultdict(Counter)
    for (direction,v),rows in by.items():
        pin=lookup[direction,v]['pin']
        _,t=bank.PAIRS[direction]
        md=live.subset_metadata(t,v)
        path=Path(pin['parent']['folder'])
        assert live.sha(path/'predictions_seal.json')==pin['parent_sha']
        base=depth.mask_from_seal(path,md)
        if (t,v) not in cache:
            cache[t,v]=truth(md,t,v)
        y=cache[t,v]
        for row in rows:
            q,i=row['q'],row['columns']
            assert row['query_id']==md['episodes'][q]['expression_id']
            label=y[q,i]
            scores={}
            for m,r in row['measurements'].items():
                if m in ('FINAL','FOCUS_YN'):
                    logit_value=np.asarray([x['yes_logit']-x['no_logit'] for x in r])
                else:
                    p=np.clip([x['probability'] for x in r],1e-12,1-1e-12)
                    logit_value=logit(p)
                    cls[direction][m].update(unknown_mass=sum(x['choice_probs'][4] for x in r),
                        off_code=sum(x['top_token_id'] not in workers[0]['option_ids'] for x in r))
                scores[m]=logit_value.tolist()
                state=logit_value>0.
                cls[direction][m].update(tp=int((state&label).sum()),fp=int((state&~label).sum()),
                    pos=int(label.sum()),neg=int((~label).sum()))
                costs[m].update(samples=2,images=sum(x['images'] for x in r),
                    image_tokens=sum(x['visual_tokens'] for x in r),
                    text_tokens=sum(x['language_tokens'] for x in r),
                    forward_seconds=r[0]['batch_forward_seconds']/row['batch_pairs'])
            tags=[row['family'],predicate(row['text'])]
            if row['family']=='motion':
                diagnostics[direction]['motion_pairs']+=1
            diagnostics[direction].update(render_seconds=row['render_seconds'],partner_true=int(label[1]),
                parent_mixed=int(base[q,i].sum()==1))
            data[direction].append(dict(truth=label.tolist(),count=int(base[q,i].sum()),v=v,
                     subgroups=tags,scores=scores))
    clusters={}
    strata={}
    for d,rows in data.items():
        count_tables[d]=depth.metrics(rows)
        groups=defaultdict(list)
        breakdown=defaultdict(list)
        for r in rows:
            v=live.recording(r['v']) if bank.PAIRS[d][1]=='SportsMOT' else r['v']
            groups[v].append(r)
            for name in set(r['subgroups']):
                breakdown[name].append(r)
        clusters[d]={v:depth.metrics(rows) for v,rows in groups.items()}
        strata[d]={v:depth.metrics(rows) for v,rows in breakdown.items()}
    by_d,macro=depth.ci_table(clusters,MODES)
    _,by_render=depth.ci_table(clusters,('BASE_FOIL','FOCUS_FOIL'))
    _,by_control=depth.ci_table(clusters,('WRONG_FOIL','FOCUS_FOIL'))
    _,by_words=depth.ci_table(clusters,('FOCUS_YN','FOCUS_FOIL'))
    primary=macro['FOCUS_FOIL']
    shape=by_render['FOCUS_FOIL']
    correct_area=by_control['FOCUS_FOIL']
    positive=sum((e['FOCUS_FOIL']['rank_delta'] or 0)>0 for e in by_d.values())
    sums={m:sum((r[m] for r in cls.values()),Counter()) for m in MODES}
    recall=(sums['FOCUS_FOIL']['tp']-sums['FINAL']['tp'])/max(1,sums['FINAL']['pos'])
    retain=all((cls[d]['FOCUS_FOIL']['tp']-cls[d]['FINAL']['tp'])/max(1,cls[d]['FINAL']['pos'])>=-.05
             and cls[d]['FINAL']['pos']>0 for d in ('C2','C5'))
    promote=(primary['rank_delta'] is not None and primary['rank_delta']>=.03 and primary['rank_ci'] and
        primary['rank_ci'][0]>0 and positive>=4 and min(shape['rank_delta'],correct_area['rank_delta'])>0 and
        recall>=-.02 and retain)
    assert len({c['image_tokens'] for c in costs.values()})==1
    bank.atomic_json(bank.PUBLIC/f'{NAME}.json',dict(metrics=count_tables,subgroups=strata,directions=by_d,
        macro=macro,observations_vs_alternative=shape,correct_vs_wrong_area=correct_area,
        words_vs_binary=by_words['FOCUS_FOIL'],classification=cls,diagnostics=diagnostics,promote=bool(promote),
        positive=positive,costs=costs,workers=workers,summary=plan['summary'],scope=sealed['pairs'],
        GT_open_attempts=0,wall=sealed['wall'],check_requests=sealed['check_requests'],seal=live.sha(source)))
    print(dict(macro=macro,positive=positive,pooled_recall_delta=recall,promote=bool(promote)),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','plan','worker','launch','evaluate'))
    p.add_argument('slot',nargs='?',type=int)
    a=p.parse_args()
    if a.phase=='worker':
        worker(a.slot)
    else:
        globals()[a.phase]()
