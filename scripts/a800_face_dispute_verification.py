"""Seal disputed identities first, then meter real archived full-query observations."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from scripts.a800_face_relational_template_report import (ROOT as TEMPLATE, WORD, PUBLIC, NAMES, PAIRS,
    frame_index, read, file_sha, atomic_json, generation_guard)
from scripts.a800_face_transfer_dense_probe import runtime

ROOT=TEMPLATE.parent/'face_dispute_verification_20261201'
VIEWS=('CROP','FRAME_BOX','CLIP')
SCOPES=('ALL','ONE')
BASES=('MEAN','PARENT')
POLICIES=('KEEP','ALWAYS',*[view+'_'+rule for view in VIEWS for rule in ('PAIR','ENTER','EXIT')],
          'AUDIT_FRAME','AUDIT_CLIP','AUDIT_CYCLE','AUDIT_RSI')


def proposals():
    guard=generation_guard()
    src=read(TEMPLATE/'count_seal.json')
    full=read(TEMPLATE/'full_seal.json')
    assert file_sha(TEMPLATE/'full_seal.json')==src['parent']
    strong=read(WORD/'count_seal.json')
    units={}
    for key,h in src['files'].items():
        raw=TEMPLATE/(key+'.json')
        sealed=TEMPLATE/'count'/(key+'.json')
        donor=WORD/'count'/(key+'.json')
        assert file_sha(raw)==full['units'][key] and file_sha(sealed)==h and file_sha(donor)==strong['seals'][key]
        original={r['key']:r['indices'][0] for r in read(donor) if r['view']=='CROP'}
        nominations=[]
        for a,z in zip(read(raw)['dense'],read(sealed),strict=True):
            list_id=a['key']
            assert list_id==z['key']
            if not a['supported']:
                continue
            f,q=frame_index()[list_id]
            selectable=z['sub']['INDEPENDENT']
            free=set(selectable['ix'])
            ms,os=(NAMES.index(m) for m in ('MEAN','OTHER'))
            other=set(selectable['chosen'][os])
            scores=np.array(a['score'])
            ids=f['track_ids']
            for base,kept in [('MEAN',set(selectable['chosen'][ms])),('PARENT',free&set(original[list_id]))]:
                assert len(kept)==len(other)
                ins=sorted(other-kept,key=lambda i:(-scores[i,os],ids[i]))
                outs=sorted(kept-other,key=lambda i:(-scores[i,ms],ids[i]))
                for inc,exc in zip(ins,outs,strict=True):
                    nominations.append(dict(base=base,key=list_id,f=f['frame'],t=f['t'],q=q['query'],
                        enter=inc,exit=exc,new_id=ids[inc],old_id=ids[exc],gap=scores[inc,os]-scores[exc,os]))
        path=ROOT/'nominations'/(key+'.json')
        path.parent.mkdir(exist_ok=True,parents=True)
        atomic_json(path,nominations)
        units[key]=file_sha(path)
    assert not guard
    atomic_json(ROOT/'plans.json',dict(units=units,gt=len(guard),source=file_sha(TEMPLATE/'count_seal.json')))


def broker():
    src=Path('results/search_feasibility/input_inventory.json')
    master=next(r for r in read(src)['inputs'] if r['path'].endswith('probe/seal.json'))
    assert file_sha(Path(master['path']))==master['sha256']
    bank={}
    for worker in read(Path(master['path']))['workers']:
        path=Path(worker['outputs_path'])
        assert file_sha(path)==worker['outputs_sha256']
        with path.open() as stream:
            for line in stream:
                r=json.loads(line)
                view=r['method']
                fallback=r.get('clip_fallback',False)
                if view=='CLIP':
                    assert max(r['clip']['frames'])<=r['frame_id']
                ident=(r['target'],r['video_id'],r['frame_id'],r['query_id'],r['track_id'],view)
                assert ident not in bank
                bank[ident]=(r['yes_probability'],r['request_id'],r['visual_tokens'],
                             r['batch_forward_seconds']/r['batch_size'],fallback)
    pure=runtime()
    for r in pure:
        for j,tr in enumerate(r['track_ids']):
            for view in VIEWS:
                y=bank[(r['target'],r['video'],r['frame'],r['query'],tr,view)][0]
                assert np.isclose(y,r['probabilities']['TEACHER_'+view.replace('_','')][j],atol=1e-7)
    return bank


def ask(row,view,side,v,t,bank):
    return bank[t,v,row['f'],row['q'],row[side],view]


def replay(rows,scope,policy,v,target,bank):
    batches=defaultdict(list)
    for row in rows:
        batches[row['f']].append(row)
    losses=np.zeros(2)
    cost=Counter()
    requests={}
    output=[]
    for seq,frame in enumerate(sorted(batches)):
        ordered=sorted(batches[frame],key=lambda r:(-r['gap'],r['q'],r['new_id'],r['old_id']))
        items=ordered[:1] if scope=='ONE' else ordered
        audit=policy.startswith('AUDIT') and seq%4==0
        view=('FRAME_BOX' if losses[0]<=losses[1] else 'CLIP') if policy=='AUDIT_RSI' else (
             ('FRAME_BOX' if seq%2==0 else 'CLIP') if policy=='AUDIT_CYCLE' else
             {'AUDIT_FRAME':'FRAME_BOX','AUDIT_CLIP':'CLIP'}.get(policy,policy.rsplit('_',1)[0]))
        pending=[]
        for r in items:
            a=policy.endswith('ENTER')
            b=policy.endswith('EXIT')
            if policy in ('ALWAYS','KEEP'):
                swap=policy=='ALWAYS'
            else:
                scores={}
                ambiguous=False
                for m in (VIEWS if audit else [view]):
                    pair=[]
                    for side in ('new_id','old_id'):
                        if a and side=='old_id' or b and side=='new_id':
                            pair.append(None)
                            continue
                        y,k,vt,sec,fallback=ask(r,m,side,v,target,bank)
                        cost['logical']+=1
                        requests[k]=(vt,sec)
                        pair.append(y)
                        if m=='CLIP' and fallback:
                            ambiguous=True
                    scores[m]=pair
                enter,exit_=scores[view]
                swap=enter>.5 if a else exit_<.5 if b else enter>exit_
                if audit and not ambiguous:
                    p={m:.5+(vals[0]-vals[1])/2 for m,vals in scores.items()}
                    pending.append([(p[m]-p['CROP'])**2 for m in ('FRAME_BOX','CLIP')])
                cost['audit_pairs']+=int(audit)
                cost['clip_chosen']+=int(view=='CLIP')
            output.append(bool(swap))
        if pending:
            losses+=np.sum(pending,axis=0)
            cost['independent_audits']+=len(pending)
    return output,dict(**cost,unique=len(requests),visual_tokens=sum(z[0] for z in requests.values()),
                        forward_shares=sum(z[1] for z in requests.values()),end_loss=losses.tolist())


def ordered(rows,scope):
    x=sorted(rows,key=lambda r:(r['f'],-r['gap'],r['q'],r['new_id'],r['old_id']))
    return x if scope=='ALL' else [r for i,r in enumerate(x) if i==0 or r['f']!=x[i-1]['f']]


def forecast():
    guard=generation_guard()
    plan=read(ROOT/'plans.json')
    bank=broker()
    units={}
    for key,h in plan['units'].items():
        path=ROOT/'nominations'/(key+'.json')
        assert file_sha(path)==h
        p,v=key.split('/')
        rows=read(path)
        output={}
        for base in BASES:
            selected=[r for r in rows if r['base']==base]
            for scope in SCOPES:
                listings=ordered(selected,scope)
                policies={}
                for policy in POLICIES:
                    picks,cost=replay(selected,scope,policy,v,PAIRS[p][1],bank)
                    assert len(picks)==len(listings)
                    policies[policy]=dict(swap=picks,cost=cost)
                output[base+'/'+scope]=dict(listings=listings,policies=policies)
        dest=ROOT/'decisions'/(key+'.json')
        dest.parent.mkdir(exist_ok=True,parents=True)
        atomic_json(dest,output)
        units[key]=file_sha(dest)
    assert not guard
    atomic_json(ROOT/'forecast_seal.json',dict(plan=file_sha(ROOT/'plans.json'),units=units,gt=len(guard)))


if __name__=='__main__':
    {'plan':proposals,'predict':forecast}[sys.argv[1]]()
