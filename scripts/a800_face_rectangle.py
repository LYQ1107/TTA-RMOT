"""Meter and seal reciprocal empirical query-identity witnesses and their actual reach."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
import sys

import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from flex_uda.active.rectangular_witness import contract,initial,predictions
from flex_uda.active.opposed_exchange import Trust
from scripts.a800_face_word_evidence import ROOT as WORD, read,file_sha,atomic_json,PUBLIC,PAIRS,generation_guard,table
from scripts.a800_face_identity_edge import OUT as EDGE, cases,subset_metadata

ROOT=WORD.parent/'face_rectangular_witness_20261201'
ARMS=('CROSS','RAND_CROSS','UNIFORM')
MODES=('SOURCE','ADD','MINOR','SHAM','HALF','ADAPT')


def broker(conn):
    guard=generation_guard()
    assert file_sha(WORD/'answer_bank.json')==read(WORD/'ledger.json')['answer_bank.json']
    bank=read(WORD/'answer_bank.json')
    n=0
    used=defaultdict(set)
    while True:
        request=conn.recv()
        if request is None:
            break
        stamp,cells=request
        assert len(set(cells))==len(cells) and not used[stamp].intersection(cells)
        used[stamp].update(cells)
        conn.send([bank[key][j] for key,j in cells])
        n+=len(cells)
    assert not guard
    conn.send(n)
    conn.close()


def run(key,frames,margins,client):
    p,v=key
    model,target=PAIRS[p]
    dst=ROOT/'pred'/p/(v+'.json')
    dst.parent.mkdir(exist_ok=True,parents=True)
    weights={arm:Trust() for arm in ARMS}
    rows=[]
    calls=0
    for f in sorted(frames,key=lambda f:f['frame']):
        groups=sorted(f['queries'],key=lambda r:r['query'])
        order=np.argsort(f['track_ids'])
        original=np.argsort(order)
        src=expit(np.array([margins[g['id']][model] for g in groups],float)[:,order])
        budget=int(np.ceil(src.size/4))
        seed=int.from_bytes(sha256(f"{target}/{v}/{f['frame']}".encode()).digest()[:4],'big')
        for arm in ARMS:
            tr=weights[arm]
            m=initial(src,budget-1,arm,np.random.RandomState(seed))
            qs,ts=np.nonzero(m)
            stamp=p,v,f['frame'],arm
            client.send((stamp,[(groups[q]['id'],int(order[j])) for q,j in zip(qs,ts)]))
            y=np.zeros_like(src)
            y[qs,ts]=client.recv()
            forecast,n=predictions(src,m,y,tr.weight)
            z=forecast[:,:,2]
            supported=(n>0)&~m
            gain=tr.weight*abs(z-src)+(1-tr.weight)*src*(1-src)
            selection=supported if supported.any() else ~m
            qi,j=np.unravel_index(np.argmax(np.where(selection,gain if supported.any() else src*(1-src),-1)),src.shape)
            prior=tr.weight
            client.send((stamp,[(groups[qi]['id'],int(order[j]))]))
            answer,=client.recv()
            tr.update(src[qi,j],z[qi,j],answer)
            forecast[qi,j]=answer
            m[qi,j]=True
            assert m.sum()==budget
            for q,g in enumerate(groups):
                rows.append(dict(key=g['id'],arm=arm,mask=m[q,original].tolist(),n=n[q,original].tolist(),
                                 scores=forecast[q,original].tolist()))
            rows.append(dict(audit=True,frame=f['frame'],arm=arm,q=int(qi),track=f['track_ids'][order[j]],
                             weight=prior,source=src[qi,j],cross=z[qi,j],answer=answer,next_weight=tr.weight,
                             inferred=bool(supported[qi,j])))
            calls+=budget
    atomic_json(dst,rows)
    return file_sha(dst),calls


def generate():
    contract()
    guard=generation_guard()
    assert file_sha(WORD/'forecast_input.json')==read(WORD/'ledger.json')['forecast_input.json']
    data=read(WORD/'forecast_input.json')
    groups=defaultdict(list)
    for p,(model,target) in PAIRS.items():
        for f in data['frames']:
            if f['target']==target:
                groups[p,f['video']].append(f)
    ctx=get_context('spawn')
    client,server=ctx.Pipe()
    proc=ctx.Process(target=broker,args=(server,))
    proc.start()
    server.close()
    hashes={}
    total=0
    try:
        for key,frames in groups.items():
            digest,paid=run(key,frames,data['margins'],client)
            hashes['/'.join(key)]=digest
            total+=paid
        client.send(None)
        assert client.recv()==total
        proc.join()
        assert proc.exitcode==0 and not guard
    finally:
        client.close()
        if proc.is_alive():
            proc.terminate()
            proc.join()
    atomic_json(ROOT/'seal.json',dict(units=hashes,logical=total,gt=len(guard),inputs=file_sha(WORD/'ledger.json')))


def reach(c):
    guard=generation_guard()
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=EDGE/'RSI'/p/v
    old=read(d/'sealed.json')
    assert file_sha(d/'actions.json')==old['files']['actions.json']
    md=subset_metadata(t,v)
    obs=np.array(md['videos'][v]['observations'])
    names={e['expression_id']:j for j,e in enumerate(md['episodes'])}
    ids,col=np.unique(obs[:,1],return_inverse=True)
    acts=defaultdict(list)
    for r in read(d/'actions.json'):
        acts[r['frame_id']].append((names[r['query_id']],np.searchsorted(ids,r['track_id'])))
    known=np.zeros((len(names),len(ids)),bool)
    reach=np.zeros_like(known)
    cnt=Counter()
    for ix in np.split(np.arange(len(obs)),np.flatnonzero(np.diff(obs[:,0]))+1):
        f=int(obs[ix[0],0])
        here=col[ix]
        cnt.update(rows=len(here)*len(names),unasked=int((~known[:,here]).sum()),
                   reachable=int((reach[:,here]&~known[:,here]).sum()))
        if f in acts:
            qs,js=np.array(acts[f]).T
            new=~known[qs,js]
            cnt.update(calls=len(qs),new_calls=int(new.sum()),forecastable_new=int((new&reach[qs,js]).sum()))
            if new.any():
                known[qs,js]=True
                a=csr_matrix(known)
                reach=(a@(a.T@a)).toarray()
    assert not guard and cnt['calls']==old['calls']
    return p+'/'+v,dict(cnt)


def footprint():
    contract()
    with ProcessPoolExecutor(10) as pool:
        units=dict(pool.map(reach,cases()))
    rows=[]
    for p in PAIRS:
        c=sum((Counter(s) for k,s in units.items() if k.startswith(p+'/')),Counter())
        rows.append([p,*[c[k] for k in ('calls','new_calls','forecastable_new','unasked','reachable')],
                     c['forecastable_new']/c['new_calls'],c['reachable']/c['unasked']])
    assert sum(r[1] for r in rows)==14038
    atomic_json(PUBLIC/'face_rectangle_reach_20261201.json',dict(units=units,rows=rows,gt=0))
    print(rows)


if __name__=='__main__':
    {'generate':generate,'footprint':footprint}[sys.argv[1]]()
