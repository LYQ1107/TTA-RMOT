"""Causal relative-ranking corrections on observed same-query comparisons."""
from collections import Counter, defaultdict

import numpy as np
from scipy.special import expit

ARMS=('SOURCE','POINT','GRAPH','REVERSE','HALF','FEEDBACK')
RIDGE=.25
MIN_MARGIN=.50


def paid_pairs(batch, native, loc, q):
    """Use each answer at most once, pairing high and low responses."""
    ordered=sorted(batch,key=lambda x:(x[1],x[0]))
    out={}
    for i in range(len(ordered)//2):
        lo,hi=ordered[i],ordered[-1-i]
        if not lo[1]<.5<hi[1] or hi[1]-lo[1]<MIN_MARGIN:
            break
        a,b=sorted((lo,hi))
        out[a[0],b[0]]=(a[1],b[1],native[q,loc[a[0]]],native[q,loc[b[0]]])
    return out


def fit_edges(edges, ids, now, window):
    """Solve ridge graph residuals and equal-support independent point residuals."""
    i,j=np.array([(ids[a],ids[b]) for a,b in edges],int).T
    data=np.asarray(list(edges.values()),float)
    w=np.abs(data[:,1]-data[:,2])*np.exp(-(now-data[:,0])/window)
    y,z,s,t=data[:,1:].T
    weight=np.full(len(ids),RIDGE)
    np.add.at(weight,i,w)
    np.add.at(weight,j,w)
    point=np.zeros(len(ids))
    np.add.at(point,i,w*(y-s))
    np.add.at(point,j,w*(z-t))
    matrix=np.diag(weight)
    np.add.at(matrix,(i,j),-w)
    np.add.at(matrix,(j,i),-w)
    rhs=np.zeros((len(ids),2))
    d=y-z
    v=(s-t)
    np.add.at(rhs,i,w[:,None]*np.column_stack((d-v,-d-v)))
    np.add.at(rhs,j,-w[:,None]*np.column_stack((d-v,-d-v)))
    solution=np.linalg.solve(matrix,rhs)
    links=np.eye(len(ids),dtype=bool)
    links[i,j]=links[j,i]=True
    connected=links.copy()
    for k in range(len(ids)):
        connected |= connected[:,k,None] & connected[None,k,:]
    implied=connected & ~links
    return point/weight, solution[:,0], solution[:,1], implied


def forecast(difference):
    return .5+.5*np.clip(difference,-1,1)


def play(obs, source, parent, events, window, frames):
    """Only linked endpoints with no direct pair can exchange parent memberships."""
    arms={m:parent.copy() for m in ARMS}
    memory=defaultdict(dict)
    eligible, moves, held=[],defaultdict(list),[]
    audit=Counter()
    numer,denom=.5,1.
    prev=None
    for frame,cols in frames.items():
        if prev is not None and frame!=prev+1:
            memory.clear()
        prev=frame
        tracks=obs[cols,1]
        loc={int(tr):i for i,tr in enumerate(tracks)}
        native=expit(source[:,cols].astype(float))
        # This set is an action log, not an input to the acquired answers.
        by_q=list_groups(events.get(frame,()))
        for q in list(memory):
            edges=memory[q]
            expired=[p for p in edges if p[0] not in loc or p[1] not in loc or frame-edges[p][0]>window]
            for p in expired:
                del edges[p]
            if not edges:
                del memory[q]
        fresh={q:paid_pairs(batch,native,loc,q) for q,batch in by_q.items() if len(batch)>=2}
        # Use only strictly earlier graph states for cross-checking a distinct paid relation.
        prior_weight=np.clip(numer/denom,0,1)
        dn=dd=0.
        for q,add in sorted(fresh.items()):
            old=memory.get(q)
            if not old or len(old)<2:
                continue
            old_ids=sorted({k for p in old for k in p})
            ix={k:i for i,k in enumerate(old_ids)}
            point,graph,_,implied=fit_edges(old,ix,frame,window)
            src=native[q,[loc[k] for k in old_ids]]
            for (x,y),(a,b,_,_) in sorted(add.items()):
                if x not in ix or y not in ix or not implied[ix[x],ix[y]]:
                    continue
                i,j=ix[x],ix[y]
                base=src[i]-src[j]
                p=forecast(base+point[i]-point[j])
                r=forecast(base+graph[i]-graph[j])
                predicted=p+prior_weight*(r-p)
                actual=forecast(a-b)
                held.append([int(frame),q,x,y,float(p),float(r),float(predicted),float(actual)])
                dn+=(r-p)*(actual-p)
                dd+=(r-p)**2
                audit['held_checks']+=1
        numer+=dn
        denom+=dd
        for q,add in fresh.items():
            for e,record in add.items():
                memory[q][e]=(int(frame),*record)
                audit['observed_edges']+=1
        w=np.clip(numer/denom,0,1)
        for q,edges in sorted(memory.items()):
            if len(edges)<2:
                continue
            ids=sorted({k for p in edges for k in p})
            ix={k:a for a,k in enumerate(ids)}
            point,graph,negative,implied=fit_edges(edges,ix,frame,window)
            purchased={i for i,_ in by_q[q]}
            jj=cols[[loc[k] for k in ids]]
            old=parent[q,jj]
            if not old.any() or old.all():
                continue
            free=np.asarray([i not in purchased for i in ids])
            legal=(free & ~old)[:,None] & (free & old)[None,:] & implied
            if not legal.any():
                continue
            src=native[q,[loc[k] for k in ids]]
            ii,kk=np.nonzero(legal)
            audit['eligible_lists']+=1
            audit['eligible_pairs']+=len(ii)
            eligible.append([q,jj[ii].tolist(),jj[kk].tolist()])
            for label,shift in zip(ARMS,(0.,point,graph,negative,.5*(point+graph),point+w*(graph-point)),strict=True):
                val=src+shift
                gap=val[ii]-val[kk]
                i=int(gap.argmax())
                if gap[i]>0:
                    grow,drop=int(jj[ii[i]]),int(jj[kk[i]])
                    arms[label][q,grow]=True
                    arms[label][q,drop]=False
                    moves[label].append([q,grow,drop])
    return arms, dict(moves), eligible, held, audit, float(np.clip(numer/denom,0,1))


def list_groups(batch):
    groups=defaultdict(list)
    for q,tr,p in batch:
        groups[q].append((tr,p))
    return groups
