"""Causal visual-vocabulary presence scores against observed scene reference colors."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_visual_vocabulary as bank

OUT = bank.OUT.parent/'face_visual_presence_20261202'
NAME = OUT.name
ABSOLUTE = ('CROP','SCENE','FUSED','CONTEXT','HISTORY','WRONG_WORD','RGB')
ARMS = ABSOLUTE + ('SOURCE_1','SOURCE_2','HISTORICAL_TEACHER')
FPS = {'Dance':20.,'KITTI-V2':10.,'SportsMOT':25.}


def score_atoms(values, atoms):
    region,color = np.asarray(atoms,dtype=int).T
    return values[:,region,color].min(axis=1)


def wrong_atoms(atoms):
    return [(region,(color+3)%len(bank.COLOR_NAMES)) for region,color in atoms]


class Reference:
    """Past candidate/color observations, excluding the candidate's own track."""
    def __init__(self):
        self.total = None
        self.tracks = {}
        self.latest = {}

    @staticmethod
    def sufficient(z):
        return np.stack([np.ones_like(z),z,z*z])

    def predict(self, ids, t, values, fps):
        residual = values.copy()
        if self.total is not None:
            zero = np.zeros_like(self.total)
            for i,key in enumerate(ids):
                n,s,s2 = self.total-self.tracks.get(key,zero)
                safe = n>=4
                count = np.maximum(n,1)
                mean = s/count
                std = np.sqrt(np.maximum(s2/count-mean*mean,.0625))
                residual[i] += np.where(safe,.5*np.tanh((values[i]-mean)/std),0.)
        history = residual.copy()
        for i,key in enumerate(ids):
            if key in self.latest:
                prior,at = self.latest[key]
                assert at<t
                seconds = (t-at)/fps
                if seconds <= 5:
                    history[i] += .5*np.exp(-seconds/2.4)*(prior-residual[i])
        return residual,history

    def observe(self, ids, t, evidence, context):
        for i,key in enumerate(ids):
            stat = self.sufficient(evidence[i])
            if self.total is None:
                self.total = np.zeros_like(stat)
            self.total += stat
            if key not in self.tracks:
                self.tracks[key] = np.zeros_like(stat)
            self.tracks[key] += stat
            self.latest[key] = (context[i].copy(),t)


def scan(items):
    state = Reference()
    results = []
    for f,r in items:
        t,ids = r['t'],r['ids']
        a = r['methods']
        crop,scene = (np.asarray(a[n])[...,:len(bank.COLOR_NAMES)] for n in ('relative','scene'))
        x = (crop+scene)*.5
        context,history = state.predict(ids,t,x,FPS[f['target']])
        rgb = np.log(np.maximum(np.asarray(a['rgb']),1e-8))
        for q in f['queries']:
            if not q['atoms']:
                continue
            atoms = q['atoms']
            answers = {m:float(score_atoms(v,atoms).max()) for m,v in
                       zip(ABSOLUTE,(crop,scene,x,context,history,x,rgb),strict=True)}
            answers['WRONG_WORD'] = float(score_atoms(x,wrong_atoms(atoms)).max())
            results.append(dict(list_id=q['id'],query=q['query'],target=f['target'],video=f['video'],
                t=t,frame=f['frame'],ids=ids,modes=answers))
        state.observe(ids,t,x,context)
    return results


def contract():
    s = Reference()
    fake = np.array([[[-4.]*9]*3,[[-2.]*9]*3])
    none,_ = s.predict([1,2],0,fake,20.)
    np.testing.assert_equal(none,fake)
    for i in range(4):
        s.observe([1,2],i+1,fake,fake)
    got,_ = s.predict([1,2],6,fake,20.)
    assert (got[0]<fake[0]).all() and (got[1]>fake[1]).all()
    control = Reference()
    for i in range(4):
        control.observe([1],i+1,fake[:1],fake[:1])
    same,_ = control.predict([1],6,fake[:1],20.)
    np.testing.assert_equal(same,fake[:1])
    assert wrong_atoms([(0,0),(1,8)])==[(0,3),(1,2)]
    print('pass: start-up identity, prior-only finite reference, same-ID exclusion and word counterfactual')


def generate():
    guard = bank.generation_guard()
    clock = perf_counter()
    original = bank.OUT/'before_GT.json'
    parent = bank.read(original)
    assert parent['crops']==1904 and not parent['GT_open_attempts']
    for path,sha in parent['files'].items():
        assert bank.file_sha(Path(path))==sha
    plan = bank.read(bank.OUT/'plan.json')
    rows = [r for p in parent['files'] if 'replies_' in Path(p).name for r in bank.read(Path(p))['rows']]
    groups = defaultdict(list)
    assert len(rows)==len({r['key'] for r in rows})==198
    for r in rows:
        f = plan['frames'][r['key']]
        assert (r['image'],r['t'],r['ids'])==(f['image_sha'],f['t'],f['track_ids'])
        groups[f['target'],f['video']].append((f,r))
    values = []
    for _,items in sorted(groups.items()):
        ordered = sorted(items,key=lambda fr:fr[1]['t'])
        full = scan(ordered)
        cut = max(1,len(ordered)//2)
        last = ordered[cut-1][1]['t']
        assert [q for q in full if q['t']<=last]==scan(ordered[:cut])
        values.extend(full)
    assert len(values)==len({v['list_id'] for v in values})==2158 and not guard
    OUT.mkdir(exist_ok=True,parents=True)
    path = OUT/'prescores.json'
    bank.atomic_json(path,values)
    bank.atomic_json(OUT/'seal.json',dict(path=str(path),sha=bank.file_sha(path),
        parent=str(original),parent_sha=bank.file_sha(original),GT_open_attempts=len(guard),
        videos=len(groups),frames=len(rows),lists=len(values),wall=perf_counter()-clock,
        independent_prefixes=len(groups),new_gpu_calls=0))
    print('sealed',len(values),'lists and',len(groups),'causal prefixes',flush=True)


def binary_curves(labels, scores, sample):
    """Tie-aware AP and AUROC, with a row per set of video-cluster weights."""
    sort = np.argsort(-scores,kind='stable')
    z = scores[sort]
    end = np.r_[np.flatnonzero(np.diff(z)!=0),len(z)-1]
    w = sample[:,sort]
    pos = w*labels[sort]
    tp = np.cumsum(pos,axis=1)[:,end]
    fp = np.cumsum(w-pos,axis=1)[:,end]
    pd = np.diff(tp,axis=1,prepend=0)
    with np.errstate(divide='ignore',invalid='ignore'):
        prec = np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0)
        ap = (prec*pd).sum(1)/tp[:,-1]
        before = np.concatenate([np.zeros((len(fp),1)),fp[:,:-1]],axis=1)
        auc = (pd*(fp[:,-1,None]-(before+fp)*.5)).sum(1)/(tp[:,-1]*fp[:,-1])
    return np.stack([ap,auc],axis=1)


def independent_binary_curves(labels, scores):
    """Direct threshold enumeration and pair comparison for point verification."""
    positive = scores[labels]
    negative = scores[~labels]
    support, count = np.unique(positive,return_counts=True)
    ap = sum(n*np.mean(labels[scores>=t]) for t,n in zip(support,count,strict=True))/len(positive)
    pairs = positive[:,None]-negative[None,:]
    auc = ((pairs>0)+.5*(pairs==0)).mean()
    return ap,auc


def table(rows, boot):
    vids,index = np.unique([x['video'] for x in rows],return_inverse=True)
    k = len(vids)
    n = len(rows)
    present = np.array([x['present'] for x in rows])
    subset = np.random.RandomState(0).randint(0,k,(2000,k)) if boot else np.empty((0,k),int)
    counts = np.vstack([np.ones((1,k),int),np.stack([np.bincount(a,minlength=k) for a in subset])
                        if len(subset) else np.empty((0,k),int)])
    w = counts[:,index]
    arms = {a:binary_curves(present,np.array([x['modes'][a] for x in rows]),w) for a in ARMS}
    def convert(s):
        return [float(x) if np.isfinite(x) else None for x in s]
    scores = {a:dict(zip(('AP','AUROC'),convert(x[0]),strict=True)) for a,x in arms.items()}
    differences = {}
    for a in ARMS:
        d = arms['CONTEXT']-arms[a]
        ci = {}
        for i,m in enumerate(('AP','AUROC')):
            valid = d[1:,i][np.isfinite(d[1:,i])]
            ci[m] = dict(delta=float(d[0,i]) if np.isfinite(d[0,i]) else None,
                         ci95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None)
        differences[a] = ci
    return dict(scores=scores,differences=differences,list_count=n,positive=int(present.sum()),videos=int(k))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    proof = bank.read(OUT/'seal.json')
    assert not proof['GT_open_attempts'] and bank.file_sha(Path(proof['path']))==proof['sha']
    assert bank.file_sha(Path(proof['parent']))==proof['parent_sha']
    raw = {x['list_id']:x for x in bank.runtime()}
    items = bank.read(Path(proof['path']))
    gt,targets,query_hist = {},defaultdict(list),{}
    t0 = perf_counter()
    for v in items:
        key = v['target'],v['video'],v['query']
        target,video,q = key
        if key not in gt:
            gt[key] = load_eval_gt(gt_root(target),video,q)
        x = raw[v['list_id']]
        assert x['frame']==v['frame'] and x['track_ids']==v['ids'] and x['query']==q
        boxes = np.array(x['boxes'],float)
        boxes[:,2:] += boxes[:,:2]
        truth = gt[key].get(v['frame'],[])
        count = len(matched_pairs(overlaps(boxes,[p for _,p in truth]),list(range(len(boxes)))))
        models = [m for m,t in bank.PAIRS.values() if t==target]
        modes = dict(v['modes'],SOURCE_1=max(x['margins'][models[0]]),SOURCE_2=max(x['margins'][models[1]]),
                     HISTORICAL_TEACHER=max(x['probabilities']['TEACHER_CROP']))
        targets[target].append(dict(video=video,present=count>0,gt_present=bool(truth),modes=modes))
        episode = query_hist.setdefault(key,dict(video=video,present=False,gt_present=False,modes={a:-np.inf for a in ARMS}))
        episode['present'] |= count>0
        episode['gt_present'] |= bool(truth)
        episode['modes'] = {a:max(modes[a],episode['modes'][a]) for a in ARMS}
    output = {}
    for t in sorted(targets):
        data = targets[t]
        for q,s in (('FRAME',data),('SAMPLED_QUERY',[x for k,x in query_hist.items() if k[0]==t])):
            for label in ('present','gt_present'):
                rows = [dict(x,present=x[label]) for x in s]
                out = table(rows,t!='KITTI-V2')
                labels = np.array([x['present'] for x in rows])
                if len(set(labels))==2:
                    for a in ARMS:
                        scores = np.array([x['modes'][a] for x in rows])
                        np.testing.assert_allclose([out['scores'][a]['AP'],out['scores'][a]['AUROC']],
                                                   independent_binary_curves(labels,scores))
                output.setdefault(q,{}).setdefault(label,{})[t]=out
    frame = output['FRAME']['present']
    delta = [r['differences']['FUSED']['AP']['delta'] for r in frame.values()]
    macro = float(np.mean(delta))
    wins = sum(all(r['differences'][a]['AP']['delta']>0 for a in ('CROP','SCENE','FUSED'))
               for r in frame.values())
    ci_wins = sum(all(r['differences'][a]['AP']['ci95'][0]>0 for a in ('CROP','SCENE','FUSED'))
                  for t,r in frame.items() if t!='KITTI-V2')
    passed = macro>=.05 and wins>=2 and ci_wins==2
    result = dict(tables=output,macro_AP_difference=macro,win_domains=wins,positive_interval_domains=ci_wins,
                  promotion=bool(passed),seal=proof,evaluation_seconds=perf_counter()-t0)
    bank.atomic_json(bank.PUBLIC/(NAME+'.json'),result)
    print(json.dumps(dict(macro_AP_delta=macro,wins=wins,positive_interval_domains=ci_wins,promotion=bool(passed)),indent=2))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('command',choices=['contract','generate','evaluate'])
    globals()[p.parse_args().command]()
