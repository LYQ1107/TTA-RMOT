"""Use two actual target observations to test candidate evidence at frozen decoder depths."""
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
from scipy.special import expit

from flex_uda.active.foveal_layer_readout import MODES, contract, readouts
from scripts import a800_face_paired_live as live
from scripts.a800_face_causal_count_transport import native_scores
from scripts.a800_face_colour_constancy import frame_index
from scripts.a800_face_presence_review import pins
from scripts.a800_face_roster_choice import OUT as ROSTER, mask_from_seal


NAME = 'face_layer_arbitration_20261202'
OUT = live.OUT.parent / NAME
bank = live.bank
PER_DIRECTION = 64


def proposed(case,receipt,excluded):
    d,t,v = (case[k] for k in ('pair','target','evaluated_video'))
    md = live.subset_metadata(t,v)
    data = md['videos'][v]
    obs = np.asarray(data['observations'])
    native = native_scores(d,v,md)
    qs = Path(case['temporal_queries'])
    assert live.sha(qs)==case['temporal_queries_sha256']
    queries = bank.read(qs)['queries']
    ids = {x['query_id']:i for i,x in enumerate(queries)}
    assert list(ids) == [x['expression_id'] for x in md['episodes']]
    journal = Path(receipt['journal'])
    assert live.sha(journal)==receipt['journal_sha']
    historical = defaultdict(list)
    for a in bank.read(journal):
        assert max(a['causal_frames'])<=a['frame_id']
        historical[a['frame_id']].append((a['query_id'],int(a['track_id'])))
    cols = frame_index(obs)
    seen = defaultdict(set)
    rows = []
    for frame,actions in sorted(historical.items()):
        first = [(q,tr) for q,tr in actions if tr not in seen[q]]
        for q,tr in actions:
            seen[q].add(tr)
        if frame in excluded:
            continue
        index = {int(obs[j,1]):int(j) for j in cols[frame]}
        for q,tr in first:
            candidates = [w for w in index if w not in seen[q]]
            if not candidates:
                continue
            old = native[ids[q],index[tr]]
            other = min(candidates,key=lambda w:(abs(float(native[ids[q],index[w]]-old)),w))
            rows.append(dict(frame=frame,tracks=[tr,other],columns=[index[tr],index[other]],query=q,
              q_index=ids[q],text=queries[ids[q]]['query_text'],
              native=[float(old),float(native[ids[q],index[other]])]))
            break
    return rows


def plan():
    opened = bank.generation_guard()
    clock,clock_sha = pins()
    available = defaultdict(dict)
    excluded = defaultdict(set)
    scores = bank.read(ROSTER/'sealed.json')['sources']
    for r in scores.values():
        assert live.sha(r['path'])==r['sha']
    played = live.OUT/'plan.json'
    vocabulary = bank.OUT/'plan.json'
    assert live.sha(played)==bank.read(live.OUT/'before_GT.json')['plan']
    assert live.sha(vocabulary)==bank.read(bank.OUT/'before_GT.json')['files'][str(vocabulary)]
    for x in bank.read(played)['units']:
        c = x['case']
        excluded[c['target'],c['evaluated_video']].update(x['times'])
    for x in bank.read(vocabulary)['frames']:
        excluded[x['target'],x['video']].add(x['t'])
    for c in live.cohort('full'):
        d,t,v = (c[k] for k in ('pair','target','evaluated_video'))
        receipt = clock[d,v]
        rows = proposed(c,receipt,excluded[t,v])
        if rows:
            available[d][v] = dict(case=c,rows=rows,receipt=receipt)
    groups = []
    summary = {}
    for d,choices in sorted(available.items()):
        target = bank.PAIRS[d][1]
        if target=='SportsMOT':
            best = {}
            for v in sorted(choices,key=lambda w:(len(choices[w]['rows'])<6,live.hash_order(w))):
                best.setdefault(live.recording(v),v)
            chosen = sorted(best.values())
        else:
            chosen = sorted(choices)
        selected = defaultdict(list)
        remaining = PER_DIRECTION
        for j in range(max(len(choices[v]['rows']) for v in chosen)):
            for v in chosen:
                if remaining and j < len(choices[v]['rows']):
                    selected[v].append(choices[v]['rows'][j])
                    remaining -= 1
            if not remaining:
                break
        summary[d] = dict(eligible=sum(len(x['rows']) for x in choices.values()),
            chosen_videos=len(chosen),selected=sum(map(len,selected.values())))
        if remaining:
            print(summary,flush=True)
            raise ValueError(f'{d} has only {PER_DIRECTION-remaining} eligible query-frames')
        if target=='KITTI-V2':
            assert len(selected)==4
        for v in chosen:
            if v in selected:
                groups.append(dict(choices[v],rows=selected[v]))
    assert not opened and set(summary)==set(bank.PAIRS)
    plan_path = OUT / 'plan.json'
    OUT.mkdir(exist_ok=True,parents=True)
    bank.atomic_json(plan_path, dict(groups=groups,summary=summary,clock=clock_sha,GT_open_attempts=0,
                     excluded_sources={str(p):live.sha(p) for p in (played,vocabulary)},source_margins=scores))
    print(summary,flush=True)


class LayerLens:
    def __init__(self,backend):
        import torch
        self.backend = backend
        self.decoder = backend.model.model.language_model
        blocks = self.decoder.layers
        n = len(blocks)
        self.depths = [int(f*n+.5) for f in (.65,.75,.85)] + [n]
        self.rows = backend.model.lm_head.weight[[backend.yes_id,backend.no_id]].detach()
        self.states = {}
        self.record = False
        self.hooks = [blocks[k-1].register_forward_hook(self.capture(k)) for k in self.depths]
        self.torch = torch

    def capture(self,k):
        def save(_module,_args,value):
            if self.record:
                h = value[0] if isinstance(value,tuple) else value
                self.states[k] = h[:,-1,:].detach().contiguous()
        return save

    def measure(self, images, texts):
        import torch.nn.functional as F
        self.states.clear()
        self.record = True
        try:
            original = self.backend.forward(images,texts)
        finally:
            self.record = False
        start = perf_counter()
        with self.torch.inference_mode():
            logits = self.torch.stack([F.linear(self.decoder.norm(self.states[k]),self.rows)
                                      for k in self.depths])
            logits = logits.float().cpu().numpy()
        elapsed = perf_counter()-start
        expected = np.asarray([[r['yes_logit'],r['no_logit']] for r in original])
        error = float(abs(logits[-1]-expected).max())
        assert error <= .25
        return original,logits,elapsed,error

    def close(self):
        for h in self.hooks:
            h.remove()


def render(backend,group):
    c = group['case']
    target,v = c['target'],c['evaluated_video']
    md = live.subset_metadata(target,v)['videos'][v]
    box_tracks = defaultdict(list)
    for (f,tr),line in zip(md['observations'],md['lines'],strict=True):
        box = live.xyxy([float(x) for x in line.split(',')[2:6]])
        box_tracks[tr].append(SimpleNamespace(frame_id=f,bbox_xyxy=box))
    assert all(all(a.frame_id < b.frame_id for a,b in zip(seq,seq[1:])) for seq in box_tracks.values())
    frames = {tr:[x.frame_id for x in seq] for tr,seq in box_tracks.items()}
    ext = '.jpg' if target=='SportsMOT' else '.png'
    for row in group['rows']:
        f = row['frame']
        path = Path(md['image_root']) / f'{f:06d}{ext}'
        with Image.open(path) as file:
            im = file.convert('RGB')
        inputs,prompts,history,hashes = [],[],[],[]
        for tr in row['tracks']:
            stop = bisect_right(frames[tr],f)
            past = [o for o in box_tracks[tr][max(0,stop-5):stop] if o.frame_id>=f-6]
            assert past[-1].frame_id==f and max(a.frame_id for a in past)<=f
            peri,trail = live._draw_peripheral_frame(im,past[-1],past,max_side=448,draw_trail=True)
            crop = live._draw_foveal_crop(im,past[-1],backend.upstream)
            p = live.PROMPT.format(trail='The cyan line shows earlier positions of that track. ' if trail else '',
                                     text=json.dumps(row['text'],ensure_ascii=False))
            inputs.append([peri,crop])
            prompts.append(p)
            history.append([r.frame_id for r in past])
            hashes.append([live.sha256(a.tobytes()).hexdigest() for a in (peri,crop)])
        yield dict(row,direction=c['pair'],video=v,target=target,image_sha=live.sha(path),
                   causal_history=history,renders=hashes),inputs,prompts


def worker(slot):
    import torch
    bank.configure_worker()
    opened = bank.generation_guard()
    start = perf_counter()
    plan_path = OUT/'plan.json'
    pin = bank.read(OUT/'allocation.json')
    assert pin['plan']==live.sha(plan_path)
    plan = bank.read(plan_path)
    teacher = bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    backend = teacher.backend
    layer = LayerLens(backend)
    assert backend.weight_sha==bank.EXPECTED_WEIGHT_SHA
    data,error = [],0.
    projection = 0.
    baseline = None
    batch = []

    def fire():
        nonlocal baseline,error,projection
        images = [im for x in batch for im in x[1]]
        texts = [p for x in batch for p in x[2]]
        if baseline is None:
            baseline = backend.forward(images,texts)
            plain = baseline
        else:
            plain = None
        answers,lens,dt,err = layer.measure(images,texts)
        projection += dt
        error = max(error,err)
        if plain is not None:
            keys = ('yes_logit','no_logit','visual_tokens','input_tokens')
            assert [[a[k] for k in keys] for a in plain] == [[a[k] for k in keys] for a in answers]
            baseline = dict(samples=len(images),ordinary_s=plain[0]['batch_forward_seconds'],
                         hook_s=answers[0]['batch_forward_seconds'],projection_s=dt)
        for j,(r,_,_) in enumerate(batch):
            current = answers[2*j:2*j+2]
            logits = np.asarray([a['yes_logit']-a['no_logit'] for a in current])
            raw = lens[:-1,2*j:2*j+2]
            views = readouts(logits,raw[:,:,0]-raw[:,:,1])
            data.append(dict(r,measurements=current,readouts={k:v.tolist() for k,v in views.items()},
                              layer_logits=raw.tolist(),batch_seconds=answers[0]['batch_forward_seconds'],
                              batch_pairs=len(batch)))
        batch.clear()

    for i in pin['shards'][slot]:
        for request in render(backend,plan['groups'][i]):
            batch.append(request)
            if len(batch)==2:
                fire()
    if batch:
        fire()
    layer.close()
    frozen = backend.seal_frozen()
    teacher.close()
    assert not opened and data
    peak = int(torch.cuda.max_memory_allocated())
    bank.atomic_json(OUT/f'worker_{slot}.json',dict(rows=data,plan=pin['plan'],depths=layer.depths,
        weight=frozen,GT_open_attempts=0,peak=peak,seconds=perf_counter()-start,
        baseline=baseline,projection_seconds=projection,max_final_logit_error=error,
        gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    print(slot,len(data),layer.depths,round(error,5),flush=True)


def launch():
    guard = bank.generation_guard()
    start = perf_counter()
    plan_path = OUT/'plan.json'
    plan = bank.read(plan_path)
    p = OUT/'allocation.json'
    cards,snapshot = bank.admit()
    if not p.exists():
        assert cards
        shards = [[] for _ in cards]
        load = [0]*len(shards)
        for i,u in sorted(enumerate(plan['groups']),key=lambda row:-len(row[1]['rows'])):
            d = min(range(len(shards)),key=lambda x:(load[x],x))
            load[d] += len(u['rows'])
            shards[d].append(i)
        bank.atomic_json(p,dict(shards=shards,snapshot=snapshot,initial_cards=cards,plan=live.sha(plan_path)))
    config = bank.read(p)
    assert config['plan']==live.sha(plan_path)
    todo = [i for i in range(len(config['shards'])) if not (OUT/f'worker_{i}.json').exists()]
    assert len(cards)>=len(todo)

    def go(z):
        slot,gpu = z
        with (OUT/f'worker_{slot}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_layer_arbitration','worker',str(slot)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)

    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(go,zip(todo,cards)))
    files = [OUT/f'worker_{i}.json' for i in range(len(config['shards']))]
    expected = {(x['case']['pair'],x['case']['evaluated_video'],r['frame'],r['query'],tuple(r['tracks']))
                for x in plan['groups'] for r in x['rows']}
    total = 0
    actual = set()
    for f in files:
        v = bank.read(f)
        assert not v['GT_open_attempts'] and v['plan']==config['plan'] and v['weight']['frozen_parameters_unchanged']
        assert v['weight']['final_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
        assert v['weight']['forward_batches'] == (len(v['rows'])+1)//2 + 1
        total += len(v['rows'])
        actual.update((r['direction'],r['video'],r['frame'],r['query'],tuple(r['tracks'])) for r in v['rows'])
    assert len(expected)==total==len(actual)==6*PER_DIRECTION and expected==actual and not guard
    bank.atomic_json(OUT/'before_GT.json',dict(plan=config['plan'],files={str(f):live.sha(f) for f in files},
        pairs=total,logical_equal_calls=2*total,GT_open_attempts=0,wall=perf_counter()-start))
    print(total,'paired candidate observations sealed',flush=True)


def metrics(rows):
    """Numbers are per list, except candidate-level calibration and errors."""
    columns = defaultdict(Counter)
    for row in rows:
        y = np.asarray(row['truth'])
        count = int(y.sum())
        k = row['count']
        original = np.asarray(row['scores']['FINAL'])>0
        for m,s in row['scores'].items():
            s = np.asarray(s)
            shifted = s>0
            good = shifted==y
            error = np.square(expit(s)-y)
            out = columns[m]
            out.update(pairs=1, positives=count, correct=int(good.sum()), Brier=float(error.sum()),
                Brier_pos=float(error[y].sum()), Brier_neg=float(error[~y].sum()), mixed=int(count==1),
                repaired=int((good&(original!=y)).sum()), spoiled=int((~good&(original==y)).sum()),
                rank=float((1+(np.sign(s[y][0]-s[~y][0])))/2) if count==1 else 0.,
                countmatched=int(y[np.argsort(-s,kind='stable')[:k]].sum()), countmatched_rows=k)
    return columns


def ci_table(per_video,modes=MODES):
    clusters = defaultdict(set)
    for d, table in per_video.items():
        clusters[bank.PAIRS[d][1]].update(table)
    sample_indices = {}
    for target, keys in clusters.items():
        n = len(keys)
        sample_indices[target] = sorted(keys),np.random.RandomState(0).randint(n,size=(2000,n))
    by_direction,ranks,briers = {},defaultdict(list),defaultdict(list)
    for d,table in sorted(per_video.items()):
        target = bank.PAIRS[d][1]
        keys,ix = sample_indices[target]
        a = np.array([[[table.get(k,{}).get(m,{}).get(x,0.) for x in ('rank','mixed','Brier','pairs')]
                       for m in modes] for k in keys])
        draws = a[ix].sum(1)
        full = a.sum(0)
        with np.errstate(divide='ignore',invalid='ignore'):
            sr = draws[:,:,0]/draws[:,:,1]
            sb = draws[:,:,2]/(2*draws[:,:,3])
        h = {}
        for j,m in enumerate(modes[1:],1):
            delta = sr[:,j]-sr[:,0]
            err = sb[:,j]-sb[:,0]
            ranks[m].append(delta)
            briers[m].append(err)
            h[m] = dict(rank_delta=float((full[j,0]-full[0,0])/full[0,1]) if full[0,1] else None,
                        Brier_delta=float((full[j,2]-full[0,2])/(2*full[0,3])),
                        rank_ci=interval(delta) if target!='KITTI-V2' else None)
        by_direction[d] = h
    macro = {}
    for m in modes[1:]:
        rank = [t[m]['rank_delta'] for t in by_direction.values()]
        macro[m] = dict(rank_delta=float(np.mean(rank)) if None not in rank else None,
            rank_ci=interval(np.mean(ranks[m],axis=0)),
            brier_delta=float(np.mean([t[m]['Brier_delta'] for t in by_direction.values()])),
            brier_ci=interval(np.mean(briers[m],axis=0)))
    return by_direction,macro


def interval(a):
    valid = a[np.isfinite(a)]
    return np.quantile(valid,[.025,.975]).tolist() if len(valid) else None


def evaluate():
    from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
    from scripts.a800_face_predicate_ceiling import predicate
    from scripts.a800_face_proxy_risk import truth

    source = OUT/'before_GT.json'
    s = bank.read(source)
    plan_path = OUT/'plan.json'
    assert not s['GT_open_attempts'] and live.sha(plan_path)==s['plan']
    plan = bank.read(plan_path)
    lookup = {(g['case']['pair'],g['case']['evaluated_video']):g for g in plan['groups']}
    packets = defaultdict(list)
    history = []
    for p,h in s['files'].items():
        p = Path(p)
        assert live.sha(p)==h
        receipt = bank.read(p)
        history.append({k:v for k,v in receipt.items() if k!='rows'})
        for row in receipt['rows']:
            packets[row['direction'],row['video']].append(row)
    grouped,slices,diags,records = defaultdict(dict),defaultdict(dict),defaultdict(Counter),[]
    cached_truth = {}
    for (d,v),rows in sorted(packets.items()):
        g = lookup[d,v]
        t = g['case']['target']
        md = live.subset_metadata(t,v)
        if (t,v) not in cached_truth:
            cached_truth[t,v] = truth(md,t,v)
        y = cached_truth[t,v]
        original = Path(g['receipt']['parent']['folder'])
        assert live.sha(original/'predictions_seal.json')==g['receipt']['parent_sha']
        base = mask_from_seal(original,md)
        for row in rows:
            q,cols = row['q_index'],row['columns']
            assert md['episodes'][q]['expression_id']==row['query']
            target = y[q,cols]
            semantics = parse_v4_query_semantics([row['text']])[0]
            tags = [predicate(row['text'])]
            if t=='KITTI-V2':
                tags.append({-1:'TEXT_HUMAN',0:'TEXT_OTHER',1:'TEXT_VEHICLE'}[semantics['ent']])
            data = dict(d=d,v=v,q=row['query'],frame=row['frame'],tracks=row['tracks'],truth=target.tolist(),
                tags=tags,count=int(base[q,cols].sum()),scores=row['readouts'])
            records.append(data)
            motif = np.asarray(row['readouts']['FINAL'])
            depth = np.asarray(row['readouts']['EARLY'])
            diags[d].update(challenger_matched=int(target[1]), anchor_matched=int(target[0]), n=1,
                wide_final=int(abs(motif[0]-motif[1])>2),
                sign_reversed=int(np.sign(motif[0]-motif[1])!=np.sign(depth[0]-depth[1])),
                actual_image_tokens=sum(a['visual_tokens'] for a in row['measurements']),
                text_tokens=sum(a['language_tokens'] for a in row['measurements']),
                synchronized_forward=row['batch_seconds']/row['batch_pairs'])
    for d in sorted(bank.PAIRS):
        selected = [r for r in records if r['d']==d]
        clusters = defaultdict(list)
        family = defaultdict(list)
        for r in selected:
            cluster = live.recording(r['v']) if bank.PAIRS[d][1]=='SportsMOT' else r['v']
            clusters[cluster].append(r)
            for name in r['tags']:
                family[name].append(r)
        grouped[d] = {k:metrics(v) for k,v in clusters.items()}
        slices[d] = {k:metrics(v) for k,v in family.items()}
    result,macro = ci_table(grouped)
    tables = {d:metrics(r for r in records if r['d']==d) for d in sorted(bank.PAIRS)}
    positive = sum((t['CENTER_BLEND']['rank_delta'] or 0)>0 for t in result.values())
    candidate = macro['CENTER_BLEND']
    guard = (candidate['rank_delta'] is not None and candidate['rank_delta']>=.03 and
             candidate['rank_ci'] and candidate['rank_ci'][0]>0 and positive>=4 and
             candidate['brier_delta']<=.01 and all(
                 (macro[m]['rank_delta'] is not None and candidate['rank_delta']>macro[m]['rank_delta'])
                 for m in ('CENTER_SWAP','CENTER_LATE')))
    bank.atomic_json(bank.PUBLIC/f'{NAME}.json',dict(plan=live.sha(plan_path),seal=live.sha(source),metrics=tables,
        intervals=result,macro=macro,positive=positive,promote=bool(guard),slices=slices,diagnostics=diags,
        workers=history,scope=plan['summary'],GT_open_attempts=0,wall_acquisition=s['wall'],
        shared_paid_forwards=s['logical_equal_calls'],additional_parity_checks=sum(x['baseline']['samples'] for x in history)))
    print(dict(macro=macro,promote=bool(guard)),flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('step',choices=('contract','plan','launch','worker','evaluate'))
    parser.add_argument('slot',nargs='?',type=int)
    p = parser.parse_args()
    if p.step=='worker':
        worker(p.slot)
    else:
        globals()[p.step]()
