"""Full adopted-clock replay and isolated evaluation of causal evidence survival."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.evidence_survival import FORECASTS, READOUTS, forecasts, replay
from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_paired_live as live
from scripts.a800_face_causal_count_transport import native_scores
from scripts.a800_face_chromatic import FPS, Reader
from scripts.a800_face_colour_constancy import frame_index
from scripts.a800_face_presence_review import pins
from scripts.a800_face_roster_choice import OUT as ROSTER, mask_from_seal
from scripts.a800_face_stream25_counts import project_framewise


NAME = 'face_evidence_survival_20261202'
OUT = live.OUT.parent / NAME
bank = live.bank
COUNT = ('ADAPT_AT_PARENT','PARENT_AT_ADAPT')
MODES = ('PARENT',*READOUTS,*COUNT)
ROLE = re.compile(r'\b(?:goalkeepers?|liberos?)\b',re.IGNORECASE)


def contract():
    obs = np.array([[i,t] for i in range(1,8) for t in (1,2)])
    boxes = np.tile([2.,3.,4.,5.],(len(obs),1))
    hist = np.zeros((len(obs),4,11))
    hist[:,:,0] = 10
    hist[2:6, :, 0] = 0
    hist[2:6, :, 2] = 10
    native = np.full((1,len(obs)),-.4)
    parent = np.zeros_like(native,dtype=bool)
    attrs = np.array([[1,0,0]])
    events = {1:{(0,1):.98,(0,2):.02},2:{(0,1):.1,(0,2):.9},4:{(0,1):.95}}
    inputs = obs,boxes,np.array([20,20]),hist,native,parent
    result,rank,old = replay(*inputs,events,attrs,10,frame_index(obs))
    stop = obs[:,0]<=3
    early,early_rank,checks = replay(obs[stop],boxes[stop],inputs[2],hist[stop],
          native[:,stop],parent[:,stop],{t:r for t,r in events.items() if t<=3},attrs,10,frame_index(obs[stop]))
    np.testing.assert_array_equal(rank[:,stop],early_rank)
    assert checks == [r for r in old if r['frame']<=3]
    for k in READOUTS:
        np.testing.assert_array_equal(result[k][:,stop],early[k])
        assert not result[k][0,2:4].any()
    assert all(r['past_checks']==0 for r in old[:2])
    assert old[0]['prediction'][3] < old[0]['prediction'][2]
    all_equal = forecasts(*[np.array([.0])]*7,np.zeros((1,4)))
    np.testing.assert_array_equal(all_equal, np.full((1,6),.5))
    print('Passed source fallback, physical appearance perturbation, batch independence and exact temporal prefix.')


def load_plan():
    clock, digest = pins()
    cases = sorted(live.cohort('full'),key=lambda c:(c['pair'],c['evaluated_video']))
    assert len(cases)==len(clock)==148
    return ((c,clock[c['pair'],c['evaluated_video']]) for c in cases),digest


def unit(bundle):
    opened = bank.generation_guard()
    start = perf_counter()
    c,pin = bundle
    direction,target,video = (c[k] for k in ('pair','target','evaluated_video'))
    root = OUT / 'units' / direction / video
    root.mkdir(parents=True,exist_ok=True)
    final = root / 'sealed.json'
    if final.exists():
        stamp = bank.read(final)
        assert not stamp['gt'] and stamp['parent_sha'] == pin['parent_sha'] and stamp['journal_sha'] == pin['journal_sha']
        assert live.sha(root/'forecasts.json')==stamp['forecasts_sha']
        for t in stamp['tasks']:
            live.verify_predictions(Path(t['folder']))
        return str(root),live.sha(final)
    old = Path(pin['journal'])
    parent_task = pin['parent']
    path = Path(parent_task['folder'])
    assert live.sha(old)==pin['journal_sha'] and live.sha(path/'predictions_seal.json')==pin['parent_sha']
    md = live.subset_metadata(target,video)
    obs = np.asarray(md['videos'][video]['observations'])
    frames = frame_index(obs)
    texts_path = Path(c['temporal_queries'])
    assert live.sha(texts_path)==c['temporal_queries_sha256']
    text_rows = bank.read(texts_path)['queries']
    query_ids = [ep['expression_id'] for ep in md['episodes']]
    assert [x['query_id'] for x in text_rows]==query_ids
    texts = [x['query_text'] for x in text_rows]
    ids = {e:i for i,e in enumerate(query_ids)}
    attrs = np.array([(True,a['side']!=0, bool(a['mot'] or a['hdir'] or ROLE.search(text)))
                      for a,text in zip(parse_v4_query_semantics(texts),texts,strict=True)])
    journal = defaultdict(dict)
    actions = bank.read(old)
    for r in actions:
        t = r['frame_id']
        key = (ids[r['query_id']],int(r['track_id']))
        assert key not in journal[t] and max(r['causal_frames'])<=t
        journal[t][key] = r['probability']
    assert len(actions)==pin['calls']
    data = md['videos'][video]
    boxes = np.array([r.split(',')[2:6] for r in data['lines']],float)
    ext = '.jpg' if target=='SportsMOT' else '.png'
    image = Path(data['image_root']) / f'{int(obs[:,0].min()):06d}{ext}'
    with Image.open(image) as handle:
        canvas = np.asarray(handle.size)
    visual = Reader(c)
    np.testing.assert_array_equal(visual.obs,obs)
    assert np.all(visual.times[visual.index]<=obs[:,0])
    hist = visual.hist[visual.index]
    base = mask_from_seal(path,md)
    source = native_scores(direction,video,md)
    fps = FPS[target]
    masks,rank,records = replay(obs,boxes,canvas,hist,source,base,journal,attrs,fps,frames)
    cut = (int(obs[:,0].min())+int(obs[:,0].max()))//2
    early = obs[:,0]<=cut
    short,short_rank,checks = replay(obs[early],boxes[early],canvas,hist[early],source[:,early],base[:,early],
                          {t:r for t,r in journal.items() if t<=cut},attrs,fps,frame_index(obs[early]))
    assert checks == [x for x in records if x['frame']<=cut]
    np.testing.assert_array_equal(rank[:,early],short_rank)
    for method in READOUTS:
        np.testing.assert_array_equal(short[method],masks[method][:,early])
    choices = masks['ADAPT']
    masks[COUNT[0]] = project_framewise(2.*choices+rank,base,obs)
    masks[COUNT[1]] = project_framewise(2.*base+expit(source),choices,obs)
    assert not opened
    jobs,depend = [],{}
    for method,mask in masks.items():
        folder = root / method
        s = live.seal_mask(folder,md,mask.ravel(),target=target,model=bank.PAIRS[direction][0],method=method,
                          GT_open_attempts=len(opened))
        jobs.append(dict(pair=direction,video=video,method=method,folder=str(folder)))
        depend[method] = dict(seal=live.sha(folder/'predictions_seal.json'),rows=s['prediction_rows'],
                             changed=int((mask!=base).sum()))
    records_path = root / 'forecasts.json'
    bank.atomic_json(records_path,records)
    assert not opened
    bank.atomic_json(final,dict(gt=0,teacher_calls_new=0,logical=len(actions),journal_sha=pin['journal_sha'],
         parent_sha=pin['parent_sha'],parent=parent_task,visual_sha=visual.sha,forecasts_sha=live.sha(records_path),
         replay_sec=perf_counter()-start,task_count=len(jobs),tasks=jobs,outputs=depend,
         repeats=len(records),eligible=sum(r['eligible'] for r in records),prefix_cells=int(base[:,early].size)))
    print(direction,video,len(actions),len(records),depend['ADAPT']['changed'],flush=True)
    return str(root),live.sha(final)


def generate():
    opened = bank.generation_guard()
    start = perf_counter()
    OUT.mkdir(exist_ok=True,parents=True)
    checked = bank.read(ROSTER/'sealed.json')['sources']
    for r in checked.values():
        assert live.sha(r['path'])==r['sha']
    plan,digest = load_plan()
    with ProcessPoolExecutor(12) as pool:
        receipts = dict(pool.map(unit,plan))
    all_records = [bank.read(Path(root)/'sealed.json') for root in receipts]
    tasks = [t for r in all_records for t in r['tasks']]
    assert len(receipts)==148 and len(tasks)==148*(len(MODES)-1)
    assert sum(r['logical'] for r in all_records)==14038 and sum(r['repeats'] for r in all_records)==459
    assert not opened
    bank.atomic_json(OUT/'before_GT.json',dict(gt=0,units=receipts,tasks=tasks,paid=14038,clock=digest,
                      elapsed=perf_counter()-start,forecasts=sum(r['repeats'] for r in all_records)))
    print(len(tasks),'complete-scope predictions sealed',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    pin_file = OUT / 'before_GT.json'
    pin = bank.read(pin_file)
    assert not pin['gt']
    officer = OUT/'official.json'
    live.official_part(pin_file,officer)
    organized = defaultdict(lambda:defaultdict(list))
    saved = {}
    for name,digest in pin['units'].items():
        root = Path(name)
        assert live.sha(root/'sealed.json')==digest
        receipt = bank.read(root/'sealed.json')
        parent = dict(receipt['parent'],method='PARENT')
        for t in [parent,*receipt['tasks']]:
            organized[t['pair']][t['method']].append(t)
        d,v = root.parts[-2:]
        saved[d,v] = (receipt,root)
    results,draws = {},defaultdict(list)
    for d,modes in sorted(organized.items()):
        _,target = bank.PAIRS[d]
        video_names = sorted(x['video'] for x in modes['PARENT'])
        per = {m:{t['video']:live.official([t]) for t in modes[m]} for m in MODES}
        groups = defaultdict(list)
        for v in video_names:
            groups[live.recording(v) if target=='SportsMOT' else v].append(v)
        by_cluster = np.array([[sum(per[m][v] for v in group) for m in MODES] for group in groups.values()])
        n = len(by_cluster)
        rng = np.random.RandomState(0)
        samples = live.hota(by_cluster[rng.randint(n,size=(2000,n))].sum(1))
        point = live.hota(by_cluster.sum(0))
        scores = {m:live.metrics(modes[m]) for m in MODES}
        np.testing.assert_allclose([scores[m]['HOTA'] for m in MODES],point,atol=1e-10,rtol=0)
        effects = {}
        contrasts = [(m,'PARENT') for m in MODES[1:]] + [('STATE','TIME'),('STATE','SHAM'),('ADAPT','STATE')]
        for a,b in contrasts:
            x,y = map(MODES.index,(a,b))
            diff = samples[:,x]-samples[:,y]
            key = a+'-'+b
            effects[key] = dict(delta=float(point[x]-point[y]),ci95=np.quantile(diff,[.025,.975]).tolist() if n>4 else None)
            draws[key].append(diff)
        repeat = defaultdict(lambda:defaultdict(Counter))
        changes = defaultdict(Counter)
        for v in video_names:
            r,root = saved[d,v]
            archive = root/'forecasts.json'
            assert live.sha(archive)==r['forecasts_sha']
            md = live.subset_metadata(target,v)
            gt = truth(md,target,v)
            original = mask_from_seal(Path(r['parent']['folder']),md)
            for record in bank.read(archive):
                q,i,j = record['query'],record['column'],record['previous']
                content = bool(gt[q,i])
                groups = ['all']
                if record['eligible']:
                    groups += ['eligible']
                    groups += ['changed' if content!=gt[q,j] else 'unchanged']
                    groups += ['anchor_correct' if (record['previous_teacher']>.5)==gt[q,j] else 'anchor_wrong']
                    if not record['past_checks']:
                        groups += ['initial']
                for key in groups:
                    for m,p in zip(FORECASTS,record['prediction'],strict=True):
                        repeat[key][m].update(n=1,teacher_squared=(p-record['answer'])**2,gt_squared=(p-content)**2)
            for t in r['tasks']:
                if t['method'] not in READOUTS:
                    continue
                method = t['method']
                new = mask_from_seal(Path(t['folder']),md)
                changes[method].update(add_true=int((new&~original&gt).sum()),lost_true=int((original&~new&gt).sum()),
                                      add_false=int((new&~original&~gt).sum()),removed_false=int((original&~new&~gt).sum()))
        results[d] = dict(videos=len(video_names),clusters=n,metrics=scores,effects=effects,
                  repeat=repeat,edits=changes,historical_KD=live.historical_kd(d,video_names))
    aggregate = {m:dict(delta=float(np.mean([x['effects'][m]['delta'] for x in results.values()])),
                  ci95=np.quantile(np.mean(a,axis=0),[.025,.975]).tolist()) for m,a in draws.items()}
    effect = aggregate['ADAPT-PARENT']
    support = sum(r['effects']['ADAPT-PARENT']['delta']>0 for r in results.values())
    eligible = defaultdict(Counter)
    for r in results.values():
        for m,row in r['repeat']['eligible'].items():
            eligible[m].update(row)
    gate = effect['delta']>=.3 and effect['ci95'][0]>0 and support>=4 and (
        aggregate['ADAPT_AT_PARENT-PARENT']['delta']>0 and
        eligible['STATE']['gt_squared']<min(eligible['TIME']['gt_squared'],eligible['SHAM']['gt_squared']))
    bank.atomic_json(bank.PUBLIC/f'{NAME}.json',dict(directions=results,aggregate=aggregate,support=support,
        eligible=eligible,promote=bool(gate),source=live.sha(pin_file),official=live.sha(officer),
        GT_open_attempts=0,wall_replay=pin['elapsed'],calls=pin['paid'],new_calls=0))
    print(dict(adapt=effect,positive=support,gate=bool(gate)),flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
