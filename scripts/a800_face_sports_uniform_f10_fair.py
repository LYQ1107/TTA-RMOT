"""Compare low-budget sealed FACE to full-feature controls with the same cues."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_sports_uniform_budget as low
from scripts import a800_face_sports_uniform_fair as fair
from scripts.a800_face_measurement_tables import table

NAME = 'face_sports_uniform_f10_fair_20261202'
BUDGET = 'F10'
OUT = low.OUT.with_name(NAME)
REPORT = low.REPORT.with_name(NAME)
gaze, read, write, sha = low.gaze, low.read, low.write, low.sha
partition, search = fair.partition, fair.budget


def one(entry):
    guard = gaze.generation_guard()
    file, primary_pin, kd_master = entry
    file = Path(file)
    row = read(file)
    assert sha(file) == primary_pin and not row['GT_open_attempts']
    parent, task = row['parent'], row['task']
    direction, video = task['pair'], task['video']
    assert parent['method'] == BUDGET
    root = OUT / 'units' / direction / video
    pin = root / 'sealed.json'
    if pin.exists():
        previous = read(pin)
        assert not previous['GT_open_attempts'] and previous['primary'] == primary_pin
        assert all(sha(Path(p)) == h for p,h in previous['controllers'].items())
        return str(root), sha(pin)
    meta = gaze.subset_metadata(partition.TARGET, video)
    obs = np.asarray(meta['videos'][video]['observations'])
    ids = {q['expression_id']: i for i,q in enumerate(meta['episodes'])}
    rules = partition.parsed([q['query_text'] for q in meta['episodes']])
    visual = partition.chroma.Reader(dict(target=partition.TARGET,evaluated_video=video))
    assert visual.sha == row['colour_sha']
    np.testing.assert_array_equal(visual.obs,obs)
    assert (visual.times[visual.index] <= obs[:,0]).all()
    primary = gaze.mask_from_seal(Path(task['folder']),meta)
    original = gaze.mask_from_seal(Path(parent['folder']),meta)
    source = low.sports.native_scores(direction,video,meta)
    provider = low.PARETO/'units'/BUDGET/direction/video
    s = read(provider/'sealed.json')
    assert sha(provider/'sealed.json') == row['parent_sha'] and not s['GT_open_attempts']
    assert sha(provider/'actions.json') == s['book']
    history, clock = fair.history(read(provider/'actions.json'),ids)
    protected = low.sports.direct_cells(obs,len(ids),history)
    masks, _, _, signs = partition.replay(obs,original,protected,source,visual.hist,visual.index,
                                          visual.times[visual.index],clock,rules,include_signs=True)
    np.testing.assert_array_equal(masks['SCENE_SET'],primary)
    ours = fair.score_order(source,primary,signs,obs)
    offers, families, controller_pins = defaultdict(dict), {}, {}
    for tag in search.TAGS:
        path = search.kd.OUT/'units'/tag/direction/video
        receipt = path/'sealed.json'
        data = read(receipt)
        assert sha(receipt) == kd_master[str(path)] and not data['GT_open_attempts']
        controller_pins[str(receipt)] = kd_master[str(path)]
        families[tag] = data
        for view, model in data['outputs'].items():
            assert model['features']==9352 and model['steps']==4800
            cost = model['cost']
            offers[view][tag] = cost['samples'],cost['visual_tokens']
    keep = [dict(task,method='P'),dict(parent,method='ORIGINAL')]
    fresh = []
    costs = {'P':dict(calls=row['calls'],tokens=row['tokens'])}

    def save(label, pred):
        folder = root/label
        gaze.seal_mask(folder,meta,pred.ravel(),target=partition.TARGET,model=gaze.PAIRS[direction][0],
                       method=label,GT_open_attempts=len(guard))
        gaze.verify_predictions(folder)
        fresh.append(dict(pair=direction,video=video,method=label,folder=str(folder)))

    for view, levels in offers.items():
        tag = search.cheapest(levels,row['calls'],row['tokens'])
        assert tag is not None
        calls,tokens = levels[tag]
        costs[view] = dict(calls=calls,tokens=tokens,tag=tag)
        past = search.kd.OUT/'units'/tag/direction/video/view/'answers.json'
        used = families[tag]['outputs'][view]
        assert sha(past) == used['answers_sha']
        answers = read(past)
        assert len(answers)==calls and sum(x['answer']['visual_tokens'] for x in answers)==tokens
        timeline, _ = fair.history(answers,ids,control=True)
        locked = low.sports.direct_cells(obs,len(ids),timeline)
        for control in families[tag]['tasks']:
            label = control['method'].removeprefix(tag+'_')
            if not label.startswith(view+'_'):
                continue
            folder = Path(control['folder'])
            rival = gaze.mask_from_seal(folder,meta)
            adjusted = np.where((signs!=0)&~locked,signs>0,rival)
            np.testing.assert_array_equal(adjusted[locked],rival[locked])
            if np.array_equal(adjusted,rival):
                keep.append(dict(control,method=label))
            else:
                save(label,adjusted)
            if label in fair.PAIRED:
                raw = np.load(folder/'causal_scores.npy',mmap_mode='r')
                np.testing.assert_array_equal(raw>0,rival)
                their_order = fair.score_order(raw,adjusted,signs,obs)
                save('P_AT_'+label,fair.project_framewise(ours,adjusted,obs))
                save(label+'_AT_P',fair.project_framewise(their_order,primary,obs))
    assert not guard
    write(pin,dict(primary=primary_pin,controllers=controller_pins,tasks=fresh,reused=keep,costs=costs,GT_open_attempts=0))
    return str(root),sha(pin)


def generate():
    guard = gaze.generation_guard()
    p, k = low.OUT/'before_GT.json', search.kd.OUT/'before_GT.json'
    parent, teachers = read(p),read(k)
    assert not parent['GT_open_attempts'] and not teachers['GT_open_attempts']
    jobs = [(path,h,teachers['units']) for path,h in parent['units'].items() if Path(path).parts[-4]==BUDGET]
    assert len(jobs)==90
    with ProcessPoolExecutor(max_workers=10 if BUDGET == 'F10' else 6) as pool:
        units = dict(pool.map(one,jobs))
    assert not guard
    tasks = [t for f in units for t in read(Path(f)/'sealed.json')['tasks']]
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,inputs={str(p):sha(p),str(k):sha(k)},GT_open_attempts=0))
    print(len(units), 'clips,', len(tasks), 'derived predictions',flush=True)


def evaluate():
    pin = OUT/'before_GT.json'
    master = read(pin)
    assert not master['GT_open_attempts'] and all(sha(Path(p))==h for p,h in master['inputs'].items())
    official = gaze.official_part(pin,OUT/'official.json')['official']
    groups = defaultdict(list)
    costs = defaultdict(Counter)
    for path,digest in master['units'].items():
        receipt = Path(path)/'sealed.json'
        assert sha(receipt)==digest
        row = read(receipt)
        direction = row['reused'][0]['pair']
        for t in row['tasks']+row['reused']:
            groups[direction,t['method']].append(t)
        for model,cost in row['costs'].items():
            costs[direction,model].update({k:cost[k] for k in ('calls','tokens')})
    scores, weights = {}, {}
    for key,tasks in sorted(groups.items()):
        assert len(tasks)==45
        scores[key], by_video, error = low.sports.result(tasks)
        assert error==0
        weights[key] = low.clustered(by_video)
        assert len(weights[key])==13
    rows, comparisons = [], []
    for direction in partition.SPORTS:
        draw = np.random.RandomState(0).randint(13,size=(2000,13))
        breakdown = [('P','ORIGINAL'),*(('P',r) for r in fair.OPPONENTS)]
        for r in fair.PAIRED:
            breakdown.extend((('P_AT_'+r,r),('P',r+'_AT_P')))
        for arm,reference in breakdown:
            a,b = (scores[direction,r]['HOTA'] for r in (arm,reference))
            x,y = (low.sports.hota(weights[direction,r][draw].sum(1)) for r in (arm,reference))
            comparisons.append([direction,arm,reference,a,b,a-b,*np.quantile(x-y,[.025,.975])])
        for arm in ('P','ORIGINAL',*fair.OPPONENTS):
            view = 'P' if '_' not in arm else arm.split('_')[0]
            m,c = scores[direction,arm], costs[direction,view]
            rows.append([direction,arm,*[m[k] for k in ('HOTA','DetA','AssA','IDF1')],c['calls'],c['tokens']])
    write(REPORT.with_suffix('.json'),dict(comparisons=comparisons, costs=rows, official=official, seal=sha(pin),
          new_teacher=0, new_GPU=0, GT_open_attempts=0))
    REPORT.with_suffix('.md').write_text('\n\n'.join((
        f'# SportsMOT {BUDGET} 的同信息、实际费用对照',
        '全部两方向 90 个 DEV 单元。逐视频两种视野的控制同时覆盖主方法调用数和视觉 token。'
        '四类对照继续使用 9,352D 和 4,800 步，也消费同一队服图式。无新增教师和 GPU。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','调用','视觉 token'],rows),
        table(['方向','方法','参照','HOTA','参照 HOTA','差值','95% 下界','95% 上界'],comparisons),
        '双向固定人数表沿用同一帧、同一表达的计数，配对区间按原录像聚类。预测先封存，全部聚合误差为 0.0。',
        '首次评测调用使用收据文件作清单索引，评测器需要封存目录。修正索引后原 670 份预测完整复用。'
        if BUDGET == 'F10' else '本轮复用各预算已封存且实际执行过的对照。',
        '[事前登记](face_sports_uniform_f10_fair_20261202_PROTOCOL.md)' if BUDGET == 'F10' else
        '[事前登记](face_sports_uniform_full_pareto_20261202_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(comparisons,flush=True)


def main():
    global BUDGET, NAME, OUT, REPORT
    p = ArgumentParser()
    p.add_argument('phase',choices=('generate','evaluate'))
    p.add_argument('--budget',choices=('F10','F15','F20','EARLY'),default='F10')
    args = p.parse_args()
    BUDGET = args.budget
    NAME = f'face_sports_uniform_{BUDGET.lower()}_fair_20261202'
    OUT = low.OUT.with_name(NAME)
    REPORT = low.REPORT.with_name(NAME)
    globals()[args.phase]()


if __name__ == '__main__':
    main()
