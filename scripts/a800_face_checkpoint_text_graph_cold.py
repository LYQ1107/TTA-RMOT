"""Run the five-arm raw cold benchmark after exact initialization parity."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from time import perf_counter

import a800_face_cold_overlap as original
import a800_face_region_reuse as region
from a800_face_checkpoint_direct import OUT as DIRECT_ROOT, PREVIOUS
from a800_face_checkpoint_text_graph import OUT

stock = original.stock
original.OUT = stock.OUT = OUT
original.COLD = stock.COLD = OUT/'cold'
original.SELF = Path(__file__).resolve()
os.environ['FACE_EXACT_MASK_OUTPUT'] = str(OUT)
parent_env = stock.environment
history = dict(C1=Path('/dev/shm/face_age10_pareto_20261204'), C2=PREVIOUS,
               C3=Path('/dev/shm/face_age10_pareto_20261204'))
read,write,pin,verify,sha=stock.read,stock.write,stock.pin,stock.verified,stock.sha
ARMS = stock.ARMS


def run_env(gpu):
    env = parent_env(gpu)
    crumbs = (OUT,DIRECT_ROOT,PREVIOUS,Path('/dev/shm/face_cold_overlap_20261204'))
    env['PYTHONPATH'] = os.pathsep.join((*map(str,crumbs),env['PYTHONPATH']))
    return env


def source(direction,dest,variant):
    assert variant=='BROADCAST'
    return [region.SOURCE_PYTHON,'-u',str(OUT/'a800_face_checkpoint_text_graph.py'),'extract',
            'DIRECT_GRAPH',direction,region.WATCH[direction],str(dest)]


stock.environment = run_env
stock.source_args = source


def launch_direction(direction,gpu):
    guard = original.raw.gaze.generation_guard()
    begin = perf_counter()
    source = OUT/'COMPONENT.json'
    assert read(source)['promote'] and read(source)['exact']
    reference = history[direction]/'cold'/'units'/direction/'F25'
    assert not read(reference/'sealed.json')['teacher']['cache_hits']
    snapshot = original.raw.cold.snapshot()
    assert not snapshot[gpu]['jobs'] and int(snapshot[gpu]['memory.free'])>=45*1024
    admission = original.COLD/f'admission_{direction}.json'
    write(admission,dict(gpu=gpu,resources=snapshot[gpu],policy=pin(OUT/'PROTOCOL.md'),
                         reference=pin(reference/'sealed.json')))
    units = {name:original.run_arm(direction,name,gpu) for name in ARMS}
    tasks = [verify(verify(ref)['receipt'])['task'] for ref in units.values()]
    assert not guard
    seal = original.COLD/f'before_GT_{direction}.json'
    write(seal,dict(units=units,tasks=tasks,GT_open_attempts=0,wall=perf_counter()-begin,
                    sources=dict(map(pin,(admission,source,OUT/'PROTOCOL.md',Path(__file__))))))
    print('PREDICTIONS SEALED',direction,flush=True)


def evaluate(direction):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    path = original.COLD/f'before_GT_{direction}.json'
    seal = read(path)
    assert not seal['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in seal['sources'].items())
    outcome = evaluate_many(seal['tasks'],max_workers=10,use_cache=False)
    observations = {}
    expected_source = PREVIOUS/'source_pairs'/direction/'REUSE'/'data'/'sealed.json'
    reference = read(expected_source)
    for name,ref in seal['units'].items():
        wall = verify(ref)
        current = verify(wall['receipt'])
        ancient = history[direction]/'cold'/'units'/direction/name
        historic = read(ancient/'sealed.json')
        equality = stock.compare(current,historic,name)
        old_score,_,old_error = stock.cold.result([historic['task']])
        score,_,error = stock.cold.result([current['task']])
        assert old_error==error==0 and not current['GT_open_attempts'] and not current['teacher']['cache_hits']
        source_seal = verify(wall['source'])
        equality.update(source=source_seal['hashes']==reference['hashes'],
                        official=score==old_score, teacher=current['teacher']['teacher_weight_sha256']==
                          historic['teacher']['teacher_weight_sha256'])
        f=Path(current['task']['folder'])/'official_completion.json'
        loc=read(f)
        assert loc['prediction_seal_sha256']==sha(f.parent/'predictions_seal.json')
        assert loc['detailed_sha256']==sha(f.parent/'results/pedestrian_detailed.csv')
        observations[name]=dict(wall=wall,equality=equality,score=score,historical=old_score,
                                fit=current.get('optimizer'),cost=current['cost'],official=pin(f),
                                closure=current['observed']['adapt_and_emit_sec']+
                                current['readout']['hold_seconds'] if name in ARMS[:3] else None)
    ratio={a:{b:observations[b]['wall']['wall_seconds']/observations[a]['wall']['wall_seconds']
              for b in ARMS[3:]} for a in ARMS[:3]}
    exact=all(all(v['equality'].values()) for v in observations.values())
    speed=all(all(r>=2. for r in row.values()) for row in ratio.values())
    closure=all(observations[a]['closure']<4. for a in ARMS[:3])
    budget=all(observations[b]['fit']['steps']==4800 and observations[b]['fit']['width']==9352 for b in ARMS[3:])
    passed=exact and speed and closure and budget
    write(OUT/f'COLD_{direction}.json',dict(rows=observations,ratios=ratio,direction=direction,
           exact=exact,speed=speed,closure=closure,budget=budget,passed=passed,source=pin(path),
           evaluation=outcome,exact_recompute_error=0.))
    print('OFFICIAL COLD',direction,exact,ratio,passed,flush=True)
    assert exact and budget


def suite(selector):
    source = OUT/'COMPONENT.json'
    if not read(source)['promote']:
        print('COLD GATE CLOSED',read(source)['c2_average_saved'],flush=True)
        return
    if selector=='C2':
        launch_direction('C2','0')
        evaluate('C2')
    else:
        if not read(OUT/'COLD_C2.json')['passed']:
            print('C2 COLD GATE CLOSED',flush=True)
            return
        directions={'C1':'2','C3':'5'}
        with ThreadPoolExecutor(len(directions)) as pool:
            list(pool.map(lambda d:launch_direction(d,directions[d]),directions))
        for d in directions:
            evaluate(d)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('suite','arm','appearance'))
    parser.add_argument('direction',choices=('C1','C2','C3','other'))
    parser.add_argument('mode',nargs='?')
    args = parser.parse_args()
    if args.stage=='suite':
        suite(args.direction)
    else:
        getattr(original,args.stage)(args.direction,args.mode)
