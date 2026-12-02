"""Measure both fixed-count swaps for the matched raw-image refresh runs."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import a800_face_student_refresh_joined as run
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_counts import project_framewise

NAME='face_student_refresh_countswap_20261202'
OUT=run.OUT.with_name(NAME)
join=run.join
primary=join.cold.primary
gaze=join.gaze
read,sha,write=run.read,run.sha,run.write


def replay(direction, variant, original, unit, *, source_root=None, readout=None):
    c=join.cold.benchmark_input(direction)['case']
    video,target=c['evaluated_video'],c['target']
    join.OUT=source_root if source_root is not None else run.OUT/variant
    record=join.dest_for(direction,'F25')
    with_credit=[]
    observed={}
    def factory(*args):
        agent=primary.BudgetGaze(*args,reader=gaze.Reader(c),dest=unit,tag='F25',
                                mode='FEEDBACK' if target=='SportsMOT' else 'KEEP',
                                video=video,record_order=True)
        with_credit.append(agent)
        return agent

    def run_replay(d,mode):
        assert (d,mode)==(direction,'F25')
        ledger=record/'answers.json'
        receipt=read(record/'sealed.json')
        assert sha(ledger)==receipt['answers_sha']==original['answers_sha']
        answers=read(ledger)
        _,fresh,stats=gaze.stream(c,None,unit,journal=answers,ranker_class=factory,
                                 feature_root=gaze.INPUT/'student'/direction,extra_readouts=observed,
                                 external_budget=False)
        assert not fresh and stats['actual_calls']==receipt['calls']==len(answers)
        metadata=gaze.subset_metadata(target,video)
        obs=np.asarray(metadata['videos'][video]['observations'])
        pred=primary.masks(c,metadata,answers,observed,with_credit[0])
        if readout is not None:
            pred,_=readout(metadata,video,mode,record,pred,answers)
        np.testing.assert_array_equal(pred,gaze.mask_from_seal(Path(original['task']['folder']),metadata))
        order=operational_order(observed['DEPLOY_ORDER'],pred,obs)
        np.testing.assert_array_equal(project_framewise(order,pred,obs),pred)
        return metadata,obs,pred,order

    output={}
    def keep(d,mode,*,owner=None,readout=None):
        output['value']=run_replay(d,mode)

    held=None
    if variant=='STUDENT4':
        seal=read(record/'held_margin_seal.json')
        held=Path(seal['file'])
        assert sha(held)==seal['margin_sha256'] and sha(record/'source/sealed.json')==seal['source_sha256']
    elif variant=='REFRESH':
        seal=read(record/'appearance.json')
        held=record/'held_margin.npy'
        assert sha(held)==seal['held_margin'] and sha(record/'source/sealed.json')==seal['source_sha256']
    with patch.object(join.cold,'arm',keep):
        join.arm(direction,'F25',held_margin=held)
    return output['value']


def seal_projections():
    guard=gaze.generation_guard()
    p=run.OUT/'before_GT.json'
    original=read(p)
    assert len(original['tasks'])==6 and not original['GT_open_attempts']
    all_tasks=[]
    for d,(model,target) in [(k,gaze.PAIRS[k]) for k in run.CARDS]:
        unit=OUT/d
        unit.mkdir(parents=True,exist_ok=True)
        runs={}
        for task in [x for x in original['tasks'] if x['pair']==d]:
            parent=Path(task['folder']).parent
            seal=parent/'sealed.json'
            assert sha(seal)==original['units'][str(parent)]
            runs[task['method']]=replay(d,task['method'],read(seal),unit)
        m,o,dense,order_a=runs['DENSE']
        _,os,sparse,order_b=runs['STUDENT4']
        np.testing.assert_array_equal(o,os)
        video=next(iter(m['videos']))
        for name,pred,count_from in [('S_at_D',project_framewise(order_b,dense,o),dense),
                                     ('D_at_S',project_framewise(order_a,sparse,o),sparse)]:
            for ix in gaze.by_frame(o).values():
                np.testing.assert_array_equal(pred[:,ix].sum(1),count_from[:,ix].sum(1))
            f=unit/name
            gaze.seal_mask(f,m,pred.ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
            all_tasks.append(dict(pair=d,video=video,method=name,folder=str(f)))
    assert len(all_tasks)==6 and not guard
    finish_seal(all_tasks,sha(p))


def finish_seal(tasks,source):
    units={}
    for task in tasks:
        parent=Path(task['folder'])
        gaze.verify_predictions(parent)
        seal=parent/'sealed.json'
        write(seal,dict(task=task,predictions_sha256=sha(parent/'predictions_seal.json'),GT_open_attempts=0))
        units[str(parent)]=sha(seal)
    assert len(units)==len(tasks)==6
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,source_sha256=source,GT_open_attempts=0))


def evaluate():
    p=OUT/'before_GT.json'
    x=read(p)
    assert x['source_sha256']==sha(run.OUT/'before_GT.json') and not x['GT_open_attempts']
    official=gaze.official_part(p,OUT/'official.json')['official']
    originals=read(primary.PUBLIC/(run.NAME+'.json'))
    assert originals['seal']==x['source_sha256']
    metric={}
    rows=[]
    for d,baseline in originals['results'].items():
        c={k:v['metrics'] for k,v in baseline.items()}
        for t in x['tasks']:
            if t['pair']==d:
                m,_,error=join.cold.result([t])
                assert error<=1e-9
                c[t['method']]=m
        h={k:m['HOTA'] for k,m in c.items()}
        rows.append([d,h['DENSE'],h['S_at_D'],h['S_at_D']-h['DENSE'],
                     h['D_at_S'],h['STUDENT4'],h['STUDENT4']-h['D_at_S']])
        metric[d]=c
    write(primary.PUBLIC/(NAME+'.json'),dict(seal=sha(p),official=official,metrics=metric))
    (primary.PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 学生刷新收益的双向同人数投影',
        '完整复现原六条因果轨迹及真实教师账本。只在同一句、同帧用另一臂的预测人数，固定候选框和 ID。'
        '原人数下各自排序逐行复现原名单。所有新预测先无 GT 封存再独立官评。',
        table(['方向','DENSE','刷新排序与稠密人数','同稠密人数差','稠密排序与刷新人数','STUDENT4','同刷新人数差'],rows),
        '两臂的排序差仍包含不同源分、选题和同一冻结教师的新答复。固定人数用来判断增益能否独立于人数保留。'
        '此次新增教师和 GPU 均为零。三个视频属于开发集。',
        '[原图试验](face_student_refresh_joined_20261202.md) · [真实问答与固定匹配归因](face_student_refresh_attribution_20261202.md)'
    ))+'\n',encoding='utf-8')


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('seal_projections','evaluate'))
    globals()[p.parse_args().phase]()


if __name__=='__main__':
    main()
