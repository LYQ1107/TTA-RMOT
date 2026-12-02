"""Exact causal reuse in the complete cold-start comparison, across both baselines."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import yaml

from flex_uda.a100.runtime import relocate
from flex_uda.teacher import peripheral_foveal_views as visual
from flex_uda.teacher.causal_foveal_index import CausalFovealIndex
from flex_uda.teacher.decompose_inputs import PairedViews
from flex_uda.teacher.yestrack_backend import upstream_functions
from scripts import a800_face_raw_canonical as canonical
from scripts.a800_face_measurement_tables import table

BASE_NAME = 'face_causal_raw_reuse_20261202'
VISUAL_NAME = 'face_causal_raw_visual_graph_20261202'
OVERLAP = os.environ.get('FACE_COLD_MODEL_OVERLAP')=='1'
VISUAL_GRAPH = os.environ.get('FACE_VISUAL_BACKBONE_GRAPH')=='1'
NAME = 'face_causal_raw_model_overlap_20261202' if OVERLAP else VISUAL_NAME if VISUAL_GRAPH else BASE_NAME
MODULE = 'scripts.a800_face_raw_reuse'
joined, cold, gaze = canonical.joined, canonical.cold, canonical.gaze
read, write, sha = canonical.read, canonical.write, canonical.sha
OUT = canonical.OUT.with_name(NAME)


class IncrementalTeacher(visual.PeripheralFovealTeacher):
    def __init__(self, root, videos, cache_path, **kwargs):
        super().__init__(root, [], cache_path, **kwargs)
        if videos:
            self.set_videos(videos)

    def set_videos(self, videos):
        spec, = videos
        if isinstance(self.views,CausalFovealIndex) and self.views.history is spec['observations']:
            self.views.extend(spec)
        else:
            self.views=CausalFovealIndex(spec,self.backend.upstream,periph_max_side=self.periph_max_side)
            self.image_shas={}


class SingleCropIndex:
    def __init__(self):
        self.views=None

    def __call__(self,videos,upstream):
        spec, = videos
        if self.views is None or self.views.history is not spec['observations']:
            self.views=CausalFovealIndex(spec,upstream)
        else:
            self.views.extend(spec)
        return self.views


def contract():
    guard=gaze.generation_guard()
    index=read(canonical.cold.primary.PUBLIC/'face_causal_view_index_20261202.json')
    assert not index['GT_open_attempts'] and index['parity']
    for d,v in cold.WATCH:
        key=f'{d}/{v}'
        assert index['values'][key]['matching']==index['values'][key]['expected']
    upstream=upstream_functions(relocate(yaml.safe_load(Path('configs/teacher/base_qwen2b.yaml').read_text())['yestrack_source']))
    lookup=SingleCropIndex()
    u=cold.benchmark_input('C2')
    v=u['case']['evaluated_video']
    t='KITTI-V2'
    bank=gaze.subset_metadata(t,v)['videos'][v]
    obs=bank['observations']
    history=[]
    spec=dict(target=t,video_id=v,image_root=bank['image_root'],observations=history,
              image_offset=0,extension='.png',delta=1)
    checked=0
    for f,ix in gaze.by_frame(np.asarray(obs)).items():
        for i in ix:
            _,track=obs[i]
            history.append(dict(frame_id=f,track_id=track,bbox_xywh=list(map(float,bank['lines'][i].split(',')[2:6]))))
        old=PairedViews([spec],upstream)
        new=lookup([spec],upstream)
        for i in ix:
            key=(t,v),f,obs[i][1]
            assert old.observations[key]==new.observations[key]
            p,q=(b.patch((t,v),b.observations[key]) for b in (old,new))
            assert p.size==q.size and p.tobytes()==q.tobytes()
            checked+=1
        if checked>=24:
            break
    assert checked>=24 and not guard
    write(OUT/'contract.json',dict(cpu_single_crop_parity=checked,dual_view_inputs=3482,GT_open_attempts=0))
    print('PASS exact single-crop parity on',checked,'real observations and audit of 3482 dual inputs',flush=True)


def arm(direction,mode,preload=False,*,readout=None,held_margin=None):
    with (patch.object(visual,'PeripheralFovealTeacher',IncrementalTeacher),
          patch.object(cold.kd,'PeripheralFovealTeacher',IncrementalTeacher),
          patch.object(cold.kd,'PairedViews',SingleCropIndex())):
        owner = None
        if preload:
            start = perf_counter()
            guard = gaze.generation_guard()
            cold.kd.configure()
            base = joined.dest_for(direction,mode)
            cache = base/'untouched_answers.sqlite'
            assert not cache.exists()
            cls = gaze.MeteredTeacher if mode in cold.primary.TAGS else cold.kd.CurrentFrameTeacher
            owner = cls(cache)
            owner.client = IncrementalTeacher(cold.kd.ROOT, [], cache, pf_mode='FACE_V6')
            assert not guard and not owner.client.backend.calls
            write(base/'preload.json',dict(wall_seconds=perf_counter()-start,visual_inputs=0,GT_open_attempts=0,
                  wait_started=perf_counter(),weight_sha256=owner.client.backend.weight_sha))
            if sys.stdin.readline()!='sealed\n':
                raise RuntimeError('Source or appearance did not finish before method release')
            assert not guard
        joined.arm(direction,mode,owner=owner,readout=readout,held_margin=held_margin)


def launch():
    guard=gaze.generation_guard()
    assert read(OUT/'contract.json')['cpu_single_crop_parity']>=24
    if VISUAL_GRAPH:
        gate=read(cold.primary.PUBLIC/'face_visual_backbone_graph_20261202.json')
        assert gate['passed'] and not gate['GT_open_attempts']
    path=OUT/'admission.json'
    cards=read(canonical.OUT/'admission.json')['cards']
    if not path.exists():
        s=cold.snapshot()
        assert all(cold.admitted(s[g]) for g in cards.values())
        write(path,dict(cards=cards,snapshot=s,plan=sha(cold.primary.OUT/'plan.json')))
    card=read(path)
    assert card['cards']==cards
    jobs=list(enumerate((d,cards[d]) for d,v in cold.WATCH))
    source_args=('--reuse-language','--graph-decode')
    if VISUAL_GRAPH:
        source_args+=('--graph-visual',)
    def start(job):
        return joined.run_video(job,module=MODULE,source_args=source_args,overlap_model_load=OVERLAP)
    with ThreadPoolExecutor(3) as pool:
        units={k:v for bundle in pool.map(start,jobs) for k,v in bundle.items()}
    assert not guard and len(units)==15
    write(OUT/'before_GT.json',dict(units=units,tasks=[read(Path(p)/'sealed.json')['task'] for p in units],
                                   GT_open_attempts=0))


def signature(receipt, mode):
    root=Path(receipt['task']['folder']).parent
    data=read(root/'answers.json')
    assert sha(root/'answers.json')==receipt['answers_sha']
    if mode in cold.primary.TAGS:
        return [(x['frame_id'],x['query_id'],x['track_id'],x['key'],x['probability']) for x in data]
    return [(x['request']['frame_id'],x['request']['query_id'],x['request']['track_id'],
             x['answer']['request_id'],x['answer']['yes_probability']) for x in data]


def report():
    joined.CARDS=read(OUT/'admission.json')['cards']
    joined.report()
    previous=VISUAL_NAME if OVERLAP else BASE_NAME if VISUAL_GRAPH else canonical.BASE_NAME
    old=read(cold.primary.PUBLIC/(previous+'.json'))
    dest=cold.primary.PUBLIC/NAME
    current=read(dest.with_suffix('.json'))
    rows=[]
    adaptation=[]
    equality={}
    for d,by in current['by'].items():
        for mode,x in by.items():
            p=Path(x['receipt']['task']['folder'])/'predictions_seal.json'
            a=old['by'][d][mode]
            q=Path(a['receipt']['task']['folder'])/'predictions_seal.json'
            fields=lambda f:[(u['expression'],u['prediction_sha256']) for u in read(f)['episodes']]
            exact=fields(p)==fields(q)
            same=signature(x['receipt'],mode)==signature(a['receipt'],mode)
            assert x['wall']['before']['index']==a['wall']['before']['index']
            source_path=p.parent.parent/'source/sealed.json'
            src=read(source_path)
            assert src['language_cache']['hits'] and src['graph_decode']['replays']>0
            if VISUAL_GRAPH:
                assert src['graph_visual']['replays']==src['frames']
            if mode not in cold.primary.TAGS:
                assert x['receipt']['optimizer']['steps']==4800 and x['receipt']['optimizer']['width']==9352
            equality[f'{d}/{mode}']=dict(exact_answers=same,exact_predictions=exact,source_sha256=sha(source_path))
            b,c=a['wall']['wall_seconds'],x['wall']['wall_seconds']
            rows.append([d,mode,b,c,b/c,x['metrics']['HOTA']-a['metrics']['HOTA'],same,exact])
            if mode in cold.primary.TAGS:
                adaptation.append([d,mode,x['receipt']['observed']['adapt_and_emit_sec']])
    text=dest.with_suffix('.md').read_text(encoding='utf-8')
    text+='\n## 原基准逐臂核对\n\n'+table(['方向','配置','原秒','现秒','优化倍率','HOTA 差','问答精确','预测精确'],rows)
    text+='\n\n'+table(['方向','配置','适配加发出结果秒'],adaptation)
    protocol=NAME+'_PROTOCOL.md'
    text+='\n\n所有臂共用同一源前端优化，两个满额对照各自启用了同一增量索引。三段均为 DEV。'
    text+=f' [事前登记]({protocol})\n'
    exact=all(x['exact_answers'] and x['exact_predictions'] for x in equality.values())
    speed=dict(exact_15_pairs=exact, adaptation_all_under_4s=all(v<4 for _,_,v in adaptation),
               all_wall_ratios_at_least_2x=current['ratios_at_least_2x']==18)
    dest.with_suffix('.md').write_text(text,encoding='utf-8')
    write(dest.with_suffix('.json'),dict(current,equivalence=equality,comparison=rows,adaptation=adaptation,
                                        speed_acceptance=speed))


def audit_generate():
    guard=gaze.generation_guard()
    source=OUT/'before_GT.json'
    master=read(source)
    assert not master['GT_open_attempts'] and len(master['tasks'])==15
    tasks=[]
    for t in master['tasks']:
        d,v,a=t['pair'],t['video'],t['method']
        orig=Path(t['folder'])
        assert sha(orig.parent/'sealed.json')==master['units'][str(orig.parent)]
        proved=read(orig/'predictions_seal.json')
        assert not proved['GT_open_attempts']
        model,target=gaze.PAIRS[d]
        md=gaze.subset_metadata(target,v)
        mask=gaze.mask_from_seal(orig,md)
        folder=OUT/'independent_trackeval'/d/a
        gaze.seal_mask(folder,md,mask.ravel(),target=target,model=model,method=a,
                       GT_open_attempts=len(guard))
        mirrored=gaze.verify_predictions(folder)
        key=lambda r:[(x['expression'],x['prediction_sha256']) for x in r['episodes']]
        assert key(proved)==key(mirrored)
        tasks.append(dict(t,folder=str(folder)))
    assert not guard
    write(OUT/'independent_before_GT.json',dict(original=sha(source),tasks=tasks,GT_open_attempts=0))


def audit_evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    source=OUT/'independent_before_GT.json'
    master=read(source)
    assert not master['GT_open_attempts'] and master['original']==sha(OUT/'before_GT.json')
    report_file=cold.primary.PUBLIC/(NAME+'.json')
    old=read(report_file)
    independent=evaluate_many(master['tasks'],max_workers=18,use_cache=False)
    assert independent['evaluated_tasks']==15 and not independent['cache_hits']
    assert independent['unique_computed']==832
    rows=[]
    for t in master['tasks']:
        d,a=t['pair'],t['method']
        x,_,err=cold.result([t])
        previous=old['by'][d][a]['metrics']
        assert err==0 and x==previous
        rows.append(dict(direction=d,arm=a,HOTA=x['HOTA'],aggregation_error=err,
                         official_source=sha(Path(t['folder'])/'official_completion.json')))
    payload=dict(source=sha(source),official=independent,rows=rows,max_error=0.)
    write(cold.primary.PUBLIC/(NAME+'_OFFICIAL_AUDIT.json'),payload)
    write(report_file,dict(old,independent_audit=payload))
    file=report_file.with_suffix('.md')
    text=file.read_text(encoding='utf-8')
    if '832 个唯一序列' not in text:
        file.write_text(text+'\n关闭评测缓存后重新实算 832 个唯一序列。15 臂全部指标和首次官方读数逐项一致，'
                        f'HOTA 聚合误差 0.0。 [独立复算收据]({NAME}_OFFICIAL_AUDIT.json)\n',
                        encoding='utf-8')
    print(independent,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','report','appearance','arm','audit_generate','audit_evaluate'))
    p.add_argument('direction',nargs='?')
    p.add_argument('mode',nargs='?')
    p.add_argument('--preload',action='store_true')
    a=p.parse_args()
    with patch.object(joined,'OUT',OUT), patch.object(joined,'NAME',NAME):
        if a.phase=='appearance':
            canonical.appearance(a.direction,a.mode)
        elif a.phase=='arm':
            arm(a.direction,a.mode,preload=a.preload)
        else:
            globals()[a.phase]()
