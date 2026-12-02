"""Exact causal reuse in the complete cold-start comparison, across both baselines."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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

NAME = 'face_causal_raw_reuse_20261202'
MODULE = 'scripts.a800_face_raw_reuse'
joined, cold, gaze = canonical.joined, canonical.cold, canonical.gaze
read, write, sha = canonical.read, canonical.write, canonical.sha
OUT = canonical.OUT.with_name(NAME)


class IncrementalTeacher(visual.PeripheralFovealTeacher):
    def __init__(self, root, videos, cache_path, **kwargs):
        super().__init__(root, [], cache_path, **kwargs)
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


def arm(direction,mode):
    with (patch.object(visual,'PeripheralFovealTeacher',IncrementalTeacher),
          patch.object(cold.kd,'PeripheralFovealTeacher',IncrementalTeacher),
          patch.object(cold.kd,'PairedViews',SingleCropIndex())):
        joined.arm(direction,mode)


def launch():
    guard=gaze.generation_guard()
    assert read(OUT/'contract.json')['cpu_single_crop_parity']>=24
    path=OUT/'admission.json'
    cards=read(canonical.OUT/'admission.json')['cards']
    if not path.exists():
        s=cold.snapshot()
        assert all(cold.admitted(s[g]) for g in cards.values())
        write(path,dict(cards=cards,snapshot=s,plan=sha(cold.primary.OUT/'plan.json')))
    card=read(path)
    assert card['cards']==cards
    jobs=list(enumerate((d,cards[d]) for d,v in cold.WATCH))
    def start(job):
        return joined.run_video(job,module=MODULE,source_args=('--reuse-language','--graph-decode'))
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
    old=read(cold.primary.PUBLIC/(canonical.BASE_NAME+'.json'))
    dest=cold.primary.PUBLIC/NAME
    current=read(dest.with_suffix('.json'))
    rows=[]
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
            if mode not in cold.primary.TAGS:
                assert x['receipt']['optimizer']['steps']==4800 and x['receipt']['optimizer']['width']==9352
            equality[f'{d}/{mode}']=dict(exact_answers=same,exact_predictions=exact,source_sha256=sha(source_path))
            b,c=a['wall']['wall_seconds'],x['wall']['wall_seconds']
            rows.append([d,mode,b,c,b/c,x['metrics']['HOTA']-a['metrics']['HOTA'],same,exact])
    text=dest.with_suffix('.md').read_text(encoding='utf-8')
    text+='\n## 原基准逐臂核对\n\n'+table(['方向','配置','原秒','现秒','优化倍率','HOTA 差','问答精确','预测精确'],rows)
    text+='\n\n所有臂共用同一源前端优化，两个满额对照各自启用了同一增量索引。三段均为 DEV。 [事前登记](face_causal_raw_reuse_20261202_PROTOCOL.md)\n'
    dest.with_suffix('.md').write_text(text,encoding='utf-8')
    write(dest.with_suffix('.json'),dict(current,equivalence=equality,comparison=rows))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','report','appearance','arm'))
    p.add_argument('direction',nargs='?')
    p.add_argument('mode',nargs='?')
    a=p.parse_args()
    with patch.object(joined,'OUT',OUT), patch.object(joined,'NAME',NAME):
        if a.phase=='appearance':
            canonical.appearance(a.direction,a.mode)
        elif a.phase=='arm':
            arm(a.direction,a.mode)
        else:
            globals()[a.phase]()
