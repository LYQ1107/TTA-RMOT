"""Test if same-identity part binding justifies additional output count on a causal stream."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from scripts.a800_face_chromatic import (OUT as PREVIOUS,ChromaticGaze,MeasuredQueries,Reader,cases,source,sample,
    read,file_sha,atomic_json,generation_guard,stream,FEATURES,mask_from_seal,subset_metadata,seal_mask,verify_predictions,PAIRS)
from scripts.a800_face_chromatic_onpolicy import PhysicalReaderWithOriginalActions
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table,ci

OUT=PREVIOUS.parent/'face_binding_count_20261201'


def excess(upper,lower):
    """Sum of diagonal minima minus the exact mean sum after all off-diagonal pairings."""
    n=len(lower)
    if n<2:return 0.
    sorted_lower=np.sort(lower)
    cum=np.r_[0.,np.cumsum(sorted_lower)]
    k=np.searchsorted(sorted_lower,upper)
    total=(cum[k]+(n-k)*upper).sum()
    diagonal=np.minimum(upper,lower).sum()
    return max(0.,float((n*diagonal-total)/(n-1)))


class BindingRules(MeasuredQueries):
    def __init__(self,texts):
        super().__init__(texts)
        self.single=MeasuredQueries([])
        self.parts=sorted({r for rs in self.dims if len(rs)==2 for r in rs})
        self.single.dims=[[r] for r in self.parts]
        self.single.unique=set(self.parts)
        self.dual={q:tuple(self.parts.index(r) for r in rs) for q,rs in enumerate(self.dims) if len(rs)==2}
        self.eligible=np.zeros(len(self.dims),bool)
        self.eligible[list(self.dual)]=True

    def values(self,hist):
        scores,ok=super().values(hist)
        region,valid=self.single.values(hist)
        self.limit=np.zeros(len(self.dims),int)
        for q,(a,b) in self.dual.items():
            use=valid[a]&valid[b]
            self.limit[q]=int(np.floor(excess(region[a,use],region[b,use])+.5))
        return scores,ok


class BindingReadout:
    def __init__(self,texts,*args,**kwargs):
        super().__init__(texts,*args,**kwargs)
        self.rules=BindingRules(texts)
        self.effect=Counter()

    def emit(self,margin,pred):
        color=super().emit(margin,pred)
        n=(color>0).sum(1)
        old=(self.readouts['BASE']>0).sum(1)
        dv=np.where(self.rules.eligible,np.maximum(0,n-old),0)
        keep=np.minimum(dv,self.rules.limit)
        self.effect.update(attempted=int(dv.sum()),permitted=int(keep.sum()),frames_affected=int(np.any(dv>keep)))
        self.readouts={'COLOR':color,'BASE':self.readouts['BASE'],'NO_EXPAND':color-dv[:,None]}
        return color-(dv-keep)[:,None]


class OldActions(BindingReadout,PhysicalReaderWithOriginalActions):pass
class NewActions(BindingReadout,ChromaticGaze):pass


def unit(args):
    case,arm=args
    torch.set_num_threads(1)
    guard=generation_guard();p,v=case['pair'],case['evaluated_video']
    prior=PREVIOUS/arm/p/v
    old=read(prior/'sealed.json')
    folder=OUT/arm/p/v;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'sealed.json').is_file():
        s=read(folder/'sealed.json')
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        return str(folder),file_sha(folder/'sealed.json')
    origin=source(case) if arm=='replay' else prior
    journal=origin/'answers.jsonl';h=file_sha(journal)
    assert h==(old['input_answers_sha'] if arm=='replay' else old['files']['answers.jsonl'])
    rows=[json.loads(line) for line in journal.read_text().splitlines()]
    assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in rows)
    reader=Reader(case);hold=[];extra={}
    def build(*args):
        cls=OldActions if arm=='replay' else NewActions
        model=cls(*args,reader=reader,batches=None);hold.append(model);return model
    z,new,stats=stream(case,None,folder,journal=rows,ranker_class=build,external_budget=False,feature_root=FEATURES,extra_readouts=extra)
    assert not guard and not new and stats['actual_calls']==len(rows)
    md=subset_metadata(case['target'],v)
    for name in ('BASE','COLOR'):
        np.testing.assert_array_equal(extra[name]>0,mask_from_seal(prior/name,md))
    tasks=[next(t for t in old['tasks'] if t['method']=='COLOR')]
    for name,sc in [('NO_EXPAND',extra['NO_EXPAND']),('COUNT_BIND',z)]:
        ref=extra['COLOR'] if np.array_equal(sc>0,extra['COLOR']>0) else None
        if ref is None:
            dst=folder/name;dst.mkdir(exist_ok=True)
            seal_mask(dst,md,(sc>0).ravel(),target=case['target'],model=PAIRS[p][0],method=name,GT_open_attempts=0)
        else:dst=prior/'COLOR'
        tasks.append(dict(pair=p,video=v,method=name,folder=str(dst)))
    atomic_json(folder/'sealed.json',dict(tasks=tasks,GT_open_attempts=len(guard),calls=len(rows),new=0,
        stats=stats,changes=hold[0].effect,original_journal=h,previous=file_sha(prior/'sealed.json')))
    return str(folder),file_sha(folder/'sealed.json')


def report():
    from scripts.a800_face_raw_comparisons import full_metrics
    from scripts.a800_face_stream25_report import official,hota
    from scripts.a800_face_identity_witness_report import aggregates
    m=read(OUT/'before_GT.json')
    ref=read(PUBLIC/'face_chromatic_20261201.json')['results']
    out={};sections=['# 同一身份上下装结合对人数的贡献']
    for arm,prior_scope in [('replay','full'),('live','pilot')]:
        out[arm]={};rows=[]
        for p in sorted(ref[prior_scope]):
            units=[read(Path(k)/'sealed.json') for k in m if Path(k).parent.name==p and Path(k).parents[1].name==arm]
            units.sort(key=lambda r:r['tasks'][0]['video'])
            videos=[s['tasks'][0]['video'] for s in units]
            parents=[v.rsplit('_c',1)[0] if p in ['C3','C4'] else v for v in videos]
            ids,idx=np.unique(parents,return_inverse=True)
            boot=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,idx]
            cost=Counter()
            for s in units:cost.update(s['changes'])
            metrics={};func={}
            for key in ('COLOR','COUNT_BIND','NO_EXPAND'):
                tasks=[next(t for t in s['tasks'] if t['method']==key) for s in units]
                stats=np.stack([official([t]) for t in tasks])
                mm=full_metrics(tasks)
                assert abs(mm['HOTA']-aggregates(tasks))<1e-10
                metrics[key]=mm
                if p not in ['C2','C5'] and len(ids)>2:func[key]=hota(np.einsum('ij,jkl->ikl',boot,stats))
            r=ref[prior_scope][p]['metrics']
            assert abs(metrics['COLOR']['HOTA']-r[arm+'/COLOR']['HOTA'])<1e-10
            cis={k:np.percentile(func['COUNT_BIND']-func[k],[2.5,97.5]).tolist() for k in ['COLOR','NO_EXPAND'] if func}
            kd=max(r[k]['HOTA'] for k in ('SINGLE','FACE','POOLED'))
            vals=[r[arm+'/BASE']['HOTA'],*[metrics[k]['HOTA'] for k in ('COLOR','NO_EXPAND','COUNT_BIND')],kd]
            rows.append([p,*vals,ci(cis.get('COLOR')),f"{cost['permitted']}/{cost['attempted']}"])
            out[arm][p]=dict(videos=videos,calls=sum(s['calls'] for s in units),metrics=metrics,changes=cost,intervals=cis,kd=kd)
        rows.append(['六方向等权',*[mean(x) for x in zip(*(r[1:6] for r in rows))],'—','—'])
        sections.extend(['## '+('全量 148 单元，原方案真实注视' if arm=='replay' else '预定 20 单元，颜色分歧真实注视'),
            table(['方向','同问题旧读出','颜色读出','禁止双部位扩充','真实结合限幅','最强同费 KD','结合减颜色 95% CI','获准/原计划增量'],rows)])
    sections+=['人数为原方案的逐帧查询人数。颜色排序、付费问题和每批软回答相同。无新教师调用；逐个实际提问在线再生并校验，然后才暴露回复。全量与先导分别复用 14,038 与 3,204 次；所有 168 单元的颜色及原读出须逐行复现。二者在全量精度表里各自有独立的作用对照。Dataset 均为开发集，KITTI 只报点估计。',
        '[全部方向指标与两项成对比较](face_binding_count_20261201.json)']
    atomic_json(PUBLIC/'face_binding_count_20261201.json',dict(results=out,root=str(OUT),master=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_binding_count_report_20261201.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['contract','generate','evaluate','report']);mode=ap.parse_args().mode
    if mode=='contract':
        random=np.random.RandomState(19)
        for n in range(1,25):
            u,v=random.rand(2,n)
            H=np.minimum(u[:,None],v)
            expect=max(0.,H.trace()-(H.sum()-H.trace())/(n-1)) if n>1 else 0.
            assert abs(excess(u,v)-expect)<1e-12
        assert excess(np.ones(5),np.ones(5))==0 and excess(np.array([1,0]),np.array([1,0]))==1
    elif mode=='generate':
        jobs=[(c,'replay') for c in cases()]+[(c,'live') for c in sample()]
        with ProcessPoolExecutor(12) as w:master=dict(w.map(unit,jobs))
        assert len(master)==168
        atomic_json(OUT/'before_GT.json',master)
    elif mode=='evaluate':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        master=read(OUT/'before_GT.json');tasks={}
        for k,h in master.items():
            s=Path(k)/'sealed.json';assert file_sha(s)==h
            for t in read(s)['tasks']:tasks[t['folder']]=t
        atomic_json(OUT/'official_eval.json',evaluate_many(list(tasks.values()),max_workers=12))
    else:report()

