"""Measure actual renderer grids and shared text token counts without loading Qwen weights."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace, MethodType

import numpy as np

from scripts import a800_face_wide_matched_uniform_plan as plan
from scripts import a800_face_wide_query_live as live
from scripts import a800_face_shared_query_tree as core
from scripts.a800_face_measurement_tables import table

NAME = plan.NAME+'_COST'
OUT = Path('/dev/shm')/NAME
ROOT = Path(__file__).resolve().parents[1]
read,write,sha = plan.read,plan.write,plan.sha
worker_context = None


def context():
    global worker_context
    if worker_context is None:
        import cv2
        import yaml
        from transformers import AutoProcessor
        from flex_uda.a100.runtime import relocate
        from flex_uda.teacher.yestrack_backend import upstream_functions
        from flex_uda.teacher import peripheral_foveal_views as views

        cv2.setNumThreads(1)
        config = yaml.safe_load((ROOT/'configs/teacher/base_qwen2b.yaml').read_text())
        settings = yaml.safe_load((ROOT/'configs/teacher/prompts_v1.yaml').read_text())
        upstream = upstream_functions(relocate(config['yestrack_source']))
        processor = AutoProcessor.from_pretrained(str(ROOT/'assets/teacher_Qwen3-VL-2B-Instruct'),
                                                   local_files_only=True)
        fake_backend = SimpleNamespace(upstream=upstream,weight_sha=views.EXPECTED_WEIGHT_SHA)
        worker_context = processor,settings,fake_backend,views,{}
    return worker_context


def image_spans(images,processor,cache):
    key = tuple((im.mode,im.size) for im in images)
    if key not in cache:
        data = processor.image_processor(images=images,return_tensors='pt')
        grid = data['image_grid_thw']
        cache[key] = [int(row.prod())//processor.image_processor.merge_size**2 for row in grid]
    return cache[key]


def text_work(images,prompts,spans,processor):
    tags = [core.joint.ref.chat(processor,images,p) for p in prompts]
    expanded = []
    token = processor.image_token
    for line in tags:
        fragments = line.split(token)
        assert len(fragments)==len(spans)+1
        expanded.append(fragments[0]+''.join(token*n+s for n,s in zip(spans,fragments[1:],strict=True)))
    ids = processor.tokenizer(expanded,add_special_tokens=False)['input_ids']
    common = core.joint.ref.common(ids)
    visual = sum(spans)
    assert ids[0][:common].count(processor.tokenizer.convert_tokens_to_ids(token))==visual
    nodes,_,_,_ = core.tree(ids,common)
    return len(nodes)-visual


def audit(item):
    from flex_uda.teacher.causal_foveal_index import CausalFovealIndex

    guard = plan.gaze.generation_guard()
    start = perf_counter()
    name,pin = item
    path = Path(name)
    row = read(path)
    assert sha(path)==pin and not row['GT_open_attempts']
    d,v = row['key'].split('/')
    s,h = row['source']
    source = Path(s)
    assert sha(source)==h and not read(source)['GT_open_attempts']
    prior = plan.LIVE/'plans'/d/(v+'.json')
    assert sha(prior)==read(source)['plan']
    p = read(prior)
    assert all(sha(Path(f))==h for f,h in (p[k] for k in ('book','src','scope')))
    z = read(Path(p['src'][0]))
    book = read(Path(p['book'][0]))
    _,_,_,target,metadata,obs,_,_ = plan.clock.archive.bank(z['unit'])
    origin_scope = Path(p['scope'][0])
    addresses = origin_scope.with_name('addresses.json')
    assert sha(addresses)==read(origin_scope)['address']
    peers = dict(read(addresses))
    video = metadata['videos'][v]
    boxes = np.array([x.split(',')[2:6] for x in video['lines']],float)
    history = []
    spec = dict(target=target,video_id=v,image_root=video['image_root'],observations=history,image_offset=0,
                extension='.jpg' if target=='SportsMOT' else '.png',
                delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    processor,prompts,backend,views,cache = context()
    index = CausalFovealIndex(spec,backend.upstream)
    fake = SimpleNamespace(views=index,backend=backend,prompts=prompts,image_shas={},pf_mode='FACE_V6',
                           _code_sha=sha(Path(views.__file__)),
                           _orig_code_sha=sha(ROOT/'flex_uda/teacher/decompose_inputs.py'))
    fake.prepare = MethodType(views.PeripheralFovealTeacher.prepare,fake)
    stats = Counter()
    old_cursor = 0
    for i,(standard,randomized) in enumerate(zip(z['paid'],row['slots'],strict=True)):
        t,q,k,view,_ = standard
        t1,q1,k1,view1,other = randomized
        assert t==t1 and view==view1
        end = np.searchsorted(obs[:,0],t,side='right')
        if end!=old_cursor:
            history.extend(dict(frame_id=int(f),track_id=int(tr),bbox_xywh=b.tolist())
                           for (f,tr),b in zip(obs[old_cursor:end],boxes[old_cursor:end],strict=True))
            index.extend(spec)
            old_cursor = end
        f,old_images,old_text,old_meta = plan.clock.prepare_for(fake,metadata,v,target,t,k,view,q)
        assert f==book[i]['key'] and old_meta['clip']['causal_frames']==book[i]['causal_frames']
        _,new_images,new_text,new_meta = plan.clock.prepare_for(fake,metadata,v,target,t,k1,view,q1)
        size = index.frame((target,v),t)[0].size
        current = metadata['episodes']
        standard_questions = [old_text]+[live.prompt_for(old_meta,current[j],size,prompts['official_single'])[1]
                                         for j in peers.get(i,())]
        candidate_questions = [new_text]+[live.prompt_for(new_meta,current[j],size,prompts['official_single'])[1]
                                          for j in other]
        before = image_spans(old_images,processor,cache)
        after = image_spans(new_images,processor,cache)
        stats.update(roots=1,questions=len(standard_questions),random_questions=len(candidate_questions),
                     original_visual=sum(before),random_visual=sum(after),exact_slots=int(before==after),
                     original_tree_text=text_work(old_images,standard_questions,before,processor),
                     random_tree_text=text_work(new_images,candidate_questions,after,processor))
    assert not guard and stats['original_visual']==row['stats']['tokens_reference']
    assert stats['questions']==stats['random_questions']==row['stats']['answers']
    result = OUT/d/(v+'.json')
    write(result,dict(key=row['key'],source=item,stats=stats,wall=perf_counter()-start,GT_open_attempts=0))
    return str(result),sha(result)


def run():
    guard = plan.gaze.generation_guard()
    start = perf_counter()
    source = plan.OUT/'plan.json'
    manifest = read(source)
    assert not manifest['GT_open_attempts'] and len(manifest['units'])==148
    with ProcessPoolExecutor(6) as executor:
        records = dict(executor.map(audit,manifest['units'].items()))
    counts = defaultdict(Counter)
    for file,h in records.items():
        assert sha(Path(file))==h
        row = read(Path(file))
        counts[row['key'].split('/')[0]].update(row['stats'])
    assert not guard and len(records)==148
    assert sum(r['roots'] for r in counts.values())==14038
    exact = all(r['exact_slots']==r['roots'] for r in counts.values())
    write(OUT/'sealed.json',dict(units=records,counts=counts,source=sha(source),exact_visual=exact,
                                 GT_open_attempts=0,seconds=perf_counter()-start))
    report()
    print('MATCHED TOKEN AUDIT',exact,dict(counts),flush=True)


def report():
    proof = OUT/'sealed.json'
    receipt = read(proof)
    counts = receipt['counts']
    assert len(receipt['units'])==148 and not receipt['GT_open_attempts']
    for path,pin in receipt['units'].items():
        assert sha(Path(path))==pin
        data = read(Path(path))
        origin,pin = read(Path(data['source'][0]))['source']
        assert sha(Path(origin))==pin and not data['GT_open_attempts']
        assert data['stats']['original_tree_text']==read(Path(origin))['cost']['language']
    original = sum(x['original_tree_text'] for x in counts.values())
    randomized = sum(x['random_tree_text'] for x in counts.values())
    visual = sum(x['original_visual'] for x in counts.values())
    exact = sum(x['exact_slots'] for x in counts.values())
    slots = sum(x['roots'] for x in counts.values())
    text = ['# 宽查询随机对照的真实视野预处理费用',
            '用冻结教师原渲染器和本地 Qwen 处理器在 CPU 核对全部地址。'
            '视觉网格按实际渲染出的尺寸与视觉处理配置确定。没有执行模型或读取 GT。',
            table(['方向','原视觉 token','随机视觉 token','完全相同视觉槽','总视觉槽','答复数','原语言节点','随机语言节点'],
                  [[d,*[x[k] for k in ('original_visual','random_visual','exact_slots','roots','questions',
                                       'original_tree_text','random_tree_text')]] for d,x in sorted(counts.items())]),
            f'{exact:,}/{slots:,} 个槽逐一配平视觉 token，原分配共 {visual:,}。'
            f'原分配的语言节点逐视频与真实 GPU 收据吻合，共 {original:,}。'
            f'随机分配的语言节点为 {randomized:,}，差 {randomized-original:+,}（{(randomized/original-1):+.2%}）。'
            '图像匹配成本与语言节点成本分别保留。'
            '本阶段计量没有预测或 HOTA，后续直接采集可复用封存地址。']
    (plan.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    write(plan.PUBLIC/(NAME+'.json'),dict(receipt,seal=sha(proof),original_language_exact=True))


if __name__=='__main__':
    from argparse import ArgumentParser

    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--report-only',action='store_true')
    report() if cli.parse_args().report_only else run()
