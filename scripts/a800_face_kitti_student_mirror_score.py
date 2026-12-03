"""Frozen margin-only worker using the original FlexHook inference environment."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from flex_uda.a100.mechanism import generation_guard, margin_bank, metadata, PAIRS, ROOT
from flex_tta.runtime.pf_receipts import atomic_json as write, file_sha as sha
from scripts import a800_face_raw_source as raw

NAME = 'face_kitti_student_mirror_20261203'
OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122' / NAME
PROTOCOL = ROOT / 'docs/a100_six_direction_20261122' / (NAME+'_PROTOCOL.md')
TARGET = 'KITTI-V2'


def read(path):
    return json.loads(path.read_text())


def flip_bank(bank, width):
    assert len(bank['lines']) == len(bank['observations'])
    rows = []
    for line in bank['lines']:
        row = line.split(',')
        x, w = map(float,(row[2],row[4]))
        row[2] = repr(width - x - w)
        rows.append(','.join(row))
    return dict(bank,lines=rows)


def score(d, v):
    import torch
    from PIL import ImageOps
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    from flex_uda.a100.runtime import load_student
    from flex_uda.evaluation import query_margins
    from flex_uda.model.flexhook_uda import prepared_inputs
    from flex_uda.presence.runtime import episode_from_bank, cache_for
    from scripts import multidomain_kitti_scores, multidomain_sports_smoke

    guard = generation_guard()
    clock = perf_counter()
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(.22)
    plan = OUT/'plan.json'
    reg = read(plan)
    assert not reg['GT_open_attempts'] and reg['prereg']==sha(PROTOCOL)
    job = reg['units'][f'{d}/{v}']
    src = Path(job['path'])
    assert sha(src)==job['input_sha']
    old = read(src)
    assert not old['GT_open_attempts']
    assert old['unit']['task']['pair']==d and old['unit']['task']['video']==v
    model_name,target = PAIRS[d]
    assert target==TARGET
    meta = metadata(target)
    observations = meta['videos'][v]['observations']
    obs = np.asarray(observations,dtype=int)
    queries = [q for q in meta['episodes'] if q['video_id']==v]
    margin = margin_bank(target,model_name)
    expected = np.stack([margin[q['start']:q['stop']] for q in queries])
    root = OUT/'source'/d/v
    root.mkdir(parents=True,exist_ok=True)
    # The original vendor files are read through the registered loader.
    multidomain_kitti_scores.VENDOR = raw.FLEXHOOK
    multidomain_sports_smoke.VENDOR = raw.FLEXHOOK
    device = torch.device('cuda:0')
    model, tokens, prepare_pixels, frozen = load_student(root/'load',device,model_name=model_name,target=target)
    assert not (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32)
    versions = tuple(p._version for p in model.parameters())
    assert not any(p.requires_grad for p in model.parameters())
    original = episode_from_bank(v,meta['videos'][v],target,prepare_pixels)
    reflected = episode_from_bank(v,flip_bank(meta['videos'][v],original.width),target,
                                  lambda image:prepare_pixels(ImageOps.mirror(image)))
    unflipped = cache_for(model,tokens,original,device)
    flipped = cache_for(model,tokens,reflected,device)
    chosen = sorted(map(int,job['text']))
    originals = [q['query_text'] for q in queries]
    changed = [job['text'][str(q)][2] for q in chosen]
    where = {tuple(o):i for i,o in enumerate(obs)}
    all_frames = np.unique(obs[:,0]).tolist()
    checks = sorted({all_frames[0],all_frames[len(all_frames)//2],all_frames[-1]})
    normal_stamp = {}
    output = {k:np.full((len(chosen),len(obs)),np.nan,np.float32) for k in ('MIRROR','IMAGE_ONLY')}

    def collect(cache, episode, texts, frames, store, text_groups=None):
        with torch.no_grad():
            tc = [[cache._text(t) for t in a] for a in text_groups] if text_groups else [
                 [cache._text(t) for t in texts]]
            for frame in frames:
                candidates = list(episode.current_candidates(frame))
                assert all(o.frame_id<=frame for _,track in candidates for o in track)
                for loc in range(0,len(candidates),8):
                    chosen_candidates = candidates[loc:loc+8]
                    features = prepared_inputs(cache,chosen_candidates,texts[0],frame)
                    cols = [where[frame,t] for t in features['track_ids']]
                    for arm, bank in enumerate(tc):
                        for start in range(0,len(bank),64):
                            batch = bank[start:start+64]
                            z = query_margins(model,features,batch)
                            close = (z.abs()<=1e-3).any(0).nonzero().flatten().tolist()
                            for j in close:
                                z[:,j] = query_margins(model,features,[batch[j]])[:,0]
                            store(arm,frame,cols,start,z.cpu().numpy().T)

    def original_batch(arm,frame,cols,start,z):
        key = frame,tuple(cols),start
        normal_stamp[key] = z.copy()

    torch.cuda.synchronize()
    t0 = perf_counter()
    collect(unflipped,original,originals,checks,original_batch)
    err,flips,total = 0.,0,0
    for (_,cols,index),z in normal_stamp.items():
        ref = expected[index:index+len(z),list(cols)]
        err = max(err,float(np.abs(ref-z).max()))
        flips += int(np.count_nonzero((ref>0)!=(z>0)))
        total += z.size
    torch.cuda.synchronize()
    baseline_seconds = perf_counter()-t0

    def reflected_batch(arm,frame,cols,start,z):
        k = ('MIRROR','IMAGE_ONLY')[arm]
        output[k][start:start+len(z),cols] = z

    t1 = perf_counter()
    collect(flipped,reflected,changed,all_frames,reflected_batch,
            text_groups=(changed,[originals[i] for i in chosen]))
    torch.cuda.synchronize()
    elapsed = perf_counter()-t1
    assert all(np.isfinite(z).all() for z in output.values())
    assert tuple(p._version for p in model.parameters())==versions and not guard
    output_path = root/'margin.npz'
    np.savez_compressed(output_path,**output,chosen=chosen,obs=obs,width=original.width)
    write(root/'sealed.json',dict(plan=sha(plan),file_sha256=sha(output_path),checkpoint=frozen,
          peak_bytes=torch.cuda.max_memory_allocated(device),reserved_bytes=torch.cuda.max_memory_reserved(device),
          source_gpu=os.environ['CUDA_VISIBLE_DEVICES'],extra_seconds=elapsed,load_to_seal=perf_counter()-clock,
          control_baseline=dict(seconds=baseline_seconds,frames=checks,max_abs_drift=err,sign_flips=flips,rows=total),
          observed_frames=len(all_frames),
          expressions=len(chosen),margin_rows_per_arm=int(output['MIRROR'].size),
          GT_open_attempts=0,teacher_calls=0,future_frames=0))
    print(f'{d}/{v}',elapsed,'parity',err,flips,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('direction',choices=('C2','C5'))
    p.add_argument('video')
    args=p.parse_args()
    score(args.direction,args.video)
