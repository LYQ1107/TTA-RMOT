"""Verify sealed pilot, full readout and attention files inside the NAS copy."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from scripts.a800_face_pair_decision import OUT as PILOT
from scripts.a800_face_pair_visual_full import OUT as FULL
from scripts.a800_face_token_attention import OUT as ATT
from scripts.a800_face_fixation_reach import OUT as REACH
from scripts.a800_face_query_coverage import OUT as PLANS
from scripts.a800_face_verify_witness_backup import check
from scripts.a800_face_conditional_transfer import read,atomic_json,file_sha,PUBLIC


def verify(mode):
    new_modes={'ownership_pilot':'face_ownership_pilot','causal_ownership':'face_causal_ownership','focal_crowding':'face_focal_crowding','pair_compact':'face_pair_compact','pair_cardinality':'face_pair_cardinality','pair_bias':'face_pair_bias','pair_codebook':'face_pair_codebook','four_state':'face_four_state','four_state_active':'face_four_state_active','four_state_kd':'face_four_state_kd','shared':'face_shared_scene','dual_question':'face_dual_question','shared_kd':'face_shared_kd','scene_count':'face_scene_count','verified':'face_verified_gaze','verified_sports':'face_verified_gaze_sports','support':'face_direct_support','calibration':'face_rank_calibration','random_audit':'face_random_audit','rank_stream':'face_rank_stream','attribute_probe':'face_attribute_fixation','attribute_active':'face_attribute_active','exclusive_witness':'face_exclusive_witness','two_question':'face_two_question'}
    roots={'pilot':PILOT,'full':FULL,'attention':ATT,'reach':REACH}
    roots.update({k:FULL.parent/(v+'_20261201') for k,v in new_modes.items()})
    root=roots[mode]
    receipt=Path('a100_runs')/f'face_pair_{mode}_backup_20261201.json'
    snap=read(receipt)
    need={}
    def add(p,h=None):
        p=Path(p).absolute()
        if p not in need:need[p]=h or file_sha(p)
        elif h:assert need[p]==h
    add(root/'before_GT.json')
    m=read(root/'before_GT.json')
    if mode=='scene_count':
        add(root/'counts.json',m['counts'])
    elif mode=='two_question':
        for folder in (root,root.parent/'face_positive_nomination_20261201'):
            add(folder/'before_GT.json')
            for f,h in read(folder/'before_GT.json')['files'].items():add(f,h)
    elif mode in ('calibration','random_audit','attribute_probe','four_state','pair_codebook','pair_bias','pair_cardinality','pair_compact','focal_crowding','ownership_pilot','causal_ownership'):
        for f,h in m['files'].items():add(f,h)
    elif mode=='support':
        for d,h in m['files'].items():
            folder=Path(d)
            add(folder/'sealed.json',h)
            add(folder/'support.npz',read(folder/'sealed.json')['archive'])
    elif mode=='reach':
        for base in (REACH,PLANS):
            add(base/'before_GT.json')
            for folder,h in read(base/'before_GT.json')['files'].items():
                path=Path(folder)
                add(path/'sealed.json',h)
                z=read(path/'sealed.json');add(path/'coverage.npz',z['archive'])
                if 'actions' in z:add(path/'actions.json',z['actions'])
    elif mode=='attention':
        for p,d in m['files'].items():add(p,d)
        for f in root.glob('worker_*.json'):add(f)
        for f in (root/'batches').rglob('*.json'):add(f)
        for f in Path('a100_runs/face_token_attention_logs_20261201').glob('*'):
            if f.is_file():add(f)
        decisions=root.parent/'face_attention_fixation_20261201'/'before_GT.json'
        add(decisions);decision=read(decisions);add(decision['path'],decision['sha256'])
    else:
        add(root/'official_eval.json')
        if mode in new_modes:
            for log in (root/'logs').glob('*'):
                if log.is_file():add(log)
        for name in ('smoke.json','schedule.json','schedule_sha.json'):
            if (root/name).is_file():add(root/name)
        for d,sha in m['units'].items():
            u=Path(d);add(u/'sealed.json',sha);s=read(u/'sealed.json')
            for f,h in s.get('files',{}).items():add(u/f,h)
            if mode=='shared_kd':
                for b in (u/'frames'/'batches').glob('*.json'):add(b)
                add(u/'unlabeled_normalizer.npz')
            for t in s['tasks']:
                if mode=='shared_kd':add(Path(t['folder'])/'scores.npy')
                folder=Path(t['folder']);o=folder/'official_completion.json';add(o)
                c=read(o);assert c['status']=='PASS'
                add(folder/'results/pedestrian_detailed.csv',c['detailed_sha256'])
                f=folder/'predictions_seal.json';add(f,c['prediction_seal_sha256'])
                for a in read(f)['episodes']:add(a['prediction_path'],a['prediction_sha256'])
    if mode=='exclusive_witness':
        perf=read(PUBLIC/'face_independent_heads_20261201.json')
        add(perf['source'],perf['source_sha256'])
    for rel in snap['included_files']:
        if rel.startswith(('scripts/a800_face_','flex_uda/active/four_state','flex_uda/active/exclusive_witness.py','flex_uda/active/attribute_fixation.py','flex_uda/active/reciprocal_calibration.py','flex_uda/active/attribute_policy.py','flex_uda/active/verified_gaze.py','flex_uda/active/scene_gate.py','flex_uda/active/shared_scene.py','flex_uda/active/prefix_rkhs.py','flex_uda/active/pair_decision.py','flex_uda/active/frozen_spatial_attention.py','docs/a100_six_direction_20261122/face_')) and Path(rel).is_file():
            blob=subprocess.check_output(['git','show',snap['git_head']+':'+rel])
            add(rel,hashlib.sha256(blob).hexdigest())
    result=check(receipt,need)
    atomic_json(PUBLIC/f'face_pair_{mode}_nas_20261201.json',result)
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['ownership_pilot','causal_ownership','focal_crowding','pair_compact','pair_cardinality','pair_bias','pair_codebook','four_state','four_state_active','four_state_kd','pilot','full','attention','reach','shared','dual_question','shared_kd','scene_count','verified','verified_sports','support','calibration','random_audit','rank_stream','attribute_probe','attribute_active','exclusive_witness','two_question']);verify(parser.parse_args().mode)

