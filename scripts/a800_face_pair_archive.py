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
    root={'pilot':PILOT,'full':FULL,'attention':ATT,'reach':REACH}[mode]
    receipt=Path('a100_runs')/f'face_pair_{mode}_backup_20261201.json'
    snap=read(receipt)
    need={}
    def add(p,h=None):
        p=Path(p).absolute()
        if p not in need:need[p]=h or file_sha(p)
        elif h:assert need[p]==h
    add(root/'before_GT.json')
    m=read(root/'before_GT.json')
    if mode=='reach':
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
        for d,sha in m['units'].items():
            u=Path(d);add(u/'sealed.json',sha);s=read(u/'sealed.json')
            for f,h in s.get('files',{}).items():add(u/f,h)
            for t in s['tasks']:
                folder=Path(t['folder']);o=folder/'official_completion.json';add(o)
                c=read(o);assert c['status']=='PASS'
                add(folder/'results/pedestrian_detailed.csv',c['detailed_sha256'])
                f=folder/'predictions_seal.json';add(f,c['prediction_seal_sha256'])
                for a in read(f)['episodes']:add(a['prediction_path'],a['prediction_sha256'])
    for rel in snap['included_files']:
        if rel.startswith(('scripts/a800_face_','flex_uda/active/pair_decision.py','flex_uda/active/frozen_spatial_attention.py','docs/a100_six_direction_20261122/face_')) and Path(rel).is_file():
            blob=subprocess.check_output(['git','show',snap['git_head']+':'+rel])
            add(rel,hashlib.sha256(blob).hexdigest())
    result=check(receipt,need)
    atomic_json(PUBLIC/f'face_pair_{mode}_nas_20261201.json',result)
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['pilot','full','attention','reach']);verify(parser.parse_args().mode)

