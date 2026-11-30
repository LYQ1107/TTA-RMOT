"""Link paired-pilot receipts and verify every newly archived official prediction."""
import argparse,hashlib,subprocess
from pathlib import Path
from scripts.a800_face_verify_witness_backup import check
from scripts.a800_face_parent_gaze_full import OUT as FULL,PILOT
from scripts.a800_face_parent_gaze_countmatched import OUT as MATCH
from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json

LOG=Path('a100_runs/face_identity_scope_logs_20261201')


def verify(mode):
    root=FULL if mode=='live' else MATCH
    paths={}
    def add(p,h=None):
        p=Path(p).absolute()
        if p not in paths:paths[p]=h or file_sha(p)
        elif h:assert paths[p]==h
    master=root/'before_GT.json';add(master);add(root/'official_eval.json')
    f=read(master);units=f['units'] if mode=='live' else f
    past=read(PILOT/'before_GT.json');cited=0
    for d,h in units.items():
        folder=Path(d);s=folder/'sealed.json'
        if folder.is_relative_to(PILOT):
            assert file_sha(s)==past[d]==h;cited+=1
            continue
        assert folder.is_relative_to(root)
        add(s,h);u=read(s)
        for fn,sha in u.get('files',{}).items():add(folder/fn,sha)
        for t in u['tasks']:
            dest=Path(t['folder']);o=dest/'official_completion.json';add(o)
            rec=read(o);assert rec['status']=='PASS'
            add(dest/'results/pedestrian_detailed.csv',rec['detailed_sha256'])
            seal=dest/'predictions_seal.json';add(seal,rec['prediction_seal_sha256'])
            for ep in read(seal)['episodes']:add(ep['prediction_path'],ep['prediction_sha256'])
    for w in root.glob('worker*.json'):add(w)
    if mode=='live':assert cited==40
    receipt=LOG/(mode+'_final_backup.json')
    data=read(receipt)
    for rel in data['included_files']:
        if (rel.startswith('scripts/a800_face_') or rel.startswith('docs/a100_six_direction_20261122/face_')) and Path(rel).is_file():
            blob=subprocess.check_output(['git','show',data['git_head']+':'+rel])
            add(rel,hashlib.sha256(blob).hexdigest())
    result=check(receipt,paths)
    result['reused_pilot_unit_receipts']=cited
    if cited:result['verified_pilot_archive']=read(PUBLIC/'face_parent_gaze_nas_20261201.json')
    atomic_json(PUBLIC/(f'face_parent_gaze_{mode}_archive_20261201.json'),result)
    print(result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['live','matched'])
    verify(ap.parse_args().mode)

