"""Archive original uniform answer banks, 4800-step outputs and exact prior receipts."""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

from scripts.a800_face_conditional_transfer import PUBLIC, read, file_sha, atomic_json
from scripts.a800_face_full_budget_fixed4800 import OUT, INVENTORY
from scripts.a800_face_target_mask import OUT as MASK
from scripts.a800_face_verify_witness_backup import check

LOG = Path('a100_runs/face_identity_scope_logs_20261201')
RECEIPT = LOG / 'kd_full_final_backup.json'


def sources():
    inputs = read(INVENTORY)['units']
    referenced = {Path(x['path']).parent for unit in inputs.values()
                  for x in unit['exact_receipts_in_registered_roots'].values()}
    banks = {Path(x['path']) for unit in inputs.values() for x in unit['uniform'].values()}
    assert len(referenced) == 12 and len(banks) == 296
    docs = [f for stem in ('face_full_budget_', 'face_uniform_interface_audit_', 'face_parent_gaze_conclusion_', 'face_target_mask_', 'face_gaze_redesign_')
            for f in PUBLIC.glob(stem+'*20261201.*')]
    return [OUT, MASK, *sorted(referenced), *sorted(banks), *docs,
            *map(Path, ['scripts/a800_face_full_budget_fixed4800.py','scripts/a800_face_v6_fixed_kd.py',
                        'scripts/a800_face_full_budget_archive.py','scripts/a800_face_full_budget_inventory.py',
                        'scripts/a800_face_uniform_interface_audit.py','scripts/a800_face_parent_gaze_conclusion.py','scripts/a800_face_target_mask.py','scripts/a800_face_gaze_final_figure.py'])]


def archive():
    with RECEIPT.open('w') as stream:
        subprocess.run([sys.executable,'scripts/a800_backup_to_nas.py','--tag','face_full_budget_148',
                        '--compresslevel','1','--extra',*map(str,sources())],stdout=stream,check=True)


def verify():
    master = OUT / 'before_GT.json'
    inventory = read(INVENTORY)['units']
    paths = {}
    def add(f,digest=None):
        f = Path(f).absolute()
        if f not in paths:
            paths[f] = digest or file_sha(f)
        elif digest:
            assert paths[f] == digest
    add(master)
    add(OUT / 'official_eval.json')
    for worker in OUT.glob('worker*.json'):
        add(worker)
    for d,digest in read(master)['units'].items():
        unit = Path(d)
        add(unit/'sealed.json', digest)
        rec = read(unit/'sealed.json')
        for x in inventory[unit.parent.name+'/'+unit.name]['uniform'].values():
            add(x['path'],x['sha256'])
        for head in rec['heads'].values():
            add(head['path'],head['sha256'])
        for task in rec['tasks']:
            path = Path(task['folder'])
            add(path/'scores.npy')
            o = path/'official_completion.json'
            add(o)
            info = read(o)
            assert info['status']=='PASS'
            add(path/'results/pedestrian_detailed.csv',info['detailed_sha256'])
            s = path/'predictions_seal.json'
            add(s,info['prediction_seal_sha256'])
            for e in read(s)['episodes']:
                add(e['prediction_path'],e['prediction_sha256'])
    add(MASK/'before_GT.json')
    for name, digest in read(MASK/'before_GT.json')['files'].items():
        add(MASK/name,digest)
    snap = read(RECEIPT)
    for rel in snap['included_files']:
        if rel.startswith(('scripts/a800_face_','docs/a100_six_direction_20261122/face_')):
            blob = subprocess.check_output(['git','show',snap['git_head']+':'+rel])
            add(rel,hashlib.sha256(blob).hexdigest())
    result = check(RECEIPT,paths)
    result.update(units=148, full_controls=592, referenced_existing_fits=12, uniform_answer_banks=296, independently_masked_teacher_calls=read(MASK/'before_GT.json')['calls'])
    atomic_json(PUBLIC/'face_full_budget_archive_20261201.json',result)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('archive','verify'))
    a=p.parse_args()
    (archive if a.phase=='archive' else verify)()

